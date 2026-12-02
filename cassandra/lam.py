"""The Lambda Cloud machine runs are made on, driven without SSH: from here only HTTPS to host names
gets out. The machine boots boot.sh, whose spool runs any script put in ~/spool/in/; files move
through the machine's Jupyter server. The filesystem cassandra-<region> is mounted at ~/data.

python -m cassandra.lam up [type]           launches the machine where its type has capacity, then sets it up with node.sh
python -m cassandra.lam ls                  machines and filesystems
python -m cassandra.lam run <command>       ships the committed tree, runs <command> in it and prints its log
python -m cassandra.lam tail <job>                  prints a job's log from the start until it ends
python -m cassandra.lam fetch <dataset> <file ...>   the machine downloads files of an HF dataset to ~/data/<dataset>/
python -m cassandra.lam put <local> <remote>
python -m cassandra.lam get <remote> <local>
python -m cassandra.lam down
"""

import base64
import os
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx

API = "https://cloud.lambda.ai/api/v1"
NAME = "cassandra"
TYPES = ("gpu_1x_h100_sxm5", "gpu_1x_h100_pcie", "gpu_1x_a100_sxm4", "gpu_1x_a100")
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
CHUNK = 8 << 20
# The proxy puts the key into requests to the API; the header it replaces only has to be present.
AUTH = {"Authorization": "Bearer proxy-injected"}


@dataclass
class Machine:
    id: str
    status: str
    region: str
    kind: str
    jupyter: str
    token: str


def api(method, path, body=None):
    r = httpx.request(method, f"{API}/{path}", json=body, headers=AUTH, timeout=120)
    if r.status_code >= 400:
        raise RuntimeError(f"Lambda {method} /{path}: {r.status_code} {r.text[:500]}")
    return r.json()["data"]


def machine():
    """Ours, or None when there is none."""
    live = [i for i in api("GET", "instances") if i.get("name") == NAME and i["status"] not in ("terminated", "terminating")]
    if len(live) > 1:
        raise RuntimeError(f"{len(live)} machines are named {NAME}: {[i['id'] for i in live]}")
    if not live:
        return None
    i = live[0]
    url = urlsplit(i.get("jupyter_url") or "")
    return Machine(i["id"], i["status"], i["region"]["name"], i["instance_type"]["name"], f"{url.scheme}://{url.netloc}" if url.netloc else "", i.get("jupyter_token") or "")


def need():
    m = machine()
    if m is None or m.status != "active":
        raise RuntimeError(f"no active machine named {NAME}: {m}")
    return m


def capacity(kinds):
    """The first of `kinds` with capacity in a region that has our filesystem, and that region: the model, the
    data and the runs are there, and a machine elsewhere would start without them."""
    ours = [f["region"]["name"] for f in api("GET", "file-systems") if f["name"].startswith(f"{NAME}-")]
    types = api("GET", "instance-types")
    for k in kinds:
        regions = [r["name"] for r in types[k]["regions_with_capacity_available"] if r["name"] in ours] if k in types else []
        if regions:
            return k, regions[0]
    raise RuntimeError(f"no capacity for any of {kinds} in {ours}, where our filesystems are")


def filesystem(region):
    """The filesystem of `region`, made if there is none."""
    name = f"{NAME}-{region}"
    have = [f for f in api("GET", "file-systems") if f["name"] == name]
    return have[0]["id"] if have else api("POST", "filesystems", dict(name=name, region=region))["id"]


def jupyter(m, method, path, **kw):
    r = httpx.request(method, f"{m.jupyter}/{path}", headers={"Authorization": f"token {m.token}"}, timeout=300, **kw)
    if r.status_code >= 400 and not (method == "GET" and r.status_code == 404):
        raise RuntimeError(f"Jupyter {method} /{path}: {r.status_code} {r.text[:300]}")
    return r


def exists(m, remote):
    return jupyter(m, "GET", f"api/contents/{remote}", params=dict(content=0)).status_code == 200


def put(m, remote, data):
    """Writes `data` to ~/<remote> on the machine, its directories made as needed, in chunks the server joins."""
    parts = remote.split("/")
    for i in range(1, len(parts)):
        d = "/".join(parts[:i])
        if not exists(m, d):
            jupyter(m, "PUT", f"api/contents/{d}", json=dict(type="directory"))
    n = max(1, -(-len(data) // CHUNK))
    for k in range(n):
        body = dict(type="file", format="base64", content=base64.b64encode(data[k * CHUNK : (k + 1) * CHUNK]).decode())
        if n > 1:
            body["chunk"] = -1 if k == n - 1 else k + 1
        jupyter(m, "PUT", f"api/contents/{remote}", json=body)


def get(m, remote):
    r = jupyter(m, "GET", f"files/{remote}")
    if r.status_code == 404:
        raise FileNotFoundError(f"~/{remote} on the machine")
    return r.content


def tail(m, job, every=10, tries=30):
    """Prints the job's log as it grows, until it has an exit code, and returns that. The job runs on the
    machine whatever happens here, so a look that the network drops is only taken again, `tries` times in a row at most."""
    shown, dropped = 0, 0
    while True:
        try:
            done = exists(m, f"spool/out/{job}.code")
            log = get(m, f"spool/out/{job}.log") if exists(m, f"spool/out/{job}.log") else b""
        except httpx.TransportError as e:
            dropped += 1
            if dropped > tries:
                raise RuntimeError(f"lost the machine {tries} times running; job {job} may still be running: lam tail {job}") from e
            print(f"[lam: {type(e).__name__} reading job {job}, looking again]", file=sys.stderr, flush=True)
            time.sleep(every)
            continue
        dropped = 0
        sys.stdout.write(log[shown:].decode(errors="replace"))
        sys.stdout.flush()
        shown = len(log)
        if done:
            return int(get(m, f"spool/out/{job}.code"))
        time.sleep(every)


def submit(m, script):
    job = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    put(m, f"spool/in/{job}.sh", script.encode())
    return job


def tree():
    """The run's name and the committed tree as a tarball. A tree with changes not committed is refused."""
    git = lambda *a: subprocess.run(["git", *a], cwd=REPO, check=True, capture_output=True).stdout
    if git("status", "--porcelain").strip():
        raise RuntimeError("the tree has changes that are not committed; a run is made only from a commit")
    return git("log", "-1", "--format=%cd-%h", "--date=format:%Y%m%d").decode().strip(), git("archive", "--format=tar.gz", "HEAD")


def run(command):
    """Runs `command` in ~/cassandra/<run> with ~/venv active and the hub cache on the filesystem; returns its exit code."""
    m = need()
    name, tar = tree()
    if not exists(m, f"spool/code/{name}.tar.gz"):
        put(m, f"spool/code/{name}.tar.gz", tar)
    job = submit(m, f"""set -eo pipefail
mkdir -p ~/cassandra/{name} && cd ~/cassandra/{name}
tar xzf ~/spool/code/{name}.tar.gz && echo {name} > COMMIT
source ~/venv/bin/activate
export HF_HOME=~/data/hf HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
{command}
""")
    print(f"job {job}, run {name}", flush=True)
    return tail(m, job)


def fetch(repo, files):
    """Has the machine download `files` of dataset `repo`, which may be gated, to ~/data/<repo>/. Only here
    is a request authenticated, so each file is resolved here to the hub's redirect, a link that needs no
    token and expires; the machine follows that. The links are not printed."""
    m = need()
    lines = ["set -eo pipefail"]
    for f in files:
        r = httpx.head(f"https://huggingface.co/datasets/{repo}/resolve/main/{f}", headers=AUTH, timeout=60)
        if r.status_code != 302:
            raise RuntimeError(f"{repo}/{f}: the hub answered {r.status_code}, not a redirect")
        dest = f"~/data/{repo.split('/')[-1]}/{f}"
        lines.append(f"mkdir -p $(dirname {dest}) && curl -fsS -o {dest}.part '{r.headers['location']}' && mv {dest}.part {dest} && ls -l {dest}")
    return tail(m, submit(m, "\n".join(lines) + "\n"))


def up(kinds):
    m = machine()
    if m is None:
        kind, region = capacity(kinds)
        fs = filesystem(region)
        boot = open(f"{HERE}/boot.sh").read()
        api("POST", "instance-operations/launch", dict(region_name=region, instance_type_name=kind, ssh_key_names=[NAME], name=NAME, user_data=boot,
                                                       file_system_mounts=[dict(file_system_id=fs, mount_point="/home/ubuntu/data")]))
        print(f"launched {kind} in {region}", flush=True)
    while (m := machine()) is None or m.status != "active" or not m.jupyter:
        if m is not None and m.status in ("unhealthy", "preempted"):
            raise RuntimeError(f"the machine is {m.status}: {m}")
        time.sleep(15)
    while jupyter(m, "GET", "api/status").status_code != 200 or not exists(m, "spool/in"):
        time.sleep(10)
    print(f"{m.kind} in {m.region} answers at {m.jupyter}", flush=True)
    return tail(m, submit(m, open(f"{HERE}/node.sh").read()))


def ls():
    for i in api("GET", "instances"):
        print(i.get("name"), i["id"], i["status"], i["region"]["name"], i["instance_type"]["name"], f"${i['instance_type']['price_cents_per_hour'] / 100}/h")
    for f in api("GET", "file-systems"):
        used = f"{f['bytes_used'] / 1e9:.1f} GB" if "bytes_used" in f else "size not yet reported"  # a new filesystem has none
        print("filesystem", f["name"], f["region"]["name"], used)


def down():
    m = machine()
    if m is None:
        raise RuntimeError(f"no machine named {NAME}")
    api("POST", "instance-operations/terminate", dict(instance_ids=[m.id]))
    print(f"terminating {m.id}")


def main():
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "up":
        sys.exit(up(tuple(args) or TYPES))
    if cmd == "run":
        sys.exit(run(" ".join(args)))
    if cmd == "fetch":
        sys.exit(fetch(args[0], args[1:]))
    if cmd == "tail":
        sys.exit(tail(need(), args[0]))
    if cmd == "put":
        put(need(), args[1], open(args[0], "rb").read())
    elif cmd == "get":
        os.makedirs(os.path.dirname(os.path.abspath(args[1])), exist_ok=True)
        open(args[1], "wb").write(get(need(), args[0]))
    elif cmd in ("ls", "down"):
        globals()[cmd]()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
