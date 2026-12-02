"""What do the videos of a run of s_reel show, in English? Each caption that run keeps whole (its reels, the
videos of its best first codes and of its scrolls' spikes) is glossed by MODEL in a bare session (no tools,
settings, MCP or session, an empty system prompt, run from an empty directory), EACH captions to a session.
A caption an earlier run of s_gloss glossed, given as a local copy of its gloss.json, is not glossed again.

Runs here, not on a machine. Kept in ~/data/runs/s_gloss/<run>/gloss.json, pid -> gloss.

python -m scratch.s_gloss <local copy of a run of s_reel's reel.json> [<local copy of an earlier run's gloss.json>]
"""

import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

from cassandra import data

MODEL, EACH, WORKERS, TIMEOUT = "claude-opus-5-5", 30, 4, 900
ASK = """Below are descriptions of short videos, in Chinese. Gloss each one in plain English, in one or two sentences of at most 35 words: what is on screen and what
happens, with any text shown on screen translated in quotes. Leave out the closing remark on whom the video
appeals to. Reply with only a JSON object from each number to its gloss: {"1": "...", "2": "..."}

"""


def gloss(batch):
    """{pid: gloss} for a list of (pid, caption), from one bare session."""
    text = ASK + "\n".join(f"{k + 1}. {c}" for k, (_, c) in enumerate(batch))
    cmd = ["claude", "-p", "--output-format", "json", "--model", MODEL, "--tools", "", "--setting-sources", "", "--strict-mcp-config",
           "--disable-slash-commands", "--no-session-persistence", "--system-prompt", ""]
    with tempfile.TemporaryDirectory() as empty:
        p = subprocess.run(cmd, input=text, cwd=empty, capture_output=True, text=True, timeout=TIMEOUT)
    if p.returncode != 0:
        raise RuntimeError(f"claude exited {p.returncode}: {p.stderr[:500]}")
    r = json.loads(p.stdout)
    if r.get("is_error"):
        raise RuntimeError(f"the session failed: {r.get('result', '')[:300]}")
    reply = r["result"]
    got = json.loads(reply[reply.index("{") : reply.rindex("}") + 1])
    if set(got) != {str(k + 1) for k in range(len(batch))}:
        raise ValueError(f"the session glossed {sorted(got)} of {len(batch)}")
    return {pid: got[str(k + 1)] for k, (pid, _) in enumerate(batch)}, r.get("total_cost_usd", 0.0)


def main():
    reel = json.load(open(sys.argv[1]))
    whole = {str(r["pid"]) for u in reel["units"].values() for r in u["reels"] + u["repeated"] + u["opposite"]}
    whole |= {str(b["pid"]) for u in reel["units"].values() for b in u["best"]}
    whole |= {str(s["pids"][i]) for both in reel["scrolls"].values() for s in both.values() for i in s["spikes"]}
    earlier = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else {}
    kept = {p: earlier[p] for p in whole if p in earlier}
    todo = sorted((p, reel["captions"][p]) for p in whole if reel["captions"][p] and p not in kept)
    batches = [todo[k : k + EACH] for k in range(0, len(todo), EACH)]
    print(f"{len(kept)} glossed before, {len(todo)} captions in {len(batches)} sessions", flush=True)
    out, cost = dict(kept), 0.0
    with ThreadPoolExecutor(WORKERS) as pool:
        for got, c in pool.map(gloss, batches):
            out |= got
            cost += c
            print(f"{len(out) - len(kept)}/{len(todo)} glossed, ${cost:.2f}", flush=True)
    json.dump(out, open(f"{data.out()}/gloss.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
