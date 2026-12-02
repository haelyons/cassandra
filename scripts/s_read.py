"""What does a reader that knows nothing of these units say each does, and how well does its reading predict a
unit on videos it has not seen? Each card of a run of s_cards is read by MODEL in a bare session, as janus's
A0 arm reads (no tools, settings, hooks, MCP or session, an empty system prompt, run from an empty directory):
first the card and janus's task, then the unit's held-out videos to predict, SAMPLES times. A prediction is
scored against the key, apart from the reader; chance is 1/2.

Runs here, not on a machine. Kept in ~/data/runs/s_read/<run>/: a reply file per card and sample, reads.csv.

python -m scripts.s_read <local copy of a run of s_cards>
"""

import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from cassandra import data

MODEL, SAMPLES, WORKERS, TIMEOUT = "claude-opus-5-5", 2, 4, 900
TASK = """
---
Task: say what this unit does. Reply with only a JSON object:
{"class": "one" | "one_plus_related" | "unrelated" | "cannot_tell",
 "explanation": "at most two sentences: what the unit responds to",
 "evidence": "at most two sentences: what in the data supports this",
 "missing_data": "what other data would most change your answer, or \\"none\\"",
 "confidence": a number from 0 to 1}
Class meanings: "one" = it responds to one thing; "one_plus_related" = one main thing plus weaker, related extensions; "unrelated" = two or more things with no meaningful connection; "cannot_tell" = this data is not enough to say."""
PREDICT = """Here are {n} new videos that were not in the data above, each from a different user's history. Using your explanation, predict whether the unit fires strongly at the end of each video (at least 30% of its strongest activation in the data above) or barely or not at all (under 5%). Every video is one or the other.
Reply with only JSON: {{"predictions": [{{"id": 1, "fires": true}}, ...]}}"""


def converse(turns):
    """The replies of one bare session to `turns`, one text turn at a time."""
    cmd = ["claude", "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose", "--model", MODEL, "--tools", "", "--setting-sources", "",
           "--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence", "--system-prompt", ""]
    with tempfile.TemporaryDirectory() as empty:
        p = subprocess.Popen(cmd, cwd=empty, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        replies = []
        try:
            for text in turns:
                p.stdin.write(json.dumps({"type": "user", "message": {"role": "user", "content": [{"type": "text", "text": text}]}}) + "\n")
                p.stdin.flush()
                while True:
                    line = p.stdout.readline()
                    if not line:
                        raise RuntimeError("claude exited: " + p.stderr.read()[:500])
                    ev = json.loads(line)
                    if ev.get("type") == "system" and ev.get("subtype") == "init" and ev.get("tools"):
                        raise RuntimeError(f"the reader has tools: {ev['tools']}")
                    if ev.get("type") == "result":
                        if ev.get("is_error"):
                            raise RuntimeError(f"the reader's turn failed: {ev.get('result', '')[:300]}")
                        replies.append(dict(text=ev.get("result", ""), cost_usd=ev.get("total_cost_usd")))
                        break
        finally:
            p.stdin.close()
            p.wait(timeout=TIMEOUT)
    return replies


def last_json(text, key):
    """The last JSON object in a reply that has `key`."""
    dec, found = json.JSONDecoder(), []
    for i, ch in enumerate(text):
        if ch == "{":
            try:
                obj, _ = dec.raw_decode(text[i:])
            except ValueError:
                continue
            if isinstance(obj, dict) and key in obj:
                found.append(obj)
    if not found:
        raise ValueError(f"no JSON object with {key!r} in: {text[:300]}")
    return found[-1]


def main():
    src = sys.argv[1]
    key = json.load(open(f"{src}/key.json"))
    out = data.out()

    def one(job):
        i, s = job
        path = f"{out}/{i}_s{s}.json"
        if os.path.exists(path):
            return json.load(open(path))
        held = json.load(open(f"{src}/heldout/{i}.json"))
        replies = converse([open(f"{src}/cards/{i}.md").read() + TASK, PREDICT.format(n=len(held)) + "\n\n" + "\n\n".join(f"Video {h['id']}: {h['text']}" for h in held)])
        rec = dict(card=i, sample=s, model=MODEL, reading=last_json(replies[0]["text"], "class"), predictions=last_json(replies[1]["text"], "predictions")["predictions"],
                   replies=replies)
        json.dump(rec, open(path, "w"), ensure_ascii=False, indent=1)
        print(i, s, rec["reading"]["class"], rec["reading"]["explanation"][:120], flush=True)
        return rec

    with ThreadPoolExecutor(WORKERS) as pool:
        recs = list(pool.map(one, [(i, s) for i in key for s in range(SAMPLES)]))
    rows = []
    for r in recs:
        k = key[r["card"]]
        said = {p["id"]: bool(p["fires"]) for p in r["predictions"]}
        right = pd.DataFrame([dict(kind=h["kind"], right=said.get(h["id"]) == h["fires"]) for h in k["held"]])
        rows.append(dict(card=r["card"], unit=k["unit"], control=k["control"], sample=r["sample"], cls=r["reading"]["class"], confidence=r["reading"].get("confidence"),
                         held_out=right.right.mean(), **{f"held_{kind}": g.right.mean() for kind, g in right.groupby("kind")}, explanation=r["reading"]["explanation"]))
    t = pd.DataFrame(rows).sort_values(["control", "unit", "sample"])
    t.to_csv(f"{out}/reads.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 140):
        print(t.drop(columns="explanation").round(2).to_string(), flush=True)
        print(t.groupby("control")[["held_out", "held_fires", "held_near miss", "held_barely"]].mean().round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
