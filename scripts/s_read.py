"""What does a reader that knows nothing of these units say each does, how well does its reading predict a unit
on videos it has not seen, and how well once it has seen how its predictions went? Each card of a run of
s_cards is read by MODEL in a bare session, as janus's A0 arm reads (no tools, settings, hooks, MCP or session,
an empty system prompt, run from an empty directory), SAMPLES times: the card and janus's task; the unit's
held-out videos A to predict; what the unit did on A, and a revised reading with a label; then videos B to
predict. Predictions are scored against the key, apart from the reader.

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
OUTCOME = """Here is what the unit did on those {n} videos (activation as a share of its strongest in the data above):
{rows}

Revise your reading in light of this. Reply with only a JSON object:
{{"label": "at most six words naming what the unit responds to",
 "class": "one" | "one_plus_related" | "unrelated" | "cannot_tell",
 "explanation": "at most two sentences",
 "confidence": a number from 0 to 1}}"""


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
        held, truth = json.load(open(f"{src}/heldout/{i}.json")), key[i]["held"]
        ask = lambda part: PREDICT.format(n=len(held[part])) + "\n\n" + "\n\n".join(f"Video {h['id']}: {h['text']}" for h in held[part])
        told = "\n".join(f"Video {h['id']}: {'fires strongly' if h['fires'] else 'barely or not at all'} ({h['act'] / key[i]['peak']:.0%})" for h in truth["A"])
        replies = converse([open(f"{src}/cards/{i}.md").read() + TASK, ask("A"), OUTCOME.format(n=len(truth["A"]), rows=told), ask("B")])
        rec = dict(card=i, sample=s, model=MODEL, reading=last_json(replies[0]["text"], "class"), predictions_a=last_json(replies[1]["text"], "predictions")["predictions"],
                   revised=last_json(replies[2]["text"], "label"), predictions_b=last_json(replies[3]["text"], "predictions")["predictions"], replies=replies)
        json.dump(rec, open(path, "w"), ensure_ascii=False, indent=1)
        print(i, s, rec["reading"]["class"], "|", rec["revised"]["label"], "|", rec["reading"]["explanation"][:100], flush=True)
        return rec

    with ThreadPoolExecutor(WORKERS) as pool:
        recs = list(pool.map(one, [(i, s) for i in key for s in range(SAMPLES)]))
    def scored(preds, truth):
        """Accuracy, balanced accuracy (the mean of the right share among firing and among not firing videos) and each kind's right share."""
        said = {p["id"]: bool(p["fires"]) for p in preds}
        right = pd.DataFrame([dict(kind=h["kind"], fires=h["fires"], right=said.get(h["id"]) == h["fires"]) for h in truth])
        return dict(acc=right.right.mean(), balanced=right.groupby("fires").right.mean().mean(), **{kind: g.right.mean() for kind, g in right.groupby("kind")})

    rows = []
    for r in recs:
        k = key[r["card"]]
        a, b = scored(r["predictions_a"], k["held"]["A"]), scored(r["predictions_b"], k["held"]["B"])
        rows.append(dict(card=r["card"], unit=k["unit"], control=k["control"], sample=r["sample"], cls=r["reading"]["class"], revised_cls=r["revised"]["class"],
                         **{f"a_{x}": v for x, v in a.items()}, **{f"b_{x}": v for x, v in b.items()}, label=r["revised"]["label"], explanation=r["reading"]["explanation"],
                         revised=r["revised"]["explanation"]))
    t = pd.DataFrame(rows).sort_values(["control", "unit", "sample"])
    t.to_csv(f"{out}/reads.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 60):
        print(t[["unit", "control", "sample", "cls", "revised_cls", "a_balanced", "b_balanced", "a_near miss", "b_near miss", "label"]].round(2).to_string(), flush=True)
        print(t.groupby("control")[["a_balanced", "b_balanced", "a_near miss", "b_near miss"]].mean().round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
