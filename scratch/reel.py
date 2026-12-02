"""The reels page: for each chosen neuron, its reels, those seen in 3 or more histories and its other pole, its activation at videos and at the end of
histories, a scroll on each pole with its readers, where its first codes sit among the 8192, and its readers' reels; from a
run of s_reel, its glosses (s_gloss) and the neurons' labels (s_labels), all as the HF dataset holds them.
Writes scratch/reel.html as index.html and the data it draws as data.json to <dir>.

python -m scratch.reel <run of s_reel> <run of s_gloss> <dir>
"""

import json
import os
import shutil
import sys

import pandas as pd

from cassandra import data, units

LABELS = "20261202-bc868a9"
HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    run, glossed, out = sys.argv[1:4]
    reel = json.load(open(data.fetch("s_reel", run, "reel.json")))
    en = json.load(open(data.fetch("s_gloss", glossed, "gloss.json")))
    zh = reel["captions"]
    n = pd.read_csv(data.fetch("s_labels", LABELS, "neurons.csv")).set_index("neuron")
    r = pd.read_csv(data.fetch("s_labels", LABELS, "readers.csv")).set_index("reader")

    gloss = lambda p: en[str(p)] if zh[str(p)] else ""  # a video RecIF gives no caption has nothing to gloss
    video = lambda v: dict(code=v["code"], mean=v["mean"], n=v["n"], acts=v["acts"], en=gloss(v["pid"]), zh=zh[str(v["pid"])])
    best = lambda b: dict(a=b["a"], mean=b["mean"], n=b["n"], en=gloss(b["pid"]), zh=zh[str(b["pid"])])
    scroll = lambda s: dict(threshold=s["threshold"], fired=s["fired"], held_out=s["held_out"], spikes=s["spikes"],
                            rows=[dict(name=x, acts=s["acts"][x], end=s["end"][x]) for x in s["acts"]],
                            zh=[zh[str(p)] for p in s["pids"]], en={str(i): gloss(s["pids"][i]) for i in s["spikes"]})

    neurons = []
    for l, k in units.CHOSEN:
        name = f"L{l}.{k}"
        u = reel["units"][name]
        mine = [x for x, v in reel["units"].items() if v["reads"] and v["reads"][0] == name]
        neurons.append(dict(
            name=name, label=n.loc[name, "fires_for"], acc=[float(n.loc[name, "fires_for_held_a"]), float(n.loc[name, "fires_for_held_b"])],
            chosen_for=n.loc[name, "chosen_for"], own=u["own"], near_rho=u["near_rho"], reels=[video(v) for v in u["reels"]],
            repeated=[video(v) for v in u["repeated"]], opposite=[video(v) for v in u["opposite"]], videos=u["videos"], end=u["end"], best=[best(b) for b in u["best"]], codes=u["codes"],
            scrolls={pole: scroll(s) for pole, s in reel["scrolls"][name].items()},
            readers=[dict(name=x, scope=r.loc[x, "scope"], effect_sd=float(r.loc[x, "effect_sd"]), label=r.loc[x, "fires_for"],
                          acc=[float(r.loc[x, "fires_for_held_a"]), float(r.loc[x, "fires_for_held_b"])], own=reel["units"][x]["own"],
                          reels=[video(v) for v in reel["units"][x]["reels"][:4]]) for x in mine]))
    neurons.sort(key=lambda d: -d["acc"][1])
    os.makedirs(out, exist_ok=True)
    shutil.copy(f"{HERE}/reel.html", f"{out}/index.html")
    page = dict(runs=dict(s_reel=run, s_gloss=glossed, s_labels=LABELS), map=reel["map"], code_n=reel["code_n"], neurons=neurons)
    json.dump(page, open(f"{out}/data.json", "w"), ensure_ascii=False, separators=(",", ":"))
    print(f"{out}/index.html, {out}/data.json {os.path.getsize(f'{out}/data.json') / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
