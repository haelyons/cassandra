"""What is each chosen neuron, put together from the runs? For each neuron of units.CHOSEN: what s_decode chose
it for (the profile label it told apart most, and how well); what it fires for at videos (s_read: the revised
label of the reader whose predictions on held-out videos B went best, and the mean balanced accuracy on A and
B); whom it follows at the end (s_axes: the component of its layer it correlates with most, and the profile
label that component correlates with most); what reads it at the end and over the history (s_reach: the
reader it moves most, by how much and with what t, and that reader's own blind label from s_read); which head
looks most at its videos (s_attend); and what it does to the prediction (s_reach: KL, and rho with what it
fires for). And each reader of units.READERS: what it reads, by which scope and how much, and its blind label.

Runs here from the HF dataset. Kept in ~/data/runs/s_labels/<run>/ and the dataset: neurons.csv and
readers.csv, the viewer's configs (data.describe).

python -m scripts.s_labels
"""

import json

import numpy as np
import pandas as pd

from cassandra import data, units

RUNS = dict(decode="20261202-3348aca", read="20261202-f3b21d1", read_readers="20261202-f855dce", axes="20261202-93509ee", reach="20261202-7f4bc7b",
            attend="20261202-47bd371")


def readings(name):
    """Per unit: the label of the sample that did best on B, and the mean balanced accuracy on A and B."""
    t = pd.read_csv(data.fetch("s_read", name, "reads.csv"))
    best = t.sort_values("b_balanced").groupby("unit").tail(1).set_index("unit")["label"]
    return pd.DataFrame({"label": best, "held_a": t.groupby("unit").a_balanced.mean().round(2), "held_b": t.groupby("unit").b_balanced.mean().round(2)})


def main():
    picked = pd.read_json(data.fetch("s_decode", RUNS["decode"], "neurons.json"))
    read, read_r = readings(RUNS["read"]), readings(RUNS["read_readers"])
    axes = json.load(open(data.fetch("s_axes", RUNS["axes"], "axes.json")))
    reach = json.load(open(data.fetch("s_reach", RUNS["reach"], "reach.json")))
    attend = json.load(open(data.fetch("s_attend", RUNS["attend"], "attend.json")))
    rows = []
    for u in units.every():
        if units.control(u):
            continue
        p = picked[(picked.layer == u.layer) & (picked.neuron == u.neuron)]
        p = p.iloc[p.trained.abs().argmax()]
        c = axes[str(u.layer)]["units"][u.name]
        k = int(np.argmax(np.abs(c)))
        tracks, r_tracks = next(iter(axes[str(u.layer)]["labels"][k].items()))
        row = dict(neuron=u.name, chosen_for=f"{p.label} {p.trained:+.3f}", fires_for=read.label.get(u.name), fires_for_held_a=read.held_a.get(u.name),
                   fires_for_held_b=read.held_b.get(u.name), at_end=f"PC{k + 1} of layer {u.layer}, r {c[k]:+.2f}; it tracks {tracks} {r_tracks:+.2f}")
        for scope in ("end", "history"):
            x = (reach[u.name][scope]["readers"] or [None])[0]
            name = None if x is None else f"L{x['layer']}.{x['neuron']}"
            row |= {f"read_{scope}": name, f"read_{scope}_sd": None if x is None else x["effect_sd"], f"read_{scope}_t": None if x is None else x["t"],
                    f"read_{scope}_label": read_r.label.get(name) if name in units.READERS_NAMES else None,
                    f"prediction_kl_{scope}": round(reach[u.name][scope]["kl_dose"], 4), f"toward_fired_{scope}": round(reach[u.name][scope]["toward_fired"], 3)}
        h = (attend[u.name] or [None])[0]
        row["head"] = None if h is None else f"L{h['layer']}.h{h['head']} rho {h['rho']:+.3f}, lift {h['lift']:.1f}"
        rows.append(row)
    readers = [dict(reader=f"L{l}.{n}", reads=w, scope=s, effect_sd=next(x["effect_sd"] for x in reach[w][s]["readers"] if (x["layer"], x["neuron"]) == (l, n)),
                    fires_for=read_r.label.get(f"L{l}.{n}"), fires_for_held_a=read_r.held_a.get(f"L{l}.{n}"), fires_for_held_b=read_r.held_b.get(f"L{l}.{n}"))
               for (l, n), (w, s) in units.READERS.items()]
    out = data.out()
    pd.DataFrame(rows).to_csv(f"{out}/neurons.csv", index=False)
    pd.DataFrame(readers).to_csv(f"{out}/readers.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 50):
        print(pd.DataFrame(rows)[["neuron", "chosen_for", "fires_for", "fires_for_held_b", "read_end", "read_end_sd", "read_end_label", "read_history", "read_history_label"]].to_string())
    data.upload(out, f"s_labels/{data.run()}")
    data.describe(data.run())


if __name__ == "__main__":
    main()
