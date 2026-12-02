"""Does changing a history change a unit at the moment of recommendation, and more than a change of the same
size made at random? For each unit, the EACH trained users of a run of s_units at its top at the end and the
EACH at its bottom: their history as it was; shuffled; only its last RECENT videos; and without the DROP
videos the unit fires most for, against without DROP at random. Each bottom user's last DROP videos replaced
by the DROP videos the unit fires most for in a top user's history, against DROP of that user's others at
random. A change is in standard deviations of the unit at the end across that run's users.

Kept in ~/data/runs/s_battery/<run>/battery.parquet: a row per unit, user and edit, the unit at the end
before and after.

python -m scripts.s_battery <run of s_units>
"""

import sys

import numpy as np
import pandas as pd
import torch

from cassandra import data, model, units, users

EACH, RECENT, DROP, BATCH, SEED = 20, 64, 20, 8, 0


def main():
    rng = np.random.default_rng(SEED)
    src = data.of("s_units", sys.argv[1])
    t, end = pd.read_parquet(f"{src}/items.parquet"), pd.read_parquet(f"{src}/end.parquet").set_index("uid")
    us = units.every()
    hist = {uid: g.sort_values("position") for uid, g in t[~t.held_out].groupby("uid")}
    trained = end[~end.held_out]
    edits = {}  # (uid, edit) -> pids; the units each is asked of are in `asked`
    asked = []
    for u in us:
        order = trained[u.name].sort_values()
        top, bottom = order.index[-EACH:][::-1], order.index[:EACH]
        for group, who in (("top", top), ("bottom", bottom)):
            for uid in who:
                h = hist[uid]
                pids = h["pid"].to_numpy()
                edits[(uid, "none")] = pids
                edits[(uid, "shuffled")] = rng.permutation(pids)
                edits[(uid, "recent")] = pids[-RECENT:]
                fired = h.sort_values(u.name)["position"].to_numpy()[-DROP:]
                edits[(uid, f"drop fired {u.name}")] = np.delete(pids, fired)
                edits[(uid, f"drop random {u.name}")] = np.delete(pids, rng.choice(len(pids), DROP, replace=False))
                asked += [(u.name, uid, group, e) for e in ("none", "shuffled", "recent", f"drop fired {u.name}", f"drop random {u.name}")]
        for low, high in zip(bottom, top):
            h = hist[high]
            fired = h.sort_values(u.name)["position"].to_numpy()[-DROP:]
            rest = np.setdiff1d(np.arange(len(h)), fired)
            for kind, rows in (("fired", np.sort(fired)), ("random", np.sort(rng.choice(rest, DROP, replace=False)))):
                edits[(low, f"graft {kind} {u.name}")] = np.concatenate([hist[low]["pid"].to_numpy()[:-DROP], h["pid"].to_numpy()[rows]])
                asked.append((u.name, low, "bottom", f"graft {kind} {u.name}"))
    keys = list(edits)
    print(f"{len(keys)} histories for {len(asked)} rows", flush=True)

    tok, m = model.load()
    run = model.Units(m, us)
    ids = [model.ids(tok, users.prompt(tok, edits[k])) for k in keys]
    got = np.zeros((len(keys), len(us)), dtype=np.float32)
    order = np.argsort([len(x) for x in ids])
    for k in range(0, len(order), BATCH):
        idx = order[k : k + BATCH]
        x, mask = model.padded([ids[i] for i in idx], tok.pad_token_id, left=True)
        _, acts = run(x, mask, position_ids=(mask.cumsum(-1) - 1).clamp(min=0), logits_to_keep=1)
        got[idx] = acts[:, -1].cpu().numpy()
        if k // BATCH % 50 == 0:
            print(f"{k + len(idx)}/{len(order)}", flush=True)
    at = {k: i for i, k in enumerate(keys)}
    col = {u.name: j for j, u in enumerate(us)}
    sd = end[[u.name for u in us]].std()
    rows = [dict(unit=n, uid=uid, group=g, edit=e.replace(f" {n}", ""), before=got[at[(uid, "none")], col[n]], after=got[at[(uid, e)], col[n]]) for n, uid, g, e in asked]
    b = pd.DataFrame(rows)
    b["change_sd"] = (b.after - b.before) / b.unit.map(sd)
    b.to_parquet(f"{data.out()}/battery.parquet")
    with pd.option_context("display.width", 250):
        print(b[b.edit != "none"].pivot_table(index="unit", columns=["group", "edit"], values="change_sd", aggfunc="median").round(2).to_string(), flush=True)


if __name__ == "__main__":
    main()
