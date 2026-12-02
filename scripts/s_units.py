"""What does each unit of a set (cassandra/units.py: chosen, the chosen neurons and their controls, or readers)
respond to, video by video, and at the moment of recommendation? For 600 trained and 600 held-out users of
s_record's run, each given as RecIF's video task gives them (users.prompt), each unit's activation at the last
token of every video in the history (its <|sid_end|>) and at the end, where the first code of the next video
is predicted.

Kept in ~/data/runs/s_units/<run>/: items.parquet, a row per user and video (uid, held_out, position, pid,
first code a, and a column per unit), and end.parquet, a row per user (uid, held_out, a column per unit).

python -m scripts.s_units <set>
"""

import sys

import numpy as np
import pandas as pd
import torch

from cassandra import data, items, model, units, users

RECORD, EACH, BATCH, SEED = "20261202-1848bf7", 600, 8, 0
SID_END = "<|sid_end|>"


def main():
    rng = np.random.default_rng(SEED)
    u = pd.read_parquet(f"{data.of('s_record', RECORD)}/users.parquet")
    pick = np.concatenate([rng.choice(np.flatnonzero(u.held_out == h), EACH, replace=False) for h in (False, True)])
    u = u.iloc[pick].reset_index(drop=True)
    us = units.SETS[sys.argv[1]]()
    names = [x.name for x in us]
    tok, m = model.load()
    end_id = tok.convert_tokens_to_ids(SID_END)
    run = model.Units(m, us)
    ids = [model.ids(tok, users.prompt(tok, p)) for p in u["pids"]]
    rows, ends = [], []
    order = np.argsort([len(x) for x in ids])
    for k in range(0, len(order), BATCH):
        idx = order[k : k + BATCH]
        x, mask = model.padded([ids[i] for i in idx], tok.pad_token_id, left=True)
        _, acts = run(x, mask, position_ids=(mask.cumsum(-1) - 1).clamp(min=0), logits_to_keep=1)
        acts = acts.cpu().numpy()
        for j, i in enumerate(idx):
            where = np.flatnonzero(x[j].cpu().numpy() == end_id)
            pids = np.asarray(u.loc[i, "pids"])[-users.MAX :]
            if len(where) != len(pids):
                raise ValueError(f"user {u.loc[i, 'uid']}: {len(where)} video ends in the prompt for {len(pids)} videos")
            rows.append(pd.DataFrame(acts[j, where], columns=names).assign(uid=u.loc[i, "uid"], held_out=u.loc[i, "held_out"], position=np.arange(len(pids)), pid=pids))
            ends.append(dict(uid=u.loc[i, "uid"], held_out=u.loc[i, "held_out"], **dict(zip(names, acts[j, -1]))))
        if k // BATCH % 25 == 0:
            print(f"{k + len(idx)}/{len(order)} users", flush=True)
    t = pd.concat(rows, ignore_index=True)
    t["a"] = items.codes().reindex(t["pid"].to_numpy())["a"].to_numpy()
    out = data.out()
    t.to_parquet(f"{out}/items.parquet")
    e = pd.DataFrame(ends)
    e.to_parquet(f"{out}/end.parquet")
    with pd.option_context("display.width", 200):
        print(t[names].describe(percentiles=[0.01, 0.5, 0.99]).T.round(3).to_string(), flush=True)
        print("end", e[names].describe(percentiles=[0.01, 0.5, 0.99]).T.round(3).to_string(), flush=True)
    # A video's share of its unit's variance that is the video's own: how much the same video moves it in any history.
    seen = t.groupby("pid")["uid"].transform("size") >= 3
    s = t[seen]
    print({n: round(float(s.groupby("pid")[n].mean().var() / s[n].var()), 3) for n in names}, flush=True)


if __name__ == "__main__":
    main()
