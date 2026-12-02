"""Along how many directions do users differ at the moment of recommendation, layer by layer, and where do the
units lie on them? From s_record's neurons of trained users at the end, each neuron standardised: per layer, the
share of all variance on each of the first AXES principal components; each component's correlation with what
the profiles say (users.labels and the rates); each unit's correlation with each component of its layer; and
how each component of a layer correlates with the components of the next.

Kept in ~/data/runs/s_axes/<run>/axes.json.

python -m scripts.s_axes
"""

import json

import numpy as np
import pandas as pd
import torch

from cassandra import data, units, users

RECORD, AXES, SEED = "20261202-1848bf7", 8, 0
LAYERS = range(36)


def main():
    rec = data.of("s_record", RECORD)
    u = pd.read_parquet(f"{rec}/users.parquet")
    trained = np.flatnonzero(~u.held_out.to_numpy())
    names = [c for c in [*users.labels(""), *(f"rate_{f}" for f in users.FLAGS)] if u[c].notna().sum() > 500 and u[c].std() > 0]
    lab = u.iloc[trained][names].to_numpy(dtype=np.float64)
    us = units.every()
    torch.manual_seed(SEED)
    out, prev = {}, None
    for l in LAYERS:
        x = torch.as_tensor(np.load(f"{rec}/neurons_{l}.npy", mmap_mode="r")[trained].astype(np.float32)).cuda()
        z = (x - x.mean(0)) / x.std(0).clamp(min=1e-6)
        _, s, v = torch.pca_lowrank(z, q=AXES, center=False, niter=4)
        pcs = (z @ v).cpu().numpy()
        share = (s**2 / (len(z) - 1) / z.shape[1]).cpu().numpy()
        corr = lambda a, b: float(pd.Series(a).corr(pd.Series(b)))
        by_label = [{n: round(corr(pcs[:, k], lab[:, j]), 3) for j, n in enumerate(names)} for k in range(AXES)]
        rec_l = dict(share=[round(float(v_), 4) for v_ in share], labels=[dict(sorted(d.items(), key=lambda kv: -abs(kv[1] if kv[1] == kv[1] else 0))[:6]) for d in by_label],
                     units={x_.name: [round(corr(pcs[:, k], (z @ torch.as_tensor(x_.vector()).cuda()).cpu().numpy()), 3) for k in range(AXES)] for x_ in us if x_.layer == l})
        if prev is not None:
            rec_l["from_previous"] = [[round(corr(pcs[:, k], prev[:, j]), 3) for j in range(AXES)] for k in range(AXES)]
        out[l], prev = rec_l, pcs
        print(l, "share", rec_l["share"][:4], "| PC1", list(rec_l["labels"][0].items())[:3], "| PC2", list(rec_l["labels"][1].items())[:3], flush=True)
    json.dump(out, open(f"{data.out()}/axes.json", "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
