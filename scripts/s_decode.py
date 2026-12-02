"""What of a user's profile can be read off OneRec-8B-Pro's neurons at the moment it recommends to them,
and is it more than the videos it was given say by themselves? From a run of s_record, for each label of
the profile (users.labels) and of what users did with their videos, and for each layer: a linear read-out
of the layer's 12288 neurons, fitted on 4800 trained users, its strength chosen on 1200 others, and scored
on the users held out, who never trained the model (AUC, or Spearman's rho for a number). Beside it the
same read-out of what the videos say without the model (the share of each first code among them), of the
mean of the model's own embeddings of their codes, and of the model's prediction of the next first code.

The read-out of each layer is kept as a direction in its neurons (directions.npz).

Then single neurons. For each label, the ten neurons of any layer whose activation best tells its users
apart among the 6000 trained users, beside the best any neuron does with the label shuffled among users;
how well each does among held-out users; how well once what the first codes watched predict of the neuron
is taken out of it; and the first codes most over-watched by the users it fires most for, with captions of
videos that carry them.

python -m scripts.s_decode <run of s_record>
"""

import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer

from cassandra import data, items, model, users

FIT, SEED, TOP, SHUFFLES, FOLDS = 4800, 0, 10, 5, 5
MIN_TRAINED, MIN_HELD = 50, 20  # users on each side of a 0/1 label
LAMBDAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
LAYERS = range(36)


def score(y, p):
    return roc_auc_score(y, p) if set(np.unique(y)) <= {0.0, 1.0} else spearmanr(y, p).statistic


def standard(x, rows):
    """`x` as a float32 tensor on the GPU, each column centred and scaled on `rows` (a column constant there is
    only centred), and the centre and scale."""
    x = torch.as_tensor(np.asarray(x, dtype=np.float32)).cuda()
    mu, sd = x[rows].mean(0), x[rows].std(0)
    sd = torch.where(sd > 0, sd, 1.0)
    return (x - mu) / sd, mu, sd


def readout(x, y, fit, val, test, cache):
    """Ridge on `fit`, its strength chosen by score on `val`: (val score, test score, strength, weights). Rows
    where y is NaN are left out; the eigendecomposition of each set of fitting rows is kept in `cache`."""
    fit, val, test = (r[~np.isnan(y[r])] for r in (fit, val, test))
    xf = x[fit]
    key = fit.tobytes()
    if key not in cache:
        cache[key] = torch.linalg.eigh((xf @ xf.T).double())
    e, q = cache[key]
    qy = q.T @ torch.as_tensor(y[fit] - y[fit].mean()).cuda().double()
    best = None
    for lam in LAMBDAS:
        w = (xf.T.double() @ (q @ (qy / (e + lam * e.sum() / len(fit))))).float()
        s = score(y[val], (x[val] @ w).cpu().numpy())
        if best is None or s > best[0]:
            best = (s, w, lam)
    held = score(y[test], (x[test] @ best[1]).cpu().numpy()) if len(test) else np.nan
    return best[0], held, best[2], best[1].cpu().numpy()


def ranks(x):
    """Each column's ranks, 1 to n; ties are ranked in row order, which nothing here depends on."""
    x = torch.as_tensor(np.asarray(x, dtype=np.float32)).cuda()
    return x.argsort(0).argsort(0).float() + 1


def effects(r, y):
    """Each column's AUC - 0.5 for a 0/1 `y`, or Spearman's rho for a number, from the columns' ranks `r` over the same rows as y."""
    if set(np.unique(y)) <= {0.0, 1.0}:
        pos = torch.as_tensor(y == 1).cuda()
        n1, n0 = pos.sum().item(), (~pos).sum().item()
        return ((r[pos].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0) - 0.5).cpu().numpy()
    ry = torch.as_tensor(rankdata(y).astype(np.float32)).cuda()
    rc, ry = r - r.mean(0), ry - ry.mean()
    return ((rc * ry[:, None]).sum(0) / (rc.norm(dim=0) * ry.norm()).clamp(min=1e-9)).cpu().numpy()


def oof(x, ys, rows, lam=1.0):
    """Out-of-fold ridge predictions of each column of `ys` from `x`, over `rows` (FOLDS folds, strength lam)."""
    p = np.zeros((len(rows), ys.shape[1]), dtype=np.float32)
    folds = np.array_split(np.random.default_rng(SEED).permutation(len(rows)), FOLDS)
    for f in folds:
        tr = np.setdiff1d(np.arange(len(rows)), f)
        xf = x[rows[tr]]
        k = xf @ xf.T
        y = torch.as_tensor(ys[tr] - ys[tr].mean(0)).cuda()
        c = torch.linalg.solve(k + lam * k.diagonal().mean() * torch.eye(len(tr), device=k.device), y)
        p[f] = (x[rows[f]] @ (xf.T @ c)).cpu().numpy() + ys[tr].mean(0)
    return p


def main():
    rec = data.of("s_record", sys.argv[1])
    u = pd.read_parquet(f"{rec}/users.parquet")
    trained, held = np.flatnonzero(~u["held_out"]), np.flatnonzero(u["held_out"])
    y = {c: u[c].to_numpy(dtype=np.float64) for c in [*users.labels(""), *(f"rate_{f}" for f in users.FLAGS)]}
    few = lambda v, n: set(np.unique(v[~np.isnan(v)])) <= {0.0, 1.0} and min(np.nansum(v), np.sum(v == 0)) < n
    names = [c for c, v in y.items() if np.nanstd(v[trained]) > 0 and not few(v[trained], MIN_TRAINED) and (np.isnan(v[held]).all() or not few(v[held], MIN_HELD))]
    print(f"labels read: {names}; too few users on one side: {sorted(set(y) - set(names))}", flush=True)
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(trained)
    fit, val = perm[:FIT], perm[FIT:]
    print(f"{len(fit)} fit, {len(val)} val, {len(held)} held out", flush=True)
    print(u.loc[held, names].mean().round(3).to_dict(), flush=True)

    flat = np.concatenate([p[-users.MAX :] for p in u["pids"]])
    abc = items.codes().reindex(flat).to_numpy()
    a = abc[:, 0]
    owner = np.repeat(np.arange(len(u)), u["videos"].to_numpy())
    shares = {}
    for j, k in enumerate("abc"):
        shares[k] = np.zeros((len(u), 8192), dtype=np.float32)
        np.add.at(shares[k], (owner, abc[:, j]), 1)
        shares[k] /= shares[k].sum(1, keepdims=True)
    tok = AutoTokenizer.from_pretrained(model.MODEL)
    emb = model.embeddings().float()
    tid = {k: tok.convert_tokens_to_ids([f"<s_{k}_{i}>" for i in range(8192)]) for k in "abc"}
    mean_emb = np.concatenate([shares[k] @ emb[tid[k]].numpy() for k in "abc"], 1)  # the mean over a user's videos of each code's embedding
    shares = shares["a"]

    reps = {"first codes watched": lambda: shares, "code embeddings": lambda: mean_emb, "predicted first code": lambda: np.load(f"{rec}/first.npy")}
    reps |= {f"layer {l}": (lambda l=l: np.load(f"{rec}/neurons_{l}.npy", mmap_mode="r")) for l in LAYERS}
    out = data.out()
    rows, weights = [], {}
    for rep, get in reps.items():
        (x, mu, sd), cache = standard(get(), fit), {}
        for c in names:
            v, t, lam, w = readout(x, y[c], fit, val, held, cache)
            rows.append(dict(label=c, representation=rep, val=v, held_out=t, strength=lam, n_held=int((~np.isnan(y[c][held])).sum())))
            if rep.startswith("layer"):
                weights[f"{c}|{rep.split()[1]}"] = w / sd.cpu().numpy()  # a direction in the neurons as recorded
        print(rep, {r["label"]: round(r["held_out"], 3) for r in rows[-len(names) :]}, flush=True)
        del x, cache
    np.savez(f"{out}/directions.npz", **weights)
    readouts = pd.DataFrame(rows)
    readouts.to_csv(f"{out}/readout.csv", index=False)

    top = {c: [] for c in names}
    null = {c: np.zeros(SHUFFLES) for c in names}
    for l in LAYERS:
        x = np.load(f"{rec}/neurons_{l}.npy").astype(np.float32)
        xt, xh, by_rows = x[trained], x[held], {}
        for c in names:
            yt, yh = y[c][trained], y[c][held]
            kt, kh = ~np.isnan(yt), ~np.isnan(yh)
            if kt.tobytes() not in by_rows:
                by_rows[kt.tobytes()] = ranks(xt[kt])
            r = by_rows[kt.tobytes()]
            e = effects(r, yt[kt])
            for j in np.argsort(-np.abs(e))[:TOP]:
                top[c].append(dict(label=c, layer=l, neuron=int(j), trained=float(e[j]), held_out=np.nan))
            for s in range(SHUFFLES):
                null[c][s] = max(null[c][s], np.abs(effects(r, np.random.default_rng(s).permutation(yt[kt]))).max())
            mine = [t for t in top[c] if t["layer"] == l]
            if mine and kh.any():
                for t, v in zip(mine, effects(ranks(xh[kh][:, [t["neuron"] for t in mine]]), yh[kh])):
                    t["held_out"] = float(v)
        top = {c: sorted(t, key=lambda r: -abs(r["trained"]))[:TOP] for c, t in top.items()}
        del by_rows
        print(f"layer {l} done", flush=True)

    xs = standard(shares, trained)[0]
    described = []
    for c in names:
        acts = np.stack([np.load(f"{rec}/neurons_{t['layer']}.npy", mmap_mode="r")[:, t["neuron"]].astype(np.float32) for t in top[c]], 1)
        rest = acts[trained] - oof(xs, acts[trained], trained)
        kt = ~np.isnan(y[c][trained])
        beyond = effects(ranks(rest[kt]), y[c][trained][kt])
        for t, b, col in zip(top[c], beyond, acts.T):
            hot = trained[np.argsort(-col[trained])[: len(trained) // 20]]
            lift = shares[hot].mean(0) - shares[trained].mean(0)
            t |= dict(null_max=float(null[c].max()), beyond_codes=float(b), codes=[int(k) for k in np.argsort(-lift)[:5]])
            described.append(t)
    pick = {}  # first code -> videos carrying it, from the two trained users who watched it most
    for k in {k for t in described for k in t["codes"][:3]}:
        for who in trained[np.argsort(-shares[trained][:, k])[:2]]:
            pick.setdefault(k, []).extend(flat[(owner == who) & (a == k)][:2].tolist())
    caps = items.captions({q for v in pick.values() for q in v})
    for t in described:
        t["captions"] = {k: [caps.get(q, "")[:80] for q in pick[k]] for k in t["codes"][:3]}
    pd.DataFrame(described).to_json(f"{out}/neurons.json", orient="records", force_ascii=False, indent=1)
    best = readouts.loc[readouts.groupby("label")["val"].idxmax()]
    base = readouts[readouts.representation == "first codes watched"].set_index("label")
    for _, r in best.iterrows():
        n = [t for t in described if t["label"] == r.label][0]
        print(f"{r.label}: best {r.representation} val {r.val:.3f} held {r.held_out:.3f} | first codes val {base.loc[r.label, 'val']:.3f} held {base.loc[r.label, 'held_out']:.3f}"
              f" | top neuron L{n['layer']}.{n['neuron']} {n['trained']:+.3f} held {n.get('held_out', np.nan):+.3f} beyond codes {n['beyond_codes']:+.3f} (shuffled max {n['null_max']:.3f})", flush=True)


if __name__ == "__main__":
    main()
