"""Does what OneRec-8B-Pro's neurons hold about a user change what it recommends to them? For each label
read at AUC 0.6 or better among held-out users (s_decode, Spearman's rho + 0.5 for a number), 300 held-out
users' neurons at the moment of recommendation are moved by k times the difference between the mean
neurons of the label's trained users and of the other trained users (k = -1, -1/2, +1/2, +1), at the layer
where the read-out does best and at every layer at once, and the model's prediction of the next video's
first code is read again. Is the change toward the first codes the label's users watch more than the
others do (Spearman's rho over codes the trained users watch at least MIN_SHARE of the time), how large is
it (KL from the unmoved prediction), and how much probability does it move onto the label's 200 most
over-watched codes? Beside it the same moves along a random direction of the same size at each layer, and
the floor any move at all sets in bfloat16: a random move a thousandth that size.

python -m scripts.s_steer <run of s_record> <run of s_decode>
"""

import json
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from cassandra import data, items, model, users

N, BATCH, SEED = 300, 4, 0
READ = 0.6
PUSH = (-1.0, -0.5, 0.5, 1.0)
MIN_SHARE, LEANEST, FLOOR = 1e-4, 200, 1e-3
LAYERS = range(36)


def main():
    rec, dec = data.of("s_record", sys.argv[1]), data.of("s_decode", sys.argv[2])
    u = pd.read_parquet(f"{rec}/users.parquet")
    r = pd.read_csv(f"{dec}/readout.csv")
    r = r[r.representation.str.startswith("layer")]
    binary = {c: set(u[c].dropna().unique()) <= {0.0, 1.0} for c in r.label.unique()}
    best = r.loc[r.groupby("label")["val"].idxmax()].set_index("label")
    best = best[[(v if binary[c] else v + 0.5) >= READ for c, v in best.held_out.items()]]
    at = {c: int(x.split()[1]) for c, x in best.representation.items()}
    print("moved, at layer:", at, flush=True)
    trained, held = np.flatnonzero(~u.held_out), np.flatnonzero(u.held_out)

    a = items.codes().reindex(np.concatenate([p[-users.MAX :] for p in u["pids"]]))["a"].to_numpy()
    shares = np.zeros((len(u), 8192), dtype=np.float32)
    np.add.at(shares, (np.repeat(np.arange(len(u)), u["videos"].to_numpy()), a), 1)
    shares = (shares / shares.sum(1, keepdims=True))[trained]
    watched = shares.mean(0) >= MIN_SHARE
    groups, lean = {}, {}
    for c in at:
        y = u[c].to_numpy()[trained]
        hi = y == 1 if binary[c] else y > np.nanmedian(y)
        lo = y == 0 if binary[c] else y <= np.nanmedian(y)
        groups[c] = (hi, lo)
        lean[c] = np.log(shares[hi].mean(0) + 1e-6) - np.log(shares[lo].mean(0) + 1e-6)
    rng = np.random.default_rng(SEED)
    diff = {c: {} for c in at}  # label -> layer -> mean neurons of its users minus the others'
    for l in LAYERS:
        x = np.load(f"{rec}/neurons_{l}.npy", mmap_mode="r")[trained].astype(np.float32)
        for c, (hi, lo) in groups.items():
            diff[c][l] = x[hi].mean(0) - x[lo].mean(0)
    moves = {}
    for c in at:
        rand = {l: rng.standard_normal(12288).astype(np.float32) for l in LAYERS}
        rand = {l: v * np.linalg.norm(diff[c][l]) / np.linalg.norm(v) for l, v in rand.items()}
        for scope, ls in (("best layer", [at[c]]), ("every layer", list(LAYERS))):
            for how, vec in (("label", diff[c]), ("random", rand)):
                for k in PUSH:
                    moves[(c, scope, how, k)] = {l: torch.as_tensor(k * vec[l]).cuda() for l in ls}
        moves[(c, "best layer", "floor", FLOOR)] = {at[c]: torch.as_tensor(FLOOR * rand[at[c]]).cuda()}

    tok, m = model.load()
    first_ids = torch.tensor(tok.convert_tokens_to_ids([f"<s_a_{i}>" for i in range(8192)])).cuda()
    who = rng.choice(held, N, replace=False)
    base, moved = [], {p: [] for p in moves}
    for k in range(0, N, BATCH):
        x, mask = model.padded([model.ids(tok, users.prompt(tok, p)) for p in u["pids"].iloc[who[k : k + BATCH]]], tok.pad_token_id, left=True)
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        with torch.no_grad():
            cache = m(input_ids=x[:, :-1], attention_mask=mask[:, :-1], position_ids=pos[:, :-1], use_cache=True).past_key_values

            def last():
                o = m(input_ids=x[:, -1:], attention_mask=mask, position_ids=pos[:, -1:], past_key_values=cache, use_cache=True)
                cache.crop(x.shape[1] - 1)
                return torch.log_softmax(o.logits[:, -1, first_ids].float(), -1).cpu().numpy()  # over first codes alone

            base.append(last())
            for p, add in moves.items():
                with model.Edit(m, add):
                    moved[p].append(last())
        if k // BATCH % 15 == 0:
            print(f"{k + BATCH}/{N} users", flush=True)
    base = np.concatenate(base)
    rows = []
    for (c, scope, how, k), v in moved.items():
        v = np.concatenate(v)
        change = (v - base).mean(0)
        top = np.argsort(-np.where(watched, lean[c], -np.inf))[:LEANEST]
        rows.append(dict(label=c, layer=at[c], scope=scope, move=how, k=k, toward_label=spearmanr(change[watched], lean[c][watched]).statistic,
                         kl=float((np.exp(v) * (v - base)).sum(1).mean()), mass_on_label_codes=float((np.exp(v)[:, top].sum(1) - np.exp(base)[:, top].sum(1)).mean()),
                         base_mass_on_label_codes=float(np.exp(base)[:, top].sum(1).mean())))
    t = pd.DataFrame(rows)
    out = data.out()
    t.to_csv(f"{out}/steer.csv", index=False)
    pd.set_option("display.width", 250)
    for col in ("toward_label", "kl", "mass_on_label_codes"):
        print(col, flush=True)
        print(t[t.move != "floor"].pivot_table(index=["label", "scope", "move"], columns="k", values=col).round(4).to_string(), flush=True)
    print(t[t.move == "floor"][["label", "kl", "toward_label"]].round(4).to_string(), flush=True)
    json.dump(dict(record=sys.argv[1], decode=sys.argv[2], n=N), open(f"{out}/args.json", "w"))


if __name__ == "__main__":
    main()
