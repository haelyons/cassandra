"""Does what OneRec-8B-Pro's neurons hold about a user change what it recommends to them? For each label
whose read-out (s_decode) tells held-out users apart at least as well as READ, at the layer where it does
so best among trained users: 300 held-out users' neurons at the moment of recommendation are pushed along
the read-out's direction by -2, -1, +1 and +2 times the spread of trained users along it, and the model's
prediction of the next video's first code, as a distribution over the 8192, is read again. Is the change toward the first codes that the
label's users watch more than other users do, and does it grow with the push? Beside it the same push
along a random direction of the same size in the same layer, and along the label's single best neuron.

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
READ = 0.65  # AUC, or Spearman's rho + 0.5
PUSH = (-2, -1, 1, 2)


def main():
    rec, dec = data.of("s_record", sys.argv[1]), data.of("s_decode", sys.argv[2])
    u = pd.read_parquet(f"{rec}/users.parquet")
    r = pd.read_csv(f"{dec}/readout.csv")
    r = r[r.representation.str.startswith("layer")]
    binary = {c: set(u[c].dropna().unique()) <= {0.0, 1.0} for c in r.label.unique()}
    best = r.loc[r.groupby("label")["val"].idxmax()].set_index("label")
    best = best[[(v if binary[c] else v + 0.5) >= READ for c, v in best.held_out.items()]]
    print("steered:", {c: (int(x.split()[1]), round(v, 3)) for c, x, v in zip(best.index, best.representation, best.held_out)}, flush=True)
    directions = np.load(f"{dec}/directions.npz")
    top = pd.read_json(f"{dec}/neurons.json").sort_values("trained", key=abs, ascending=False).groupby("label").head(1).set_index("label")
    trained, held = np.flatnonzero(~u.held_out), np.flatnonzero(u.held_out)

    a = items.codes().reindex(np.concatenate([p[-users.MAX :] for p in u["pids"]]))["a"].to_numpy()
    shares = np.zeros((len(u), 8192), dtype=np.float32)
    np.add.at(shares, (np.repeat(np.arange(len(u)), u["videos"].to_numpy()), a), 1)
    shares /= shares.sum(1, keepdims=True)
    rng = np.random.default_rng(SEED)
    pushes, lean = {}, {}
    for c in best.index:
        l = int(best.loc[c, "representation"].split()[1])
        d = directions[f"{c}|{l}"]
        x = np.load(f"{rec}/neurons_{l}.npy", mmap_mode="r")[trained].astype(np.float32)
        spread = (x @ d).std()
        y = u[c].to_numpy()[trained]
        hi = y == 1 if binary[c] else y > np.nanmedian(y)
        lo = y == 0 if binary[c] else y <= np.nanmedian(y)
        lean[c] = np.log(shares[trained][hi].mean(0) + 1e-5) - np.log(shares[trained][lo].mean(0) + 1e-5)  # which first codes the label's users watch more
        rand = rng.standard_normal(len(d)).astype(np.float32)
        rand *= np.linalg.norm(d) / np.linalg.norm(rand)
        n = top.loc[c]
        xn = np.load(f"{rec}/neurons_{n.layer}.npy", mmap_mode="r")[trained, n.neuron].astype(np.float32)
        one = np.zeros(12288, dtype=np.float32)
        one[n.neuron] = np.sign(n.trained)
        for k in PUSH:
            pushes[(c, "direction", k)] = {l: torch.as_tensor(k * spread * d / (d @ d)).cuda()}
            pushes[(c, "random", k)] = {l: torch.as_tensor(k * spread * rand / (rand @ rand)).cuda()}
            pushes[(c, "best neuron", k)] = {int(n.layer): torch.as_tensor(k * xn.std() * one).cuda()}

    tok, m = model.load()
    first_ids = torch.tensor(tok.convert_tokens_to_ids([f"<s_a_{i}>" for i in range(8192)])).cuda()
    who = rng.choice(held, N, replace=False)
    base, moved = [], {p: [] for p in pushes}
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
            for p, add in pushes.items():
                with model.Edit(m, add):
                    moved[p].append(last())
    base = np.concatenate(base)
    rows = []
    for (c, how, k), v in moved.items():
        change = (np.concatenate(v) - base).mean(0)
        keep = np.isfinite(lean[c])
        rows.append(dict(label=c, push=how, k=k, toward_label=spearmanr(change[keep], lean[c][keep]).statistic,
                         mean_abs_change=float(np.abs(change).mean()), kl=float((np.exp(np.concatenate(v)) * (np.concatenate(v) - base)).sum(1).mean())))
    t = pd.DataFrame(rows)
    out = data.out()
    t.to_csv(f"{out}/steer.csv", index=False)
    print(t.pivot_table(index=["label", "push"], columns="k", values="toward_label").round(3).to_string(), flush=True)
    print(t.pivot_table(index=["label", "push"], columns="k", values="kl").round(4).to_string(), flush=True)
    json.dump(dict(record=sys.argv[1], decode=sys.argv[2], n=N), open(f"{out}/args.json", "w"))


if __name__ == "__main__":
    main()
