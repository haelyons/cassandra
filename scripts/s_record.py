"""What do OneRec-8B-Pro's MLP neurons hold at the moment it is about to recommend a video? For 6000
users who trained the model and every held-out user with a profile, each given as RecIF's video task
gives them (users.prompt), every neuron of every layer at the position where the first code of the next
video is predicted, and the model's log-probability there of each of the 8192 first codes.

Kept in ~/data/runs/s_record/<run>/: neurons_<layer>.npy (users x 12288, float16), first.npy (users x
8192, float16) and users.parquet: each user's uid, whether held out, their videos, the rate at which
they long-viewed, liked, followed from, forwarded and marked not-interested the videos (trained users
only), and what their profile says (users.labels).

python -m scripts.s_record
"""

import numpy as np
import pandas as pd
import torch
from numpy.lib.format import open_memmap

from cassandra import data, model, users

TRAINED, BATCH, SEED = 6000, 8, 0
LAYERS = range(36)


def main():
    rng = np.random.default_rng(SEED)
    t = users.trained()
    t = t.iloc[rng.permutation(len(t))[:TRAINED]]
    rates = pd.DataFrame({f"rate_{f}": t[f].map(np.mean) for f in users.FLAGS})
    a = pd.concat([t[["pids", "profile"]].assign(held_out=False).join(rates), users.held_out().assign(held_out=True)])
    a = a.join(pd.DataFrame([users.labels(p) for p in a["profile"]], index=a.index)).drop(columns="profile")
    a["videos"] = a["pids"].map(lambda p: min(len(p), users.MAX))
    print(f"{(~a.held_out).sum()} trained users, {a.held_out.sum()} held out", flush=True)
    tok, m = model.load()
    first_ids = torch.tensor(tok.convert_tokens_to_ids([f"<s_a_{i}>" for i in range(8192)])).cuda()
    ids = [model.ids(tok, users.prompt(tok, p)) for p in a["pids"]]
    out = data.out()
    a.reset_index(names="uid").to_parquet(f"{out}/users.parquet")
    neurons = {l: open_memmap(f"{out}/neurons_{l}.npy", "w+", np.float16, (len(a), 12288)) for l in LAYERS}
    first = open_memmap(f"{out}/first.npy", "w+", np.float16, (len(a), 8192))
    run = model.Neurons(m, LAYERS)
    order = np.argsort([len(x) for x in ids])
    for k in range(0, len(order), BATCH):
        idx = order[k : k + BATCH]
        x, mask = model.padded([ids[i] for i in idx], tok.pad_token_id, left=True)
        last = torch.full((len(idx), 1), x.shape[1] - 1, device=x.device)
        o, kept = run(x, mask, last, position_ids=(mask.cumsum(-1) - 1).clamp(min=0), logits_to_keep=1)
        first[idx] = torch.log_softmax(o.logits[:, -1].float(), -1)[:, first_ids].half().cpu().numpy()
        for l in LAYERS:
            neurons[l][idx] = kept[l][:, 0].cpu().numpy()
        if k // BATCH % 100 == 0:
            print(f"{k + len(idx)}/{len(order)} users, {x.shape[1]} tokens", flush=True)
    for v in [*neurons.values(), first]:
        v.flush()
    print(a.drop(columns="pids").describe().T.to_string(), flush=True)


if __name__ == "__main__":
    main()
