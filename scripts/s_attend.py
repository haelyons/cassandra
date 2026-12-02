"""Which attention heads, at the end where the next video is predicted, look at the videos a chosen neuron
fires for? For USERS trained users of a run of s_units, each head's attention from the end to each video of
the history (summed over the video's five tokens), against each chosen neuron's activation at that video
(s_units): Spearman's rho over the user's videos, its mean over users, for every head of a later layer than the
neuron; and the share of the head's attention on the DROP videos the neuron is most active at, over its
share on as many at random. A head whose attention follows the neuron's activation is placed to carry what the
neuron says of the videos to the end; s_reach measures whether its output there moves with the neuron.

Kept in ~/data/runs/s_attend/<run>/attend.json: per neuron, the TOP heads by mean rho, with their lift.

python -m scripts.s_attend <run of s_units>
"""

import json
import sys

import numpy as np
import pandas as pd
import torch

from cassandra import data, model, units, users

RECORD, USERS, DROP, TOP, SEED = "20261202-1848bf7", 150, 20, 10, 0
SID_END = "<|sid_end|>"


def main():
    rng = np.random.default_rng(SEED)
    t = pd.read_parquet(f"{data.of('s_units', sys.argv[1])}/items.parquet")
    who = pd.read_parquet(f"{data.of('s_record', RECORD)}/users.parquet").set_index("uid")
    chosen = [u for u in units.every() if not units.control(u)]
    uids = rng.choice(t[~t.held_out].uid.unique(), USERS, replace=False)
    tok, m = model.load(attention="eager")
    end_id = tok.convert_tokens_to_ids(SID_END)
    seen = {}

    def keep(j):
        def hook(mod, args, out):
            seen[j] = out[1][0, :, -1, :].float()  # heads x positions: what the last position attends to
        return hook

    handles = [m.model.layers[j].self_attn.register_forward_hook(keep(j)) for j in range(36)]
    rho = {u.name: np.zeros((36, 32)) for u in chosen}
    lift = {u.name: np.zeros((36, 32)) for u in chosen}
    for k, uid in enumerate(uids):
        x = torch.tensor([model.ids(tok, users.prompt(tok, who.loc[uid, "pids"]))]).cuda()
        with torch.no_grad():
            m(input_ids=x, logits_to_keep=1)
        ends = np.flatnonzero(x[0].cpu().numpy() == end_id)
        att = torch.stack([seen[j] for j in range(36)])  # 36 x 32 x positions
        per_video = torch.stack([att[:, :, e - 4 : e + 1].sum(-1) for e in ends], -1).cpu().numpy()  # 36 x 32 x videos
        h = t[t.uid == uid].sort_values("position")
        if len(h) != len(ends):
            raise ValueError(f"user {uid}: {len(ends)} videos in the prompt, {len(h)} in s_units")
        z = lambda v: (v - v.mean(-1, keepdims=True)) / v.std(-1, keepdims=True).clip(min=1e-9)
        heads_z = z(np.argsort(np.argsort(per_video.reshape(-1, len(ends)), 1), 1).astype(np.float64))  # each head's ranks over the videos
        for u in chosen:
            a = h[u.name].to_numpy()
            rho[u.name] += (heads_z @ z(np.argsort(np.argsort(a)).astype(np.float64)) / len(a)).reshape(36, 32)
            top, rand = np.argsort(a)[-DROP:], rng.choice(len(a), DROP, replace=False)
            lift[u.name] += (per_video[:, :, top].sum(-1) / per_video[:, :, rand].sum(-1).clip(min=1e-9))
        if k % 25 == 0:
            print(f"{k + 1}/{USERS} users", flush=True)
    for h in handles:
        h.remove()
    out = {}
    for u in chosen:
        r_, l_ = rho[u.name] / USERS, lift[u.name] / USERS
        heads = [dict(layer=j, head=h_, rho=round(float(r_[j, h_]), 3), lift=round(float(l_[j, h_]), 2)) for j in range(u.layer + 1, 36) for h_ in range(32)]
        out[u.name] = sorted(heads, key=lambda x: -x["rho"])[:TOP]
        print(u.name, [(f"L{x['layer']}.h{x['head']}", x["rho"], x["lift"]) for x in out[u.name][:5]], flush=True)
    json.dump(out, open(f"{data.out()}/attend.json", "w"), indent=1)


if __name__ == "__main__":
    main()
