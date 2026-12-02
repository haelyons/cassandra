"""What does each unit write, what reads it, what writes it, and which neurons move with it across users?

For each unit of a set (cassandra/units.py): its output, the vector down_proj writes into the residual stream for an
activation of 1, as the final norm and the head read it on the 8192 first codes: the TOP it raises most and
the TOP it lowers most. The TOP neurons of later layers whose gate or up weights, after their layer's norm,
are most aligned with that output (cosine), and for a neuron the TOP of earlier layers whose outputs are most
aligned with its own gate and up weights; each with how many standard deviations it lies from the cosines of
its layer's other neurons. And the FAMILY neurons of any layer whose activation at the moment of
recommendation (s_record) correlates most with the unit's across trained users.

Kept in ~/data/runs/s_circuit/<run>/circuit.json.

python -m scripts.s_circuit <set>
"""

import json
import sys

import numpy as np
import pandas as pd
import torch

from cassandra import data, model, units

RECORD, TOP, FAMILY = "20261202-1848bf7", 10, 20
LAYERS = range(36)


def aligned(vec, mats, layers, top):
    """The `top` rows of any of `mats` (layer -> rows x 4096) most aligned with `vec` by |cosine|, with their layer, row, cosine and z within their layer."""
    found = []
    v = torch.nn.functional.normalize(vec.float(), dim=0)
    for l in layers:
        c = torch.nn.functional.normalize(mats[l].float(), dim=1) @ v
        z = (c - c.mean()) / c.std()
        for j in torch.argsort(-c.abs())[:top].tolist():
            found.append(dict(layer=l, neuron=j, cos=round(c[j].item(), 4), z=round(z[j].item(), 1)))
    return sorted(found, key=lambda r: -abs(r["cos"]))[:top]


def main():
    us = units.SETS[sys.argv[1]]()
    tok, m = model.load()
    L = m.model.layers
    with torch.no_grad():
        first = torch.tensor(tok.convert_tokens_to_ids([f"<s_a_{i}>" for i in range(8192)])).cuda()
        head = m.lm_head.weight[first].float() * m.model.norm.weight.float()  # the head as it reads the final norm's output
        read = {l: {k: getattr(L[l].mlp, f"{k}_proj").weight * L[l].post_attention_layernorm.weight for k in ("gate", "up")} for l in LAYERS}
        write = {l: L[l].mlp.down_proj.weight.T for l in LAYERS}  # 12288 x 4096: each neuron's output
        out = {}
        for u in us:
            v = torch.as_tensor(u.vector()).to(m.device, m.dtype)
            o = L[u.layer].mlp.down_proj.weight @ v
            logits = head @ o.float()
            later = range(u.layer + 1, 36)
            rec = dict(layer=u.layer, neuron=u.neuron, raises=[int(i) for i in torch.argsort(-logits)[:TOP]], lowers=[int(i) for i in torch.argsort(logits)[:TOP]],
                       logit_sd=float(logits.std()), read_by_gate=aligned(o, {l: read[l]["gate"] for l in later}, later, TOP),
                       read_by_up=aligned(o, {l: read[l]["up"] for l in later}, later, TOP))
            if u.neuron is not None:
                earlier = range(u.layer)
                rec |= {f"written_for_{k}": aligned(read[u.layer][k][u.neuron], write, earlier, TOP) for k in ("gate", "up")}
            out[u.name] = rec
    del m, L, head, read, write
    torch.cuda.empty_cache()

    rec = data.of("s_record", RECORD)
    trained = np.flatnonzero(~pd.read_parquet(f"{rec}/users.parquet", columns=["held_out"])["held_out"].to_numpy())
    z = lambda x: (x - x.mean(0)) / x.std(0).clamp(min=1e-6)
    ends = {}
    for l in sorted({u.layer for u in us}):
        x = torch.as_tensor(np.load(f"{rec}/neurons_{l}.npy", mmap_mode="r")[trained].astype(np.float32)).cuda()
        for u in us:
            if u.layer == l:
                ends[u.name] = z(x @ torch.as_tensor(u.vector()).cuda())
    best = {u.name: [] for u in us}
    for l in LAYERS:
        x = z(torch.as_tensor(np.load(f"{rec}/neurons_{l}.npy", mmap_mode="r")[trained].astype(np.float32)).cuda())
        for u in us:
            r = (x * ends[u.name][:, None]).mean(0)
            if l == u.layer and u.neuron is not None:
                r[u.neuron] = 0
            for j in torch.argsort(-r.abs())[:FAMILY].tolist():
                best[u.name].append(dict(layer=l, neuron=j, r=round(r[j].item(), 3)))
    for u in us:
        out[u.name]["family"] = sorted(best[u.name], key=lambda r: -abs(r["r"]))[:FAMILY]
    json.dump(out, open(f"{data.out()}/circuit.json", "w"), indent=1)
    for name, r in out.items():
        print(name, "| family", [(f"L{f['layer']}.{f['neuron']}", f["r"]) for f in r["family"][:6]], "| read by", [(f"L{f['layer']}.{f['neuron']}", f["cos"], f["z"]) for f in r["read_by_gate"][:3]], flush=True)


if __name__ == "__main__":
    main()
