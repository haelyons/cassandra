"""What reads each chosen neuron, and what does its reading do to the recommendation? For each neuron of
units.CHOSEN, the USERS trained users of a run of s_units whose videos move it most (the sum over their videos
of its activation's size): each history as it is, with the neuron multiplied by 0 and by DOSE at every token
of the history (what it says of the videos, wherever later layers carry it), and at the end alone (what it
says there). At the end, for each: every MLP neuron of the later layers, the output of every attention head
of the later layers, and the prediction of the next video's first code.

A change is taken from 0 to DOSE and divided by DOSE: the neuron's own contribution, where it adds linearly.
A reader's effect is that change in its activation at the end, in standard deviations of the reader across
trained users there (s_record), with its t over users. Each of the TOP readers is told by the profile labels
its activation at the end correlates with most across trained users, by the first codes its output raises
most, and by its weights: the cosine of its gate and up weights, after its layer's norm, with the neuron's
output. A head's effect is the size of its output's change at the end over the size of its output. The
prediction's change is told by the first codes it raises and lowers most, the KL from the neuron at 0, and
how it goes with the neuron's mean activation at videos of each first code (Spearman's rho over codes seen at
least MIN_SEEN times in the run's histories): above 0, the neuron moves the recommendation toward what it fires for.

Kept in ~/data/runs/s_reach/<run>/: reach.json, and effects.npz (each neuron's mean effect on every later
neuron, by scope).

python -m scripts.s_reach <run of s_units>
"""

import contextlib
import json
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from cassandra import data, items, model, units, users

RECORD, USERS, BATCH, DOSE, TOP, HEADS, MIN_SEEN, MIN_T = "20261202-1848bf7", 40, 4, 3.0, 15, 10, 30, 4.0
LAYERS = range(36)
SCOPES = {"history": slice(None, -1), "end": slice(-1, None)}


class Watch:
    """Within `with`, keeps at the last position the neurons and the attention heads' outputs of `layers`."""

    def __init__(self, m, layers):
        self.m, self.layers, self.neurons, self.heads = m, layers, {}, {}

    def __enter__(self):
        def keep(store, l):
            def hook(mod, args):
                store[l] = args[0][:, -1].float()
            return hook

        L = self.m.model.layers
        self.handles = [L[l].mlp.down_proj.register_forward_pre_hook(keep(self.neurons, l)) for l in self.layers]
        self.handles += [L[l].self_attn.o_proj.register_forward_pre_hook(keep(self.heads, l)) for l in self.layers]
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()


def kl(p, q):
    return float((p.exp() * (p - q)).sum(-1).mean())


def main():
    src, rec = data.of("s_units", sys.argv[1]), data.of("s_record", RECORD)
    t = pd.read_parquet(f"{src}/items.parquet")
    who = pd.read_parquet(f"{rec}/users.parquet").set_index("uid")
    trained = np.flatnonzero(~who.held_out.to_numpy())
    labels = [c for c in [*users.labels(""), *(f"rate_{f}" for f in users.FLAGS)] if who[c].notna().sum() > 500 and who[c].std() > 0]
    lab = who.iloc[trained][labels]
    sd = {l: np.load(f"{rec}/neurons_{l}.npy", mmap_mode="r")[trained].astype(np.float32).std(0) for l in LAYERS}
    chosen = [u for u in units.every() if not units.control(u)]
    tok, m = model.load()
    first = torch.tensor(tok.convert_tokens_to_ids([f"<s_a_{i}>" for i in range(8192)])).cuda()
    with torch.no_grad():
        head = m.lm_head.weight[first].float() * m.model.norm.weight.float()
    L = m.model.layers
    out, effects, need = {}, {}, set()
    for u in chosen:
        l, n = u.layer, u.neuron
        later = list(range(l + 1, 36))
        size = t[~t.held_out].assign(s=lambda d: d[u.name].abs()).groupby("uid").s.sum()
        uids = size.nlargest(USERS).index.to_numpy()
        ids = [model.ids(tok, users.prompt(tok, who.loc[uid, "pids"])) for uid in uids]
        acc = {s: dict(sum={j: 0 for j in later}, sq={j: 0 for j in later}, heads={j: 0 for j in later}, size={j: 0 for j in later}, pred=0, kl_dose=0.0, kl_clean=0.0) for s in SCOPES}
        for k in range(0, USERS, BATCH):
            x, mask = model.padded(ids[k : k + BATCH], tok.pad_token_id, left=True)
            pos = (mask.cumsum(-1) - 1).clamp(min=0)
            got = {}
            with torch.no_grad():
                cache = m(input_ids=x[:, :-1], attention_mask=mask[:, :-1], position_ids=pos[:, :-1], use_cache=True).past_key_values
                for name, scope, factor in (("clean", None, None), ("end 0", "end", 0.0), ("end dose", "end", DOSE)):
                    with Watch(m, later) as w:
                        with model.Scale(m, l, n, factor, SCOPES["end"]) if scope else contextlib.nullcontext():
                            o = m(input_ids=x[:, -1:], attention_mask=mask, position_ids=pos[:, -1:], past_key_values=cache, use_cache=True)
                        cache.crop(x.shape[1] - 1)
                    got[name] = (dict(w.neurons), dict(w.heads), torch.log_softmax(o.logits[:, -1, first].float(), -1))
                for name, factor in (("history 0", 0.0), ("history dose", DOSE)):
                    with Watch(m, later) as w, model.Scale(m, l, n, factor, SCOPES["history"]):
                        o = m(input_ids=x, attention_mask=mask, position_ids=pos, logits_to_keep=1)
                    got[name] = (dict(w.neurons), dict(w.heads), torch.log_softmax(o.logits[:, -1, first].float(), -1))
            for s in SCOPES:
                lo, hi = got[f"{s} 0"], got[f"{s} dose"]
                for j in later:
                    d = ((hi[0][j] - lo[0][j]) / DOSE / torch.as_tensor(sd[j]).cuda().clamp(min=1e-6)).cpu().numpy()
                    acc[s]["sum"][j] = acc[s]["sum"][j] + d.sum(0)
                    acc[s]["sq"][j] = acc[s]["sq"][j] + (d**2).sum(0)
                    dh = ((hi[1][j] - lo[1][j]) / DOSE).view(len(x), 32, 128).norm(dim=-1)
                    acc[s]["heads"][j] = acc[s]["heads"][j] + dh.sum(0).cpu().numpy()
                    acc[s]["size"][j] = acc[s]["size"][j] + got["clean"][1][j].view(len(x), 32, 128).norm(dim=-1).sum(0).cpu().numpy()
                acc[s]["pred"] = acc[s]["pred"] + ((hi[2] - lo[2]) / DOSE).sum(0).cpu().numpy()
                acc[s]["kl_dose"] += kl(hi[2], lo[2]) * len(x)
                acc[s]["kl_clean"] += kl(got["clean"][2], lo[2]) * len(x)
        seen = t.groupby("a")[u.name].agg(["mean", "size"])
        seen = seen[seen["size"] >= MIN_SEEN]
        res = dict(layer=l, neuron=n, users=len(uids))
        for s in SCOPES:
            a = acc[s]
            pred = a["pred"] / USERS
            rho = spearmanr(pred[seen.index.to_numpy()], seen["mean"].to_numpy()).statistic
            r = dict(kl_dose=a["kl_dose"] / USERS, kl_clean=a["kl_clean"] / USERS, toward_fired=float(rho),
                     raises=[int(c) for c in np.argsort(-pred)[:8]], lowers=[int(c) for c in np.argsort(pred)[:8]])
            rows = []
            for j in later:
                mean = a["sum"][j] / USERS
                se = np.sqrt(np.maximum(a["sq"][j] / USERS - mean**2, 1e-12) / (USERS - 1))
                for k in np.argsort(-np.abs(mean))[: 4 * TOP]:
                    if abs(mean[k] / se[k]) >= MIN_T:
                        rows.append(dict(layer=j, neuron=int(k), effect_sd=round(float(mean[k]), 4), t=round(float(mean[k] / se[k]), 1)))
                effects[f"{u.name}|{s}|{j}"] = mean.astype(np.float32)
            r["readers"] = sorted(rows, key=lambda x: -abs(x["effect_sd"]))[:TOP]
            hs = [dict(layer=j, head=h, change=round(float(a["heads"][j][h] / a["size"][j][h]), 4)) for j in later for h in range(32)]
            r["heads"] = sorted(hs, key=lambda x: -x["change"])[:HEADS]
            res[s] = r
            need |= set(r["raises"] + r["lowers"])
        with torch.no_grad():
            o_n = L[l].mlp.down_proj.weight[:, n].float()
            for s in SCOPES:
                for x_ in res[s]["readers"]:
                    j, k = x_["layer"], x_["neuron"]
                    act = np.load(f"{rec}/neurons_{j}.npy", mmap_mode="r")[trained, k].astype(np.float32)
                    cor = lab.apply(lambda c: pd.Series(act).corr(pd.Series(c.to_numpy())))
                    cor = cor.reindex(cor.abs().sort_values(ascending=False).index[:3])
                    w = {f"cos_{g}": round(float(torch.nn.functional.cosine_similarity(o_n, getattr(L[j].mlp, f"{g}_proj").weight[k].float() * L[j].post_attention_layernorm.weight.float(), dim=0)), 3)
                         for g in ("gate", "up")}
                    raised = torch.argsort(-(head @ L[j].mlp.down_proj.weight[:, k].float()))[:3].tolist()
                    need |= set(raised)
                    x_ |= dict(profile={c: round(float(v), 3) for c, v in cor.items()}, raises=raised, **w)
        out[u.name] = res
        h, e = res["history"], res["end"]
        print(f"{u.name} history: kl {h['kl_dose']:.4f} toward_fired {h['toward_fired']:+.3f} readers {[(f'L{r_['layer']}.{r_['neuron']}', r_['effect_sd'], r_['t']) for r_ in h['readers'][:4]]} "
              f"heads {[(f'L{x_['layer']}.h{x_['head']}', x_['change']) for x_ in h['heads'][:3]]} | end: kl {e['kl_dose']:.4f} toward_fired {e['toward_fired']:+.3f} "
              f"readers {[(f'L{r_['layer']}.{r_['neuron']}', r_['effect_sd'], r_['t']) for r_ in e['readers'][:3]]}", flush=True)
    ex = t.drop_duplicates("a").set_index("a")["pid"]  # a video carrying each first code seen in the run's histories
    caps = items.captions(ex.reindex(sorted(need)).dropna().astype(np.int64).tolist())
    out["captions"] = {int(c): caps.get(ex.get(c), "")[:120] for c in need if c in ex.index}
    d = data.out()
    json.dump(out, open(f"{d}/reach.json", "w"), ensure_ascii=False, indent=1)
    np.savez(f"{d}/effects.npz", **effects)


if __name__ == "__main__":
    main()
