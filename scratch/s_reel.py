"""What does the reel a neuron fires at most look like, and what does the neuron do over one person's scroll?
RecIF holds no frame of any video: the model reads a video as its three codes, and we can read it only by the
caption RecIF gives it (pid2caption's dense_caption). For each neuron of units.CHOSEN and each of its readers
(units.READERS), from s_units' recordings at the last token of every video of 1200 histories:
- its reels: the TOP videos of highest mean activation over the histories they are in, the TOP_REPEATED of
  highest among videos in 3 or more, and the OPPOSITE of lowest, each with its codes, its activation in each
  history it is in (KEEP at most) and its caption;
- the share of its variance over videos seen in 3 or more histories that is the video's own;
- its activation at every video, as a histogram, and at the end of every history;
- its mean activation at the videos of each first code seen MIN_CODE times or more, the BEST codes by it, and
  how far a code's mean goes with the mean of its NEIGHBOURS nearest in the model's input embedding
  (Spearman's rho over codes): near 1, what it fires for is a region of the space the model reads codes in;
and for each chosen neuron and each of its poles a scroll: the history that holds the most of its STRONGEST
activations at videos along the pole (ties: the furthest along it in sum), with its activation and its readers'
at every video and at the end, and the SPIKES videos furthest along the pole;
and the 8192 first codes placed by t-SNE of the model's input embeddings of them.

Kept in ~/data/runs/s_reel/<run>/reel.json.

python -m scratch.s_reel
"""

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from transformers import AutoTokenizer

from cassandra import data, items, model, units

CHOSEN_RUN, READERS_RUN = "20261202-f07d219", "20261202-f855dce"
TOP, TOP_REPEATED, OPPOSITE, KEEP, STRONGEST, SPIKES, BEST, MIN_CODE, NEIGHBOURS, BINS, CHARS, SHORT, SEED = 8, 6, 4, 40, 200, 6, 8, 5, 10, 60, 260, 70, 0
KEY = ["uid", "position", "pid"]


def recorded():
    """The two runs' recordings side by side: a row per user and video, and a row per user at the end."""
    a, r = (data.of("s_units", x) for x in (CHOSEN_RUN, READERS_RUN))
    chosen, readers = [f"L{l}.{n}" for l, n in units.CHOSEN], [f"L{l}.{n}" for l, n in units.READERS]
    ta, tr = pd.read_parquet(f"{a}/items.parquet"), pd.read_parquet(f"{r}/items.parquet")
    t = ta[KEY + ["held_out", "a"] + chosen].merge(tr[KEY + readers], on=KEY, validate="1:1")
    if not len(t) == len(ta) == len(tr):
        raise ValueError(f"the runs hold different videos: {len(ta)} and {len(tr)}, {len(t)} in both")
    ea, er = (pd.read_parquet(f"{x}/end.parquet").set_index("uid") for x in (a, r))
    end = ea[chosen].join(er[readers], how="inner")
    if not len(end) == len(ea) == len(er):
        raise ValueError(f"the runs hold different users: {len(ea)} and {len(er)}, {len(end)} in both")
    t["a"] = t["a"].astype(int)
    return t, end, chosen, readers


def r4(x):
    return [None if v != v else round(float(v), 4) for v in x]


def neighbours(seen):
    """The 8192 first codes placed in two dimensions, and for each code seen, its NEIGHBOURS nearest among the
    codes seen, by cosine of the model's input embeddings."""
    tok = AutoTokenizer.from_pretrained(model.MODEL)
    e = model.embeddings()[tok.convert_tokens_to_ids([f"<s_a_{i}>" for i in range(8192)])].float().numpy()
    xy = TSNE(2, init="pca", random_state=SEED, perplexity=30).fit_transform(PCA(50, random_state=SEED).fit_transform(e))
    u = e[seen] / np.linalg.norm(e[seen], axis=1, keepdims=True)
    sim = u @ u.T
    np.fill_diagonal(sim, -np.inf)
    return xy, np.argpartition(-sim, NEIGHBOURS, axis=1)[:, :NEIGHBOURS]


def main():
    t, end, chosen, readers = recorded()
    reads = {f"L{l}.{n}": v for (l, n), v in units.READERS.items()}
    n_code = t.groupby("a").size().reindex(range(8192), fill_value=0).to_numpy()
    seen = n_code >= MIN_CODE
    xy, near = neighbours(seen)
    codes = items.codes()
    repeated = t[t.groupby("pid")["uid"].transform("size") >= 3]
    out = dict(map=[[round(float(x), 2), round(float(y), 2)] for x, y in xy], code_n=n_code.tolist(), units={}, scrolls={})
    full, short = set(), set()
    for name in chosen + readers:
        s = t.groupby("pid")[name].agg(["mean", "size"])
        top, opp, rep = s.nlargest(TOP, "mean"), s.nsmallest(OPPOSITE, "mean"), s[s["size"] >= 3].nlargest(TOP_REPEATED, "mean")
        acts = t[t.pid.isin(top.index.union(opp.index).union(rep.index))].groupby("pid")[name].apply(lambda x: r4(x.head(KEEP)))
        reel = lambda d: [dict(pid=int(p), code=[int(v) for v in codes.loc[p]], mean=round(float(m), 4), n=int(k), acts=acts[p]) for p, m, k in d.itertuples()]
        m = t.groupby("a")[name].mean().reindex(range(8192)).to_numpy(dtype=float, copy=True)
        m[~seen] = np.nan
        rho = spearmanr(m[seen], m[seen][near].mean(1)).statistic
        best = []
        for a in np.argsort(-np.where(seen, m, -np.inf))[:BEST]:
            v = t[t.a == a]
            best.append(dict(a=int(a), mean=round(float(m[a]), 4), n=int(n_code[a]), pid=int(v.pid.iloc[int(np.argmax(v[name].to_numpy()))])))
        counts, edges = np.histogram(t[name], bins=BINS)
        out["units"][name] = dict(reads=reads.get(name), own=round(float(repeated.groupby("pid")[name].mean().var() / repeated[name].var()), 3),
                                  reels=reel(top), repeated=reel(rep), opposite=reel(opp), videos=dict(edges=r4(edges), counts=counts.tolist()), end=r4(end[name]),
                                  codes=r4(m), near_rho=round(float(rho), 3), best=best)
        full |= set(top.index) | set(rep.index) | set(opp.index) | {b["pid"] for b in best}
    for c in chosen:
        mine = [c, *[r for r in readers if reads[r][0] == c]]
        out["scrolls"][c] = {}
        for pole, sign in (("pos", 1), ("neg", -1)):
            along = sign * t[c]
            threshold = along.nlargest(STRONGEST).iloc[-1]
            k = t.assign(fired=along >= threshold, along=along).groupby("uid").agg(fired=("fired", "sum"), total=("along", "sum"))
            uid = k.sort_values(["fired", "total"]).index[-1]
            h = t[t.uid == uid].sort_values("position")
            spikes = h.assign(along=sign * h[c]).sort_values("along", ascending=False).drop_duplicates("pid").head(SPIKES)
            out["scrolls"][c][pole] = dict(held_out=bool(h.held_out.iloc[0]), threshold=round(float(sign * threshold), 4), fired=int(k.loc[uid, "fired"]),
                                           pids=[int(p) for p in h.pid], spikes=[int(p) for p in spikes.position],
                                           acts={x: r4(h[x]) for x in mine}, end={x: round(float(end.loc[uid, x]), 4) for x in mine})
            full |= set(spikes.pid)
            short |= set(h.pid)
    caps = items.captions(full | short)
    out["captions"] = {str(p): caps.get(p, "")[: CHARS if p in full else SHORT] for p in full | short}
    json.dump(out, open(f"{data.out()}/reel.json", "w"), ensure_ascii=False)
    for name, u in out["units"].items():
        r = u["reels"][0]
        print(f"{name} own {u['own']} near_rho {u['near_rho']} | top {r['mean']:.3g} n={r['n']} {out['captions'][str(r['pid'])][:60]}", flush=True)
    for c, both in out["scrolls"].items():
        for pole, s in both.items():
            print(f"{c} {pole} scroll: {len(s['pids'])} videos, {s['fired']} at {s['threshold']:.3g} or beyond, held_out {s['held_out']}, end {s['end']}", flush=True)
    for name, u in out["units"].items():
        print(name, "seen in 3+:", " | ".join(f"{r['mean']:.3g} n={r['n']} sd={np.std(r['acts']):.2g} {out['captions'][str(r['pid'])][:24]}" for r in u["repeated"][:3]), flush=True)
    missing = sum(1 for v in out["captions"].values() if not v)
    print(f"{len(out['captions'])} captions, {missing} missing", flush=True)


if __name__ == "__main__":
    main()
