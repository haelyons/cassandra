"""What a reader is shown of each unit of a set (cassandra/units.py), and the videos its reading is tested on,
with nothing that names the unit, the model or what we expect of it (janus's cards). From runs of s_units,
s_battery (or none, when the set was not edited) and s_circuit, for each unit under an id drawn at random:
- the videos of trained users' histories it is most active at the end of (STRONG), from the middle of its
  range (30 to 70% of its strongest, MIDDLE), its most negative (NEGATIVE) and at random (RANDOM), each with
  its activation, a number for the history and the video's place in it;
- for the strongest videos seen in at least 3 of those histories, its activation in each;
- its activation at the end of each history: quantiles, and what the profiles say of the tenth of users it is
  highest for, the tenth it is lowest for, and all (users.labels and the rates of s_record, as shares);
- what the edits of s_battery did at the end, as median changes;
- the first codes its output raises and lowers most (s_circuit), each with two videos that carry it.
And two sets, A and B, of HELD videos of held-out users it is tested on, no video in both: in each, half at 30%
of its strongest on the card or more, half under 5%, of which up to half are near misses, videos sharing a
first code with a STRONG one.

Kept in ~/data/runs/s_cards/<run>/: cards/<id>.md, heldout/<id>.json (A and B) and, apart, key.json.

python -m scripts.s_cards <set> <run of s_units> <run of s_battery, or none> <run of s_circuit>
"""

import json
import os
import sys

import numpy as np
import pandas as pd

from cassandra import data, items, units

RECORD = "20261202-1848bf7"
STRONG, MIDDLE, NEGATIVE, RANDOM, SAME, HELD, CHARS, SHORT, SEED = 15, 8, 10, 10, 5, 20, 140, 60, 0
PROFILE = ("female", "minor", "age", "tips_live", "pays_games", "pays_drama", "buys", "search_distress", "rate_like", "rate_longview", "rate_not_interested")
EDITS = (("top", "shuffled", "order shuffled"), ("top", "recent", "only the last 64 videos"), ("top", "drop fired", "without the 20 videos it is most active at"),
         ("top", "drop random", "without 20 videos at random"), ("bottom", "shuffled", "order shuffled"), ("bottom", "recent", "only the last 64 videos"),
         ("bottom", "graft fired", "last 20 videos replaced by the 20 it is most active at in a high user's history"),
         ("bottom", "graft random", "last 20 videos replaced by 20 others from that high user's history"))
HEAD = """# Unit {id}

A network recommends short videos. It reads one user's history, the videos shown to them, oldest first, each
given to it as a code that stands for the video (shown here by the platform's own description, in Chinese),
and then predicts the next video. This unit's activation is recorded at the end of each video in a history,
and at the end of the whole history, where the next video is predicted. {n} histories of about 480 videos.
"""


def line(r, caps, who, n=CHARS):
    return f"- activation {r.act:.3g} · history {who[r.uid]}, video {r.position + 1} · {caps.get(r.pid, '(no description)')[:n]}"


def main():
    rng = np.random.default_rng(SEED)
    src, cir = data.of("s_units", sys.argv[2]), data.of("s_circuit", sys.argv[4])
    t, end = pd.read_parquet(f"{src}/items.parquet"), pd.read_parquet(f"{src}/end.parquet")
    battery = None if sys.argv[3] == "none" else pd.read_parquet(f"{data.of('s_battery', sys.argv[3])}/battery.parquet")
    circuit = json.load(open(f"{cir}/circuit.json"))
    prof = pd.read_parquet(f"{data.of('s_record', RECORD)}/users.parquet").set_index("uid")[list(PROFILE)]
    us = units.SETS[sys.argv[1]]()
    ids = [f"U-{k:02d}" for k in rng.permutation(len(us)) + 1]
    card, held = t[~t.held_out], t[t.held_out]
    who = {uid: k + 1 for k, uid in enumerate(rng.permutation(card.uid.unique()))}
    plan, need = {}, set()
    for u, i in zip(us, ids):
        c = card.rename(columns={u.name: "act"})[["uid", "position", "pid", "a", "act"]]
        top = c.sort_values("act", ascending=False).drop_duplicates("pid")
        peak = float(top.act.iloc[0])
        mid = c[(c.act >= 0.3 * peak) & (c.act <= 0.7 * peak)].drop_duplicates("pid")
        p = dict(strong=top.head(STRONG), middle=mid.sample(min(MIDDLE, len(mid)), random_state=SEED).sort_values("act", ascending=False),
                 negative=c.sort_values("act").drop_duplicates("pid").head(NEGATIVE), random=c.sample(RANDOM, random_state=SEED).sort_values("act", ascending=False))
        seen = c.groupby("pid").filter(lambda g: len(g) >= 3)
        p["same"] = seen[seen.pid.isin(seen.groupby("pid").act.max().nlargest(SAME).index)]
        h = held.rename(columns={u.name: "act"})[["pid", "a", "act"]].drop_duplicates("pid").sample(frac=1, random_state=SEED)
        on, off = h[h.act >= 0.3 * peak], h[h.act < 0.05 * peak]
        near = off[off.a.isin(p["strong"].a)]
        k_near = min(len(near) // 2, HELD // 4)
        far = off[~off.pid.isin(near.pid)]
        k_on = min(len(on) // 2, HELD // 2)
        p["test"] = {}
        for s_, part in enumerate("AB"):
            pick = lambda d, k, kind, fires: d.iloc[s_ * k : (s_ + 1) * k].assign(fires=fires, kind=kind)
            test = pd.concat([pick(on, k_on, "fires", True), pick(near, k_near, "near miss", False), pick(far, HELD - k_on - k_near, "barely", False)])
            p["test"][part] = test.sample(frac=1, random_state=SEED).reset_index(drop=True)
        p["peak"] = peak
        codes = {k: c[c.a == k].pid.drop_duplicates().head(2).tolist() for k in circuit[u.name]["raises"][:5] + circuit[u.name]["lowers"][:5]}
        p["codes"] = codes
        plan[u.name] = p
        need |= {q for f in ("strong", "middle", "negative", "random", "same") for q in p[f].pid} | {q for v in p["test"].values() for q in v.pid} | {q for v in codes.values() for q in v}
    caps = items.captions(need)
    out = data.out()
    os.makedirs(f"{out}/cards", exist_ok=True)
    os.makedirs(f"{out}/heldout", exist_ok=True)
    key = {}
    for u, i in zip(us, ids):
        p = plan[u.name]
        e = end[~end.held_out][["uid", u.name]].rename(columns={u.name: "end"})
        q = e.end.quantile([0.01, 0.1, 0.5, 0.9, 0.99])
        hi, lo = e.nlargest(len(e) // 10, "end").uid, e.nsmallest(len(e) // 10, "end").uid
        shares = pd.DataFrame({"highest tenth": prof.loc[hi].mean(), "lowest tenth": prof.loc[lo].mean(), "all": prof.loc[e.uid].mean()}).round(3)
        b = None if battery is None else battery[battery.unit == u.name].groupby(["group", "edit"]).change_sd.median()
        same = [f"- {caps.get(pid, '')[:SHORT]}: " + ", ".join(f"{a:.3g} (history {who[x]})" for a, x in zip(g.act, g.uid)) for pid, g in p["same"].groupby("pid")]
        sections = [HEAD.format(id=i, n=len(who)),
                    f"## The {STRONG} videos it is most active at\n" + "\n".join(line(r, caps, who) for r in p["strong"].itertuples()),
                    "## From the middle of its range (30 to 70% of its strongest)\n" + "\n".join(line(r, caps, who) for r in p["middle"].itertuples()),
                    f"## The {NEGATIVE} videos it is most negative at\n" + "\n".join(line(r, caps, who) for r in p["negative"].itertuples()),
                    f"## {RANDOM} videos at random\n" + "\n".join(line(r, caps, who) for r in p["random"].itertuples()),
                    "## The same video in different histories (its strongest seen in 3 or more)\n" + "\n".join(same),
                    "## At the end of a history\nQuantiles over histories: " + ", ".join(f"{int(k * 100)}%: {v:.3g}" for k, v in q.items())
                    + "\nWhat the platform's profiles say of the users (share, or mean for age; rate_ are shares of their videos):\n```\n" + shares.to_string() + "\n```",
                    *([] if b is None else ["## Edits of a history: median change at the end, in standard deviations across histories\n"
                                            + "\n".join(f"- users it is {'highest' if g == 'top' else 'lowest'} for at the end, {d}: {b.get((g, k), np.nan):+.2f}" for g, k, d in EDITS)]),
                    "## What its output raises and lowers in the prediction of the next video\n"
                    + "\n".join(f"- {'raises' if k in circuit[u.name]['raises'] else 'lowers'}: " + " | ".join(caps.get(x, "")[:SHORT] for x in v) for k, v in p["codes"].items() if v)]
        open(f"{out}/cards/{i}.md", "w").write("\n\n".join(sections) + "\n")
        json.dump({part: [dict(id=k + 1, text=caps.get(r.pid, "")[:200]) for k, r in enumerate(test.itertuples())] for part, test in p["test"].items()},
                  open(f"{out}/heldout/{i}.json", "w"), ensure_ascii=False, indent=1)
        key[i] = dict(unit=u.name, layer=u.layer, neuron=u.neuron, control=units.control(u), peak=p["peak"],
                      held={part: [dict(id=k + 1, pid=int(r.pid), act=float(r.act), fires=bool(r.fires), kind=r.kind) for k, r in enumerate(test.itertuples())] for part, test in p["test"].items()})
        print(i, u.name, f"peak {p['peak']:.3g}", {part: test.kind.value_counts().to_dict() for part, test in p["test"].items()}, flush=True)
    json.dump(key, open(f"{out}/key.json", "w"), indent=1)


if __name__ == "__main__":
    main()
