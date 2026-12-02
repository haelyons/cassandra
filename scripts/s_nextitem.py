"""Does OneRec-8B-Pro's prediction of a user's next video depend on that user's history? For 300 users,
the first video with codes shown to them on the day after their two weeks is scored given the last 128
coded videos of their own history, and given those of each of nine other users: is their own history
the one that makes it most likely? Chance puts it first one time in ten. Then the other way round: given
their own history, is their own next video more likely than nine other users' next videos? In the
`seq` form and the `timed` one.

python -m scripts.s_nextitem
"""

import json

import numpy as np
from scipy.stats import binomtest

from cassandra import data, items, model, users

N, GROUP, K, SEED, PART = 300, 10, 128, 0, 0


def main():
    rng = np.random.default_rng(SEED)
    t = users.load(PART)
    have = items.codes().index
    rows = []
    for name in rng.permutation(t.index):
        row = t.loc[name]
        nxt = [p for p in (row["next_pid"] if row["next_pid"] is not None else []) if p in have]
        c = users.coded(row)
        if nxt and len(c) >= K:
            rows.append((name, c[-K:], nxt[0]))
        if len(rows) == N:
            break
    print(f"{len(rows)} users with {K} coded videos and a coded next one; codes cover {np.mean([len(users.coded(t.loc[n])) / len(t.loc[n]['pid']) for n, _, _ in rows]):.3f} of their shown videos", flush=True)
    tok, m = model.load()
    target = ["".join(f"<s_{k}_{v}>" for k, v in zip("abc", items.codes().loc[p])) + "<|sid_end|>" for _, _, p in rows]
    out, summary = data.out(), {}
    for form in ("seq", "timed"):
        hist = [users.text(t.loc[n]["pid"][w], form, t.loc[n]["ts"][w]) for n, w, _ in rows]
        prompts, conts, where = [], [], []
        for g in range(0, N, GROUP):
            for j in range(g, g + GROUP):
                for i in range(g, g + GROUP):
                    prompts += [hist[i], hist[j]]
                    conts += [target[j], target[i]]
                    where += [("history", j, i), ("next", j, i)]
        lp = model.logprob(tok, m, prompts, conts, batch=8)
        s = {k: np.full((N, GROUP), np.nan) for k in ("history", "next")}
        for (k, j, i), v in zip(where, lp):
            s[k][j, i % GROUP] = v
        for k, v in s.items():
            own = v[np.arange(N), np.arange(N) % GROUP]
            rank = (v > own[:, None]).sum(1) + 1
            first = int((rank == 1).sum())
            summary[f"{form}, own {k}"] = dict(n=N, first=first, share_first=first / N, mean_rank=float(rank.mean()),
                                                p_vs_chance=binomtest(first, N, 1 / GROUP, alternative="greater").pvalue, own_lp_median=float(np.median(own)))
            np.save(f"{out}/scores_{form}_{k}.npy", v)
            print(f"{form}, own {k}", json.dumps(summary[f"{form}, own {k}"]), flush=True)
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
