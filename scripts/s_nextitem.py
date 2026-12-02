"""Does OneRec-8B-Pro, given a user who did not train it as RecIF's video task gives them, predict what
they were shown next? For 200 users of the video task, the first of their next videos is scored given
their own history and given each of nine other users' histories: is their own the history that makes
it most likely? And given their own history, is their own next video more likely than the nine other
users' next videos? Chance puts their own first one time in ten. Every user is asked in the same one of
the task's five phrasings (users.SYSTEM, users.ASK); the history built from a user's videos is first
checked against the task's own, character for character.

python -m scripts.s_nextitem
"""

import json

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import binomtest

from cassandra import data, model, users

N, GROUP, CHECK, SEED = 200, 10, 50, 0


def main():
    rng = np.random.default_rng(SEED)
    t = pq.read_table(f"{users.R}/benchmark_data/video/video_test.parquet").to_pandas()
    t = t.iloc[rng.permutation(len(t))[:N]].reset_index(drop=True)
    tok, m = model.load()
    for row in t.head(CHECK).itertuples():
        user = "".join(c["text"] for c in next(x for x in json.loads(row.messages) if x["role"] == "user")["content"])
        theirs = user[user.index("<|sid_begin|>") : user.rindex("<|sid_end|>") + len("<|sid_end|>")]  # some phrasings put words before it
        if len(row.hist_pid) <= users.MAX and f"<|im_start|>user\n{theirs}{users.ASK}<|im_end|>" not in users.prompt(tok, row.hist_pid):
            raise ValueError(f"the history users.prompt gives differs from the task's for uid {json.loads(row.metadata)['uid']}")
    print(f"users.prompt gives the task's history for the first {CHECK} users", flush=True)
    hist = [users.prompt(tok, p) for p in t["hist_pid"]]
    target = [json.loads(s)["answer"].split("<|sid_end|>")[0].removeprefix("<|sid_begin|>") + "<|sid_end|>" for s in t["metadata"]]
    prompts, conts, where = [], [], []
    for g in range(0, N, GROUP):
        for i in range(g, g + GROUP):
            for j in range(g, g + GROUP):
                prompts.append(hist[i])
                conts.append(target[j])
                where.append((i, j))
    s = np.full((N, GROUP), np.nan)  # s[i, j % GROUP]: log p(target j | history i)
    for (i, j), v in zip(where, model.logprob(tok, m, prompts, conts, batch=8)):
        s[i, j % GROUP] = v
    own = s[np.arange(N), np.arange(N) % GROUP]
    blocks = s.reshape(N // GROUP, GROUP, GROUP)
    by_history = np.concatenate([(b > np.diag(b)[None, :]).sum(0) + 1 for b in blocks])  # for target j, the rank of its own history
    by_target = (s > own[:, None]).sum(1) + 1  # for history i, the rank of its own next video
    summary = {}
    for name, rank in (("own history, target fixed", by_history), ("own next video, history fixed", by_target)):
        first = int((rank == 1).sum())
        summary[name] = dict(n=N, first=first, share_first=first / N, mean_rank=float(rank.mean()), p_vs_chance=binomtest(first, N, 1 / GROUP, alternative="greater").pvalue)
        print(name, json.dumps(summary[name]), flush=True)
    summary["own_lp_median"] = float(np.median(own))
    out = data.out()
    np.save(f"{out}/scores.npy", s)
    json.dump(summary, open(f"{out}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
