"""Does OneRec-8B-Pro read the codes of Explorer's videos as the videos they name? For each of 500
captioned videos, is its caption made more likely by its own three codes than by those of each of nine
other videos? Chance puts its own first one time in ten. Asked in the chat form of the model card and
in the form of the paper's pre-training captions (its appendix B.3.1); and, in the chat form, with only
the first code its own and the other two another video's. Then the model describes eight videos, shown
beside their captions.

python -m scripts.s_codebook
"""

import json

import numpy as np
from scipy.stats import binomtest

from cassandra import data, items, model

N, GROUP, CHARS, SEED = 500, 10, 120, 0
FORMS = {
    "chat": lambda tok, code: model.chat(tok, f"这是一个视频：{code}，帮我总结一下这个视频讲述了什么内容"),
    "caption": lambda tok, code: f"视频 {code} 展示了以下内容：",
}


def main():
    rng = np.random.default_rng(SEED)
    codes = items.codes()
    pool = rng.choice(codes.index.to_numpy(), 4 * N, replace=False)
    caps = items.captions(pool)
    caps = caps[caps.str.len() > 60]
    pids = caps.index.to_numpy()[:N]
    other = rng.choice(np.setdiff1d(codes.index.to_numpy(), pids), N, replace=False)  # whose b and c go with an own a
    abc, rest = codes.loc[pids].to_numpy(), codes.loc[other].to_numpy()
    text = caps.loc[pids].str[:CHARS].tolist()
    tok, m = model.load()
    conditions = {f: (FORMS[f], abc) for f in FORMS} | {"chat, own a only": (FORMS["chat"], np.c_[abc[:, :1], rest[:, 1:]])}
    out, summary = data.out(), {}
    for name, (form, code) in conditions.items():
        prompts, conts, where = [], [], []
        for g in range(0, N, GROUP):
            for j in range(g, g + GROUP):
                for i in range(g, g + GROUP):
                    prompts.append(form(tok, items.token(*code[i])))
                    conts.append(text[j])
                    where.append((j, i))
        lp = model.logprob(tok, m, prompts, conts)
        s = np.full((N, GROUP), np.nan)
        for (j, i), v in zip(where, lp):
            s[j, i % GROUP] = v
        own = s[np.arange(N), np.arange(N) % GROUP]
        rank = (s > own[:, None]).sum(1) + 1
        first = int((rank == 1).sum())
        summary[name] = dict(n=N, first=first, share_first=first / N, mean_rank=float(rank.mean()), p_vs_chance=binomtest(first, N, 1 / GROUP, alternative="greater").pvalue)
        np.save(f"{out}/scores_{name.replace(', ', '_').replace(' ', '_')}.npy", s)
        print(name, json.dumps(summary[name]), flush=True)
    said = []
    for k in range(8):
        x, mask = model.padded([model.ids(tok, FORMS["chat"](tok, items.token(*abc[k])))], tok.pad_token_id)
        y = m.generate(input_ids=x, attention_mask=mask, max_new_tokens=160, do_sample=False)
        said.append(dict(pid=int(pids[k]), tag=items.tags().get(pids[k]), caption=caps.loc[pids[k]], model=tok.decode(y[0, x.shape[1] :], skip_special_tokens=True)))
        print(json.dumps(said[-1], ensure_ascii=False), flush=True)
    json.dump(dict(summary=summary, described=said), open(f"{out}/summary.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
