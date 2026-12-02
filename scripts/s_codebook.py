"""Does OneRec-8B-Pro read a dataset's item codes as the videos they name? For each of 300 captioned
videos, is its caption made more likely by its own three codes than by those of each of nine other
videos? Chance puts its own first one time in ten. Asked of RecIF's codes, which OneRec was trained on,
and of Explorer's; in RecIF's item-understanding form, in the chat form of the model card, and in the
form of the paper's pre-training captions (its appendix B.3.1); and, in RecIF's form, with only the
first code its own and the other two another video's. Then the model describes four videos of each,
shown beside their captions.

python -m scripts.s_codebook
"""

import json

import numpy as np
from scipy.stats import binomtest

from cassandra import data, items, model

N, GROUP, CHARS, SEED = 300, 10, 120, 0
FORMS = {
    "recif": lambda tok, code: model.chat(tok, f"分析 {code} 并给出描述", "作为视频内容解析助手，你需要根据视频token提供精准的内容描述。"),
    "card": lambda tok, code: model.chat(tok, f"这是一个视频：{code}，帮我总结一下这个视频讲述了什么内容"),
    "caption": lambda tok, code: f"视频 {code} 展示了以下内容：",
}


def ranks(tok, m, form, code, text):
    """For each caption, the rank among its group's codes of its own code's log-likelihood of it."""
    prompts, conts, where = [], [], []
    for g in range(0, N, GROUP):
        for j in range(g, g + GROUP):
            for i in range(g, g + GROUP):
                prompts.append(form(tok, items.token(*code[i])))
                conts.append(text[j])
                where.append((j, i))
    s = np.full((N, GROUP), np.nan)
    for (j, i), v in zip(where, model.logprob(tok, m, prompts, conts)):
        s[j, i % GROUP] = v
    own = s[np.arange(N), np.arange(N) % GROUP]
    return s, (s > own[:, None]).sum(1) + 1


def main():
    rng = np.random.default_rng(SEED)
    tok, m = model.load()
    out, summary, said = data.out(), {}, []
    for source in ("recif", "explorer"):
        codes = items.codes(source)
        pool = rng.choice(codes.index.to_numpy(), 4 * N, replace=False)
        caps = items.captions(pool, source)
        caps = caps[caps.str.len() > 60]
        pids = caps.index.to_numpy()[:N]
        other = rng.choice(np.setdiff1d(pool, pids), N, replace=False)  # whose b and c go with an own a
        abc, rest = codes.loc[pids].to_numpy(), codes.loc[other].to_numpy()
        text = caps.loc[pids].str[:CHARS].tolist()
        conditions = {f: (FORMS[f], abc) for f in FORMS} | {"recif, own a only": (FORMS["recif"], np.c_[abc[:, :1], rest[:, 1:]])}
        for name, (form, code) in conditions.items():
            s, rank = ranks(tok, m, form, code, text)
            first = int((rank == 1).sum())
            key = f"{source} codes, {name} form"
            summary[key] = dict(n=N, first=first, share_first=first / N, mean_rank=float(rank.mean()), p_vs_chance=binomtest(first, N, 1 / GROUP, alternative="greater").pvalue)
            np.save(f"{out}/scores_{source}_{name.replace(', ', '_').replace(' ', '_')}.npy", s)
            print(key, json.dumps(summary[key]), flush=True)
        for k in range(4):
            x, mask = model.padded([model.ids(tok, FORMS["recif"](tok, items.token(*abc[k])))], tok.pad_token_id)
            y = m.generate(input_ids=x, attention_mask=mask, max_new_tokens=120, do_sample=False)
            said.append(dict(source=source, pid=int(pids[k]), caption=caps.loc[pids[k]][:300], model=tok.decode(y[0, x.shape[1] :], skip_special_tokens=True)[:300]))
            print(json.dumps(said[-1], ensure_ascii=False), flush=True)
    json.dump(dict(summary=summary, described=said), open(f"{out}/summary.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
