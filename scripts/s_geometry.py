"""Are OneRec-8B-Pro's own embeddings of first codes arranged as Explorer's videos are? Explorer's videos
that share a first code mostly share a top-level tag; if Explorer's codes were the model's, first codes
whose videos share a top-level tag would lie closer together in the model's embeddings, input and
output, than first codes whose videos do not. Asked of every first code with 10 or more tagged videos
and one top-level tag held by at least half of them, beside the same with the tags shuffled among codes.

python -m scripts.s_geometry
"""

import json

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from cassandra import data, items, model

MIN_ITEMS, MIN_PURITY, SEED = 10, 0.5, 0


def main():
    rng = np.random.default_rng(SEED)
    abc, tags = items.codes(), items.tags()
    top = tags.reindex(abc.index).str.split("-").str[0]
    by = top.dropna().groupby(abc["a"].reindex(top.dropna().index))
    counts = by.value_counts()
    n = by.size()
    major = counts.groupby(level=0).idxmax().map(lambda x: x[1])
    purity = counts.groupby(level=0).max() / n
    keep = n[(n >= MIN_ITEMS) & (purity >= MIN_PURITY)].index.to_numpy()
    label = major.loc[keep].to_numpy()
    shuffled_purity = (top.dropna().groupby(rng.permutation(abc["a"].reindex(top.dropna().index).to_numpy())).value_counts().groupby(level=0).max() / n).mean()
    summary = dict(codes=len(keep), tags=len(set(label)), purity_mean=float(purity.mean()), purity_mean_codes_shuffled=float(shuffled_purity))
    tok, m = model.load()
    ids = tok.convert_tokens_to_ids([f"<s_a_{a}>" for a in keep])
    same = label[:, None] == label[None, :]
    upper = np.triu_indices(len(keep), 1)
    for name, w in (("input", m.get_input_embeddings().weight), ("output", m.lm_head.weight)):
        e = torch.nn.functional.normalize(w[ids].detach().float(), dim=-1)
        cos = (e @ e.T).cpu().numpy()
        nn = np.argsort(-cos + np.eye(len(keep)) * 9, 1)[:, 0]
        for kind, lab in (("tags", label), ("tags shuffled", rng.permutation(label))):
            s = lab[:, None] == lab[None, :]
            summary[f"{name}, {kind}"] = dict(auc_same_tag=float(roc_auc_score(s[upper], cos[upper])), nearest_same_tag=float(np.mean(lab[nn] == lab)),
                                              nearest_chance=float(sum((np.mean(lab == t)) ** 2 for t in set(lab))))
            print(name, kind, json.dumps(summary[f"{name}, {kind}"]), flush=True)
    print(json.dumps({k: v for k, v in summary.items() if not isinstance(v, dict)}))
    json.dump(summary, open(f"{data.out()}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
