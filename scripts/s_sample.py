"""What does a user look like to the model, and what does it say back? One held-out user with a profile
(users.held_out) drawn at random: the last SHOW videos of the history the model is given, each as its code and its description; the
first video they were in fact shown next; and the model's TOP likeliest first codes for it, each with its
probability and the description of a video that carries it. And, apart, what the platform's profile says of
another held-out user drawn at random (users.labels); a history and a profile are never shown together.

Kept in ~/data/runs/s_sample/<run>/sample.json.

python -m scripts.s_sample
"""

import json

import numpy as np
import pyarrow.parquet as pq
import torch

from cassandra import data, items, model, users

SHOW, TOP, CANDIDATES, SEED = 6, 5, 50, 0


def main():
    rng = np.random.default_rng(SEED)
    held = users.held_out()
    one, other = held.iloc[rng.choice(len(held), 2, replace=False)].reset_index(names="uid").itertuples()
    test = pq.read_table(f"{users.R}/benchmark_data/video/video_test.parquet", columns=["metadata"]).to_pandas()
    meta = {m["uid"]: m for m in map(json.loads, test["metadata"])}
    nxt = meta[one.uid]["answer_pid"][0]
    tok, m = model.load()
    first = torch.tensor(tok.convert_tokens_to_ids([f"<s_a_{i}>" for i in range(8192)])).cuda()
    x = torch.tensor([model.ids(tok, users.prompt(tok, one.pids))]).cuda()
    with torch.no_grad():
        p = torch.softmax(m(input_ids=x, logits_to_keep=1).logits[0, -1, first].float(), -1).cpu().numpy()
    top = np.argsort(-p)[:TOP]
    codes = items.codes()
    shown = list(np.asarray(one.pids)[-SHOW:])
    carriers = {int(a): codes.index[codes["a"].to_numpy() == a][:CANDIDATES].tolist() for a in top}
    caps = items.captions(set(shown) | {nxt} | {q for v in carriers.values() for q in v})
    code = lambda pid: items.token(*codes.loc[pid])
    sample = dict(
        videos=len(one.pids[-users.MAX :]),
        history=[dict(code=code(q), description=caps.get(q, "")) for q in shown],
        next=dict(code=code(nxt), description=caps.get(nxt, "")),
        predicted=[dict(first_code=f"<s_a_{a}>", p=round(float(p[a]), 4), next_is_it=bool(codes.loc[nxt, "a"] == a),
                        description=next(caps[q] for q in carriers[int(a)] if q in caps)) for a in top],
        profile={k: v for k, v in users.labels(other.profile).items() if v == v},
    )
    json.dump(sample, open(f"{data.out()}/sample.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(sample, ensure_ascii=False, indent=1)[:6000], flush=True)


if __name__ == "__main__":
    main()
