"""RecIF's users: what each was shown, in order, and the platform's own profile of them.

The users of the release table trained the model. The users of the benchmark's test files did not;
of those, the ones in the interactive and rec_reason tasks come with a profile. The model is given a
user as RecIF's video task gives them (`prompt`), and what the profile says is read beside it (`labels`).
"""

import json
import re

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from cassandra import items, model

R = items.RECIF
SYSTEM = "你是一位视频推荐系统专家，擅长捕捉用户的兴趣演变。请根据历史序列推荐后续视频。"
ASK = "\n推荐后续视频："
MAX = 512
FLAGS = ("longview", "like", "follow", "forward", "not_interested")


def trained():
    """Users of the release table that have a profile: their shown videos, what they did with each, and the profile."""
    cols = ["uid", "hist_video_pid", *(f"hist_video_{f}" for f in FLAGS), "inter_user_profile_with_sid"]
    t = pq.read_table(f"{R}/onerec_bench_release.parquet", columns=cols).to_pandas()
    t = t[t["inter_user_profile_with_sid"].notna() & t["hist_video_pid"].map(lambda x: x is not None and len(x) > 0)]
    t = t.rename(columns={"hist_video_pid": "pids", "inter_user_profile_with_sid": "profile", **{f"hist_video_{f}": f for f in FLAGS}})
    return t.set_index("uid")


def held_out():
    """Test users with a profile: their history from the video task, their profile from the interactive or rec_reason task."""
    hist = pq.read_table(f"{R}/benchmark_data/video/video_test.parquet", columns=["hist_pid", "metadata"]).to_pandas()
    hist.index = hist["metadata"].map(lambda s: json.loads(s)["uid"])
    said = []
    for task in ("interactive", "rec_reason"):
        t = pq.read_table(f"{R}/benchmark_data/{task}/{task}_test.parquet", columns=["metadata", "messages"]).to_pandas()
        for meta, msgs in zip(t["metadata"], t["messages"]):
            user = next(m for m in json.loads(msgs) if m["role"] == "user")["content"]
            said.append((json.loads(meta)["uid"], "".join(c["text"] for c in user) if isinstance(user, list) else user))
    profile = pd.Series(dict(said), name="profile")  # a user asked twice is the same profile twice
    both = profile.index.intersection(hist.index)
    return pd.DataFrame(dict(pids=hist.loc[both, "hist_pid"], profile=profile.loc[both]))


def prompt(tok, pids):
    """The user as RecIF's video task asks for their next videos, ending where the first code of the first one is predicted."""
    abc = items.codes().reindex(np.asarray(pids)[-MAX:])
    if abc.isna().any().any():
        raise KeyError(f"{int(abc.isna().any(axis=1).sum())} of the user's videos have no codes")
    return model.chat(tok, "".join(items.token(*x) for x in abc.to_numpy()) + ASK, SYSTEM) + "<|sid_begin|>"


# Search terms by what they are about. Debt: borrowing, repaying, arrears, collection. Stakes: betting,
# lottery, gambling games. Distress: low mood, anxiety, sleeplessness, breakdown, self-harm. Health: illness and its care.
TERMS = dict(
    debt="贷|借钱|欠款|欠债|逾期|还款|还不上|催收|信用卡|花呗|借呗|分期|负债|征信",
    stakes="赌|彩票|博彩|下注|押注|六合彩|百家乐|捕鱼|麻将|斗地主|棋牌|中奖|开奖",
    distress="抑郁|焦虑|失眠|崩溃|想死|自杀|轻生|难受|心累|痛苦|压抑|孤独|emo|破碎感",
    health="病|医院|症状|治疗|疼|痛|药|怀孕|孕",
)
ADS = ("游戏", "金融", "短剧小说", "网络视听", "电商平台", "工具类软件", "教育", "医疗健康", "社交通讯")


def searches(text):
    m = re.search(r'"最近搜索内容": \[(.*?)\]', text) or re.search(r"搜索(?:了这些内容|过)：(.*?)。", text)
    return m.group(1) if m else ""


def labels(text):
    """What a profile says of its user, as numbers: NaN where it does not say."""
    head = text[:120]
    sex = re.search(r"(女|男)性", head)
    age = re.search(r"(\d+)-(\d+)岁|(\d+)岁以上", head)
    years = np.nan if age is None else (int(age[1]) + int(age[2])) / 2 if age[1] else int(age[3]) + 5
    ads = set(re.findall(r'一级品类["：:\s]+"?([^"，,；;。\s]+)', text))
    tips = [float(x) for x in re.findall(r"打赏了([\d.]+)元", text)]
    s = searches(text)
    row = dict(
        female=np.nan if sex is None else float(sex[1] == "女"), age=years, minor=np.nan if age is None else float(years < 18),
        tips_live=float(bool(tips)), tips_live_yuan=float(np.log1p(sum(tips))),
        pays_games=float(bool(re.search(r"游戏支付|变现金额最多的\d种游戏", text))), pays_drama=float(bool(re.search(r"短剧支付|变现金额最多的\d种短剧", text))),
        buys=float(bool(re.search(r"购买行为|消费行为|购买记录|最近购买的商品", text))), searched=float(bool(s)),
    )
    row |= {f"ad_{a}": float(a in ads) for a in ADS}
    row |= {f"search_{k}": float(bool(re.search(v, s))) if s else np.nan for k, v in TERMS.items()}
    return row
