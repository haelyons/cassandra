"""How the pages name what a profile says of a user and what a run is, and the runs they read from the HF dataset."""

import json

import altair as alt
import pandas as pd

from cassandra import data

RUNS = dict(s_codebook="20261202-43460ab", s_nextitem="20261202-9361bda", s_sample="20261202-9b735f6", s_decode="20261202-3348aca", s_axes="20261202-93509ee", s_steer="20261202-875c530",
            s_battery="20261202-f07d219", s_read="20261202-f3b21d1", s_reach="20261202-7f4bc7b", s_labels="20261202-bc868a9", s_reel="20261202-edcc60d", s_gloss="20261202-edcc60d")
READ_DOWNSTREAM = "20261202-f855dce"  # the run of s_read on the downstream neurons
# What users.ADS's categories, the ads' first-level industries as the profiles name them, are in English.
ADS = {"游戏": "games", "金融": "finance", "短剧小说": "short dramas and fiction", "网络视听": "online video and audio", "电商平台": "e-commerce",
       "工具类软件": "tool apps", "教育": "education", "医疗健康": "health", "社交通讯": "social and messaging apps"}
NAMES = {"female": "female", "age": "age", "minor": "under 18", "tips_live": "tipped live streams", "tips_live_yuan": "amount tipped", "pays_games": "paid for games", "pays_drama": "paid for dramas",
         "buys": "bought something", "searched": "searched for something", "search_distress": "searched distress terms", "search_health": "searched health terms",
         "search_debt": "searched debt terms", "search_stakes": "searched gambling terms",
         "rate_longview": "share watched for long", "rate_like": "share liked", "rate_follow": "share followed from", "rate_forward": "share forwarded", "rate_not_interested": "share marked not interesting"}
KINDS = {"gender and age": ("female", "age", "minor"), "payments and tips": ("tips_live", "tips_live_yuan", "pays_games", "pays_drama", "buys"),
         "ads clicked": None, "searches": ("searched",), "actions on videos": None}
KIND = alt.Scale(domain=list(KINDS), range=["#4c78a8", "#f58518", "#54a24b", "#e45756", "#b279a2"])


def table(script, file, run=None):
    """A run's table as the HF dataset holds it."""
    path = data.fetch(script, run or RUNS[script], file)
    return pd.read_csv(path) if file.endswith(".csv") else pd.read_parquet(path) if file.endswith(".parquet") else pd.read_json(path)


def record(script, file):
    return json.load(open(data.fetch(script, RUNS[script], file)))


def kind(label):
    if label.startswith("ad_"):
        return "ads clicked"
    if label.startswith("rate_"):
        return "actions on videos"
    if label.startswith("search_"):
        return "searches"
    return next(k for k, v in KINDS.items() if v and label in v)


def named(label):
    return f"clicked ads for {ADS[label[3:]]}" if label.startswith("ad_") else NAMES[label]


def number(label):
    """Whether a label is a number, scored by Spearman's rho, and not a yes or no, scored by AUC."""
    return label in ("age", "tips_live_yuan") or label.startswith("rate_")
