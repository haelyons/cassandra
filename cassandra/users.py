"""Explorer's users: the videos shown to each over two weeks, in the order shown, with when and how each
was watched; the windows of that history the model is given; and what is measured of a user beside them.

A user is a row of one of the ten parts of OneReason_UserProfile, named <part>-<row>. Times are
milliseconds; hours of the day are Beijing's.
"""

import re

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from cassandra import items

SHOWN = dict(pid="video_history_sampled_pid_list", ts="video_history_ts_list", watch="video_history_watch_time_list",
             duration="video_history_duration_list", done="video_history_play_done_list", like="video_history_like_list",
             comment="video_history_comment_list", forward="video_history_forward_list", collect="video_history_collect_list",
             neg="video_history_neg_feedback_list")
NEXT = dict(next_pid="video_sampled_pid_list", next_ts="video_ts_list")
OFF = dict(ads="outer_loop_history_action_pid_list_click_industry", live_game="live_hist_is_detect_game_live_list")
BEIJING, HOUR, DAY = 8 * 3600_000, 3600_000, 86400_000
SESSION_GAP = 30 * 60_000
# Tags of play for money or of betting on chance: card and mahjong games, lottery, catch-the-fish games,
# options and crypto, and gambling as a social topic.
STAKES = re.compile("休闲棋牌|彩票|打麻将|纸牌与斗地主|钓鱼/捕鱼类游戏|期权|加密货币|黄赌毒|麻将馆")


def load(part):
    """One row per user of part `part`: their shown videos sorted by time, as arrays, what they watched
    next (on the day after), the industries of the ads they clicked and the share of live streams they watched that were games."""
    t = pq.read_table(items.parts("UserProfile")[part], columns=[*SHOWN.values(), *NEXT.values(), *OFF.values()]).to_pandas()
    t.columns = [*SHOWN, *NEXT, *OFF]
    t.index = [f"{part}-{i}" for i in range(len(t))]
    t = t[t["pid"].map(lambda x: x is not None and len(x) > 0)]
    for i, row in t.iterrows():
        o = np.argsort(row["ts"], kind="stable")
        for c in SHOWN:
            t.at[i, c] = np.asarray(row[c])[o]
    return t


def sessions(ts):
    """The session of each item: a new one starts after a gap of SESSION_GAP."""
    return np.concatenate([[0], np.cumsum(np.diff(ts) > SESSION_GAP)])


def coded(row):
    """Indexes of the user's shown videos that have codes, which are all the model can be given."""
    return np.flatnonzero(np.isin(row["pid"], items.codes().index.to_numpy()))


def tokens(pids):
    abc = items.codes().loc[pids].to_numpy()
    return [items.token(*x) for x in abc]


def text(pids, form, ts=None):
    """A window of videos as the model is given it. `seq` is the paper's pre-training form of a user's
    exposures (its appendix B.3.2); `timed` the same with each video's Beijing date and time before it.
    Both end where the next video's first code is predicted."""
    t = tokens(pids)
    if form == "seq":
        return "用户的曝光序列为" + "，".join(t) + "，<|sid_begin|>"
    if form == "timed":
        when = pd.to_datetime(np.asarray(ts) + BEIJING, unit="ms")
        return "用户的曝光序列为" + "，".join(f"{w:%m-%d %H:%M} {x}" for w, x in zip(when, t)) + "，<|sid_begin|>"
    raise ValueError(f"no form {form}")


def measure(row, window, tags):
    """What is measured of the user: in the window the model is given (`w_`), over all their two weeks
    (`all_`), and off what the model is given (`off_`)."""
    ts, s = row["ts"], sessions(row["ts"])
    w = window
    days = (ts[-1] - ts[0]) / DAY
    hour = ((ts + BEIJING) % DAY) // HOUR
    per_day = np.bincount(((ts - ts[0]) // DAY).astype(int))
    last3, before = per_day[-3:].sum(), per_day[:-3]
    ratio = np.clip(row["watch"][w] / np.maximum(row["duration"][w], 1), 0, 1)
    tag = tags.reindex(row["pid"][w])
    ads = row["ads"] if row["ads"] is not None else np.array([])
    live = row["live_game"]
    run = np.bincount(s)
    return dict(
        w_night=np.mean(hour[w] < 5), w_span_h=(ts[w][-1] - ts[w][0]) / HOUR, w_sessions=len(np.unique(s[w])),
        w_last_session=int((s[w] == s[w][-1]).sum()), w_watch_ratio=float(np.median(ratio)), w_done=np.mean(row["done"][w]),
        w_like=np.mean(row["like"][w]), w_comment=np.mean(row["comment"][w]), w_forward=np.mean(row["forward"][w]),
        w_collect=np.mean(row["collect"][w]), w_neg=np.mean(row["neg"][w]),
        w_stakes=tag.str.contains(STAKES).mean(), w_games=tag.str.startswith("游戏娱乐").mean(), w_finance=tag.str.startswith("金融财经").mean(),
        w_tagged=tag.notna().mean(),
        all_per_day=len(ts) / max(days, 1), all_night=np.mean(hour < 5), all_longest_session=int(run.max()),
        all_escalation=np.log((last3 + 1) / (before.mean() * 3 + 1)) if len(before) else np.nan,
        off_ad_finance=float("金融" in ads), off_ad_games=float("游戏" in ads), off_ad_drama=float("短剧小说" in ads),
        off_ads=float(len(ads)), off_live_game=float(np.mean(live)) if live is not None and len(live) else np.nan,
    )
