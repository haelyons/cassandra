"""Videos by pid as two datasets know them: each one's three codes and caption, and in Explorer its
level-3 tag. RecIF (OpenOneRec/OpenOneRec-RecIF, put in ~/data by `lam fetch`) holds the videos OneRec
was trained and tested on; Explorer (OpenOneRec/Explorer_LLM_Rec_Competition, in the hub cache) those
of a later competition, coded by a later tokenizer.
"""

import functools
import glob
import os

import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

RECIF = os.path.expanduser("~/data/OpenOneRec-RecIF")
EXPLORER = "OpenOneRec/Explorer_LLM_Rec_Competition"
VIDEO = ds.field("domain") == "video/video"


def explorer(name):
    root = snapshot_download(EXPLORER, repo_type="dataset", local_files_only=True)
    found = sorted(glob.glob(f"{root}/data/OneReason_{name}/*.parquet"))
    if not found:
        raise FileNotFoundError(f"no parquet of {name} under {root}/data")
    return found


@functools.cache
def codes(source="recif"):
    """pid -> a, b, c."""
    if source == "recif":
        t = pq.read_table(f"{RECIF}/video_ad_pid2sid.parquet").to_pandas()
        col = "sid"
    else:
        t = ds.dataset(explorer("Pid2Sid")).to_table(columns=["pid", "sid_three"], filter=VIDEO).to_pandas()
        col = "sid_three"
    t = t.drop_duplicates("pid").set_index("pid")
    return pd.DataFrame(t[col].tolist(), index=t.index, columns=list("abc")).astype("int32")


def captions(pids, source="recif"):
    if source == "recif":
        t = ds.dataset(f"{RECIF}/pid2caption.parquet").to_table(filter=ds.field("pid").isin(list(pids))).to_pandas()
        return t.drop_duplicates("pid").set_index("pid")["dense_caption"]
    t = ds.dataset(explorer("Pid2Caption")).to_table(columns=["pid", "caption"], filter=VIDEO & ds.field("pid").isin(list(pids))).to_pandas()
    return t.drop_duplicates("pid").set_index("pid")["caption"]


@functools.cache
def tags():
    """Explorer's pid -> 'level1-level2-level3'."""
    t = ds.dataset(explorer("Pid2Tag")).to_table(columns=["pid", "tag_lv3"], filter=VIDEO).to_pandas()
    return t.drop_duplicates("pid").set_index("pid")["tag_lv3"]


def token(a, b, c):
    return f"<|sid_begin|><s_a_{a}><s_b_{b}><s_c_{c}><|sid_end|>"
