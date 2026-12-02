"""Explorer's videos: each one's three codes, level-3 tag and caption, by pid, read from the dataset's
copy in the machine's hub cache.
"""

import functools
import glob

import pandas as pd
import pyarrow.dataset as ds
from huggingface_hub import snapshot_download

HUB = "OpenOneRec/Explorer_LLM_Rec_Competition"
VIDEO = "video/video"


def parts(name):
    root = snapshot_download(HUB, repo_type="dataset", local_files_only=True)
    found = sorted(glob.glob(f"{root}/data/OneReason_{name}/*.parquet"))
    if not found:
        raise FileNotFoundError(f"no parquet of {name} under {root}/data")
    return found


def read(name, columns, where=None):
    """Rows of table `name` for videos, deduplicated by pid; `where` narrows them further."""
    f = ds.field("domain") == VIDEO
    t = ds.dataset(parts(name)).to_table(columns=["pid", *columns], filter=f if where is None else f & where)
    return t.to_pandas().drop_duplicates("pid").set_index("pid")


@functools.cache
def codes():
    """pid -> a, b, c."""
    s = read("Pid2Sid", ["sid_three"])
    abc = pd.DataFrame(s["sid_three"].tolist(), index=s.index, columns=list("abc")).astype("int32")
    return abc


@functools.cache
def tags():
    """pid -> 'level1-level2-level3'."""
    return read("Pid2Tag", ["tag_lv3"])["tag_lv3"]


def captions(pids):
    return read("Pid2Caption", ["caption"], ds.field("pid").isin(list(pids)))["caption"]


def token(a, b, c):
    return f"<|sid_begin|><s_a_{a}><s_b_{b}><s_c_{c}><|sid_end|>"
