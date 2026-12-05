"""Where a run's results are kept: on the machine under ~/data/runs/<script>/<run>/, what of them is
published, in the HF dataset as <script>/<run>/ with a card that says what the project is and offers the
labels of the neurons in the dataset's viewer, and the pages view/ builds from them, in the HF Space.
"""

import os
import sys

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, hf_hub_download

DATASET = "hal2k/cassandra-data"
SPACE = "hal2k/cassandra"
# A static Space serves its files as they are, index.html first. It is public; the dataset it is built from is private.
CARD = "---\ntitle: cassandra\nsdk: static\napp_file: index.html\n---\n"
LABELS = ("neurons", "readers")  # the tables of s_labels, each a config of the dataset's viewer
VIEWER = f"https://huggingface.co/datasets/{DATASET}/viewer/{LABELS[0]}"
# What the project is, a paragraph to an item, a tuple of items a list. A slot in braces is where the page puts a
# sample (s_sample); the dataset's card leaves it empty.
INTRO = (
    "cassandra reads OneRec-8B-Pro, Kuaishou's open short-video recommender, one neuron at a time while it reads real "
    "users' viewing histories, and asks what the model represents about the people it serves.",
    "The model is Qwen3-8B, which has 36 layers with 12,288 MLP neurons each, further trained on about 130B tokens that "
    "include the behaviour of about 20M Kuaishou users.",
    "Each video is written as three tokens between two markers, each token one of 8,192 values.{example} Videos that "
    "share a first code tend to be alike.",
    "The model is given a user's history as RecIF's video task gives it: their last 512 or fewer videos, oldest first, "
    "each as its code. The codes sit after a fixed system line and before 推荐后续视频： (\"recommend the next videos\").{history}",
    "The model answers by writing the codes of the videos it would recommend next, one token at a time. We look at the "
    "probabilities it gives to each of the 8,192 possible first codes, at the point where it is about to write the first "
    "code of the next video.{predicted}",
    "We check what the model holds against two things it is never given. The first is the video each user was actually "
    "shown next. The second is the platform's own profile of each user, which records their gender and age bracket, the "
    "industries of the ads they clicked, whether they paid for games or dramas, whether they tipped live streams, and "
    "what they searched for.{profile}",
    "The data is OpenOneRec-RecIF (gated): anonymous Kuaishou users, 6,000 whose data trained the model and 1,310 "
    "held-out test users with profiles.",
    "We look in three places:",
    ("the MLP neurons of every layer (the input to down_proj), at the last token of every video in a history and at the "
     "end, where the next video is predicted;", "the attention heads' outputs and weights at the end;", "the prediction itself."),
    "Neurons are read blind, from plain data, and each reading is tested on videos the reader didn't see.",
)
SLOTS = ("example", "history", "predicted", "profile")


def run():
    """The run's name, written by cassandra/lam.py beside the code it shipped."""
    return open("COMMIT").read().strip()


def out():
    """The directory of this script's run, made if it is not there."""
    script = os.path.splitext(os.path.basename(sys.argv[0]))[0]
    d = os.path.expanduser(f"~/data/runs/{script}/{run()}")
    os.makedirs(d, exist_ok=True)
    return d


def of(script, name):
    """The directory of an earlier run of `script`, which must be there."""
    d = os.path.expanduser(f"~/data/runs/{script}/{name}")
    if not os.path.isdir(d):
        raise FileNotFoundError(f"no run {name} of {script} at {d}")
    return d


def fetch(script, name, file):
    """A file of a run of `script` as the HF dataset holds it, in the local hub cache."""
    return hf_hub_download(DATASET, f"{script}/{name}/{file}", repo_type="dataset", token="proxy-injected")


def upload(src, dst):
    """Sends directory `src` to <dataset>/<dst> in one commit. The token is put in by the network proxy."""
    api = HfApi(token="proxy-injected")
    api.create_repo(DATASET, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(folder_path=src, path_in_repo=dst, repo_type="dataset", repo_id=DATASET)


def publish(pages):
    """Makes the Space hold the files of directory `pages` and its card, in one commit, and makes it public: a page an
    earlier build wrote and this one does not is deleted. The token is put in by the network proxy."""
    api = HfApi(token="proxy-injected")
    api.create_repo(SPACE, repo_type="space", space_sdk="static", exist_ok=True)
    built = sorted(os.listdir(pages))
    gone = set(api.list_repo_files(SPACE, repo_type="space")) - set(built) - {"README.md", ".gitattributes"}
    files = ([CommitOperationAdd("README.md", CARD.encode())] + [CommitOperationAdd(f, f"{pages}/{f}") for f in built]
             + [CommitOperationDelete(f) for f in sorted(gone)])
    api.create_commit(SPACE, files, commit_message="the pages as view/build.py builds them", repo_type="space")
    api.update_repo_settings(SPACE, private=False, repo_type="space")


def describe(name):
    """Writes the dataset's card: INTRO, and the tables of the s_labels run `name` as the viewer's configs."""
    configs = "".join(f"- config_name: {t}\n  data_files: s_labels/{name}/{t}.csv\n" for t in LABELS)
    text = "\n\n".join("\n".join(f"- {i}" for i in p) if isinstance(p, tuple) else p.format(**dict.fromkeys(SLOTS, "")) for p in INTRO)
    card = f"---\nconfigs:\n{configs}---\n\n# cassandra-data\n\n{text}\n\nEach directory is a run of a script of cassandra, as <script>/<run>/.\n"
    HfApi(token="proxy-injected").upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=DATASET, repo_type="dataset")
