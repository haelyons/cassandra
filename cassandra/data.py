"""Where a run's results are kept: on the machine under ~/data/runs/<script>/<run>/, what of them is
published, in the HF dataset as <script>/<run>/ with a card that says what the project is and offers the
labels of the neurons in the dataset's viewer, and the page view/ builds from them, in the HF Space.
"""

import os
import sys

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

DATASET = "hal2k/cassandra-data"
SPACE = "hal2k/cassandra"
# A static Space serves index.html as it is; private, like the dataset it is built from.
CARD = "---\ntitle: cassandra\nsdk: static\napp_file: index.html\n---\n"
LABELS = ("neurons", "readers")  # the tables of s_labels, each a config of the dataset's viewer
VIEWER = f"https://huggingface.co/datasets/{DATASET}/viewer/{LABELS[0]}"
INTRO = (
    "OneRec-8B-Pro is Kuaishou's open generative recommender: Qwen3-8B (36 layers, 12,288 MLP neurons each) further "
    "trained on about 130B tokens that include the behaviour of about 20M Kuaishou users, with every video written as "
    "three codes of 8,192 values each that it reads and writes as tokens. In: a user's history as RecIF's video task "
    "gives it, the last 512 or fewer videos shown to them, oldest first, each as its three codes, after a fixed system "
    "line and before \"推荐后续视频：\" (recommend the next videos). Out: the next videos, code by code; we read its "
    "distribution over the 8,192 first codes where the first code of the next video is predicted. Ground truth: the "
    "videos each user was in fact shown next, and the platform's own profile of them (gender, age bracket, ads clicked "
    "by industry, payments for games and dramas, tips to live streams, searches), which the model is never given. Data: "
    "OpenOneRec-RecIF (gated), anonymous Kuaishou users, 6,000 whose data trained the model and 1,310 held-out test "
    "users with profiles. Where we look: the MLP neurons of every layer (the input to down_proj) at the last token of "
    "every video in a history and at the end, where the next video is predicted; the attention heads' outputs and "
    "weights there; and the prediction itself. Neurons are read blind, from plain data, and their readings tested on "
    "videos the reader did not see."
)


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


def publish(html):
    """Puts the page in the Space, in one commit. The token is put in by the network proxy."""
    api = HfApi(token="proxy-injected")
    api.create_repo(SPACE, repo_type="space", space_sdk="static", private=True, exist_ok=True)
    files = [CommitOperationAdd("README.md", CARD.encode()), CommitOperationAdd("index.html", html.encode())]
    api.create_commit(SPACE, files, commit_message="the page as view/build.py builds it", repo_type="space")


def describe(name):
    """Writes the dataset's card: INTRO, and the tables of the s_labels run `name` as the viewer's configs."""
    configs = "".join(f"- config_name: {t}\n  data_files: s_labels/{name}/{t}.csv\n" for t in LABELS)
    card = f"---\nconfigs:\n{configs}---\n\n# cassandra-data\n\n{INTRO}\n\nEach directory is a run of a script of cassandra, as <script>/<run>/.\n"
    HfApi(token="proxy-injected").upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=DATASET, repo_type="dataset")
