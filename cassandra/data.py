"""Where a run's results are kept: on the machine under ~/data/runs/<script>/<run>/, and what of them is
published, in the HF dataset as <script>/<run>/.
"""

import os
import sys

from huggingface_hub import HfApi, hf_hub_download

DATASET = "hal2k/cassandra-data"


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
