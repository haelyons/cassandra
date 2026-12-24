"""The results the HF dataset holds as pages: index.html, what Cassandra found with a few figures from the other pages; how
recommenders and OneRec-8B-Pro are built (view/model.py); a page for each kind of result (view/codes.py, view/profiles.py,
view/steering.py, view/neurons.py); and as appendices the runs (view/runs.py) and a page for each of the twelve neurons.

python -m view.build [dir]            writes the pages to dir, view/dist by default, from the runs of view/labels.py in the HF dataset
python -m http.server -d view/dist    serves them on http://localhost:8000
python -m view.build space            puts them in the HF Space instead (cassandra/data.py)

The pages are made as Styx's are (view/page.py): their data is inline and their scripts come from cdn.jsdelivr.net. The diagrams by
others are downloaded from where they were published (view/sources.py). The dataset is private: where no proxy puts the token into
requests, HF_TOKEN holds it (cassandra/data.py).
"""

import glob
import os
import sys
import tempfile

from cassandra import data
from view import sources
from view.codes import codes_page
from view.index import index
from view.model import model_page
from view.neuron import Recorded, file_of
from view.neurons import neuron_pages, neurons_page
from view.page import PAGES
from view.profiles import profiles_page
from view.runs import runs_page
from view.steering import steering_page

OUT = "view/dist"
# The table of neurons was a page of its own once.
REELS = '<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0; url=neurons.html"><title>Cassandra</title><a href="neurons.html">Twelve neurons</a>'


def write(out):
    """Writes the pages and their diagrams to `out`."""
    os.makedirs(out, exist_ok=True)
    r = Recorded()
    PAGES.update(enumerate(["index.html", "model.html", "codes.html", "profiles.html", "steering.html", "neurons.html"]))
    PAGES["A.0"] = "runs.html"
    PAGES.update({f"A.{n}": file_of(x) for n, x in enumerate(r.chosen, 1)})
    sources.fetch(out)
    for page in (model_page, codes_page, profiles_page, steering_page, runs_page):
        page(out)
    neurons_page(r, out)
    neuron_pages(r, out)
    index(out)  # last, so that it can lift and cite any page's figures
    with open(f"{out}/reels.html", "w") as f:
        f.write(REELS)


if __name__ == "__main__":
    if sys.argv[1:] == ["space"]:
        with tempfile.TemporaryDirectory() as out:
            write(out)
            data.publish(out)
        sys.exit(print(f"https://huggingface.co/spaces/{data.SPACE}"))
    out = sys.argv[1] if len(sys.argv) > 1 else OUT
    for f in glob.glob(f"{out}/*.html") + glob.glob(f"{out}/diagram-*"):
        os.remove(f)
    write(out)
    for f in sorted(os.listdir(out)):
        print(f"{out}/{f}", os.path.getsize(f"{out}/{f}"), "bytes")
