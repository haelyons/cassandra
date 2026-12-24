"""runs.html: every run the pages read, with the code that made it."""

import ast
import datetime

from view.labels import READ_DOWNSTREAM, RUNS
from view.page import PAGES, Page

REPO = "https://github.com/haelyons/cassandra"
# What each script measures, and the page that shows it.
WHAT = dict(s_codebook=("Captions after a video’s semantic ID", 2), s_nextitem=("Next videos after a user’s history", 2), s_sample=("One user’s history and prediction, and another’s profile", 2, 3),
            s_decode=("Read-outs of profile labels, by layer and by neuron", 3), s_axes=("Principal components of each layer across users", 3), s_steer=("Prediction after moving neurons toward a label’s users", 4),
            s_battery=("Neurons after edits to a history", 5), s_read=("Blind descriptions and their predictions", 5), s_reach=("Downstream neurons of each of the twelve", 5),
            s_labels=("Descriptions and scores of each neuron, put together", 5), s_reel=("Videos, histories and first codes of each neuron", 5), s_gloss=("English glosses of the captions", 5))


def runs_page(out):
    p = Page("A.0")
    p.nav()
    p.h1("Runs and scripts")
    p.say(f"Each run is named by its date and the commit of the [code]({REPO}) it ran.")
    p.contents()
    p.h2("Runs by script", "runs")
    day = lambda run: f"{datetime.datetime.strptime(run[:8], '%Y%m%d'):%d/%m/%y}"  # noqa: E731
    commit = lambda run: (run.split("-")[1], f"{REPO}/commit/{run.split('-')[1]}")  # noqa: E731
    p.table(["Script", "What it measures", "Date", "Commit", "Pages"],
            [[(f"{s}.py", f"#{s}"), WHAT[s][0], day(run), [commit(run)] if s != "s_read" else [commit(run), ", ", commit(READ_DOWNSTREAM)], [x for i, n in enumerate(WHAT[s][1:]) for x in ([", "] if i else []) + [(str(n), PAGES[n])]]] for s, run in RUNS.items()])
    p.note("The second commit of s_read.py is that of the run on the downstream neurons.")
    p.h2("Questions and settings by script", "scripts")
    for s in RUNS:
        p.add(f'<h3 id="{s}">{s}.py</h3>')
        p.pre(ast.get_docstring(ast.parse(open(f"scripts/{s}.py").read())))
    p.write(out)
