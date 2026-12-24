# cassandra

What does a short-video recommender represent about the people it serves? OneRec-8B-Pro, Kuaishou's
open generative recommender (Qwen3-8B, further trained on about 130B tokens that include the behaviour
of about 20M Kuaishou users), is read one MLP neuron at a time while it reads real users' histories:
OpenOneRec/OpenOneRec-RecIF (gated), anonymous Kuaishou users, the videos shown to each in order and the
platform's own profile of them. Its users who trained the model are set against its held-out test users.
OpenOneRec/Explorer_LLM_Rec_Competition has timestamps but codes from a later tokenizer, which this model
does not read (s_codebook).

## Output
- Code and data only. No specs, plans, reports, figures or tables in the repo.
- The repo describes only what exists. No TODOs or planned work.
- No smoke tests or test suites. Run the real thing and fix what breaks.
- `AI-DECLARATION.md` declares how AI was used, in the format of AI-DECLARATION.md 0.1.2; keep it true.

## Code
- `cassandra/` is the core. `scripts/` holds what we run, each named `s_<what>.py`.
- A script's docstring is its question, then how to run it. Its constants stay in it.
- `view/` builds pages from the HF dataset as Styx's are (haelyons/styx, `view/`), from `view/page.py`: Altair's charts
  drawn by vega-embed, tables, and the system's light or dark theme until a reader picks one. `view/labels.py` holds the
  runs the pages read and how a profile label is named; `view/charts.py` the charts; `view/sources.py` every work the
  pages show or cite; and a file each the pages. `index.html` is an opening, a site map and a few figures lifted from the
  other pages (`Page.lift`), which hold every figure once: how recommenders and OneRec-8B-Pro are built (`model.html`),
  semantic IDs and next video prediction (`codes.html`), profile labels read from neurons (`profiles.html`), steering
  (`steering.html`), and the twelve neurons (`neurons.html`), with the runs (`runs.html`) and a page for each of the twelve
  (`reels-*.html`, `view/neuron.py`) as appendices.
- Words on a page are written by Styx's `styx-prose` skill (haelyons/styx, `.claude/skills/styx-prose`), whose `prose.py
  check` lists what an edit moved in a claim. The number, the extreme or the "all" of a result is computed from the data;
  where a sentence names which one, an `assert` beside it stops the build if the data changes that. The words used are:
  semantic ID (a video's three codes), first code, history, training and held-out users, profile label, the end of the prompt
  (the last token, where the next video's first code is predicted), downstream neuron (one of a later layer that a chosen
  neuron moves), and blind reader (a Claude session given one neuron's data).
- A diagram by others is shown only where its licence allows it, whole or with the change named, with its authors, figure,
  licence and link beneath it. It is downloaded at build from where it was published and checked against a hash, never
  committed.
- `python -m view.build`, then serve `view/dist/`; `python -m view.build space` puts the pages in the public HF Space
  `hal2k/cassandra`. That output is never committed. On a machine without the network proxy, `HF_TOKEN` holds a token that
  reads the private dataset, and writes the Space.
- `README.md` holds the AI-DECLARATION badge, the links to the Space and the dataset, and where the
  question came from; nothing else.
  The code is under the MIT license (`LICENSE`).
- Used twice, it moves to the core. Anything two scripts compare on has one implementation, in the core.
- Errors raise, saying what failed. Nothing is caught to carry on, and nothing falls back to a default.
- Structured data are dataclasses, not dicts handed between functions.
- Comments say why, not what.

## Runs
- Machines are Lambda Cloud's, driven by `cassandra/lam.py`. From here only HTTPS to host names gets
  out, so there is no SSH: a machine boots `cassandra/boot.sh`, which runs what is put in its spool,
  and files move through the machine's Jupyter server.
- One machine at a time, named `cassandra`. `python -m cassandra.lam down` when it is idle.
- `lam run` ships only a clean committed tree, and names the run `<date>-<commit>`.
- The filesystem `cassandra-<region>` is mounted at `~/data` and outlives the machine: the model, the
  dataset and every run's activations stay there.
- The next commit message carries the run's evidence and names the commit that ran.

## Data
- A run writes to `~/data/runs/<script>/<run>/`. What it prints and its tables (not activations) go to
  the private HF dataset `hal2k/cassandra-data` as `<script>/<run>/`, through `cassandra/data.py` only.
- `s_labels` puts each chosen neuron's labels together from the runs; the dataset's card (`data.describe`)
  opens with `data.INTRO` and offers those tables in its viewer.
- A table with a row per user (users.parquet) stays on the filesystem: it joins a person's history to
  what their profile says.
- A gated dataset reaches the machine through `lam fetch`, which resolves the hub's expiring links here.

## Limits
- Never print credentials. The Lambda and Hugging Face keys are put into requests by this
  container's network proxy; no file or variable here holds them.
- Spend limit: $500 without asking.
- Users are anonymous rows. A behaviour variable is named by what it measures, never by a diagnosis.
