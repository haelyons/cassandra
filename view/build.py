"""One plot to a result of ours: does the model read a dataset's codes as their videos (s_codebook), does it
read the person (s_nextitem), what of a profile do its neurons hold, layer by layer, beside the videos
alone (s_decode), do single neurons hold up on users who did not train it (s_decode), and does moving the
neurons move the recommendation (s_steer)? Along how many directions do users differ (s_axes), does a unit at
the end follow the videos it fires for or what was watched lately (s_battery), and does a blind reader's label
of a unit predict it on videos it has not seen (s_read), and which later neurons does a chosen neuron move
(s_reach)? Under each plot stands its script's docstring.

python -m view.build [dir]            writes index.html, and the reels page (view/reels.py), to dir, view/dist by default,
                                      from the runs of RUNS in the HF dataset
python -m http.server -d view/dist    serves them on http://localhost:8000
python -m view.build space            puts them in the HF Space instead (cassandra/data.py)

index.html is one Inspect Viz HtmlPage; its data is inline and its scripts come from cdn.jsdelivr.net. Both pages
follow the system's light or dark theme until a reader picks one, which they keep.
"""

import ast
import html
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd
from inspect_viz import Data
from inspect_viz.mark import bar_y, dot, line, rule_x, rule_y
from inspect_viz.plot import HtmlPage, legend, plot

from cassandra import data, rank
from view import reels

OUT = "view/dist"
RUNS = dict(s_codebook="20261202-43460ab", s_nextitem="20261202-9361bda", s_decode="20261202-3348aca", s_steer="20261202-875c530", s_axes="20261202-93509ee",
            s_battery="20261202-f07d219", s_read="20261202-f3b21d1", s_reach="20261202-7f4bc7b", s_sample="20261202-9b735f6",
            s_reel="20261202-edcc60d", s_gloss="20261202-edcc60d", s_labels="20261202-bc868a9")
GUIDE = "var(--guide)"  # reference lines take the page's theme
GROUP = 10  # the size of a group in s_codebook and s_nextitem: chance puts its own first one time in GROUP
KINDS = {"who": ("female", "age", "minor"), "money": ("tips_live", "tips_live_yuan", "pays_games", "pays_drama", "buys"),
         "ad clicked": None, "searched": ("searched",), "did with videos": None}
KIND = dict(color_domain=list(KINDS), color_range=["#2a78d6", "#eb6834", "#1baf7a", "#e34948", "#6250d6"])
SET = dict(color_domain=["held out", "trained, not fitted"], color_range=["#eb6834", "#2a78d6"])
# What users.ADS's categories, the ads' first-level industries as the profiles name them, are in English.
GLOSS = {"游戏": "games", "金融": "finance", "短剧小说": "short drama/fiction", "网络视听": "online video/audio", "电商平台": "e-commerce",
         "工具类软件": "tool apps", "教育": "education", "医疗健康": "health", "社交通讯": "social/messaging"}


def kind(label):
    if label.startswith("ad_"):
        return "ad clicked"
    if label.startswith("rate_"):
        return "did with videos"
    if label.startswith("search_"):
        return "searched"
    return next(k for k, v in KINDS.items() if v and label in v)


def named(label):
    return f"ad: {GLOSS[label[3:]]}" if label.startswith("ad_") else label


def kinds(labels):
    """KIND's colours for the kinds of `labels` alone, so that a legend names only what its plot draws."""
    present = [k for k in KIND["color_domain"] if k in {kind(l) for l in labels}]
    return dict(color_domain=present, color_range=[KIND["color_range"][KIND["color_domain"].index(k)] for k in present])


def doc(script):
    return ast.get_docstring(ast.parse(open(f"scripts/{script}.py").read()))


def frame(df):
    return Data.from_dataframe(df.reset_index(drop=True))


def codebook():
    s = json.load(open(data.fetch("s_codebook", RUNS["s_codebook"], "summary.json")))["summary"]
    d = pd.DataFrame([dict(codes=k.split(" codes, ")[0], form=k.split(" codes, ")[1].removesuffix(" form"), **v) for k, v in s.items()])
    d = d.rename(columns=dict(first="own_first", n="captions"))  # "first" names a SQL aggregate to the page's DuckDB
    return ("share_first = own_first / captions, by form · colour: whose codes · grey line: 1 / 10",
            [plot(rule_x(x=[1 / GROUP], stroke=GUIDE), dot(frame(d), x="share_first", y="form", fill="codes", r=7, channels=dict(own_first="own_first", captions="captions", p="p_vs_chance")),
                  x_domain=[0, 1], x_label="share_first", y_label=None, margin_left=150, width=620, height=230, grid=True,
                  legend=legend("color", frame_anchor="bottom"), color_domain=["recif", "explorer"], color_range=["#1baf7a", "#9a9a96"])],
            ["own_first: captions whose own code made them the likeliest of their group's", "captions: captions asked of"])


def nextitem():
    s = np.load(data.fetch("s_nextitem", RUNS["s_nextitem"], "scores.npy"))
    rows = [dict(asked=name, rank=str(k), share=float(np.mean(where == k))) for name, where in (("own history, next video fixed", rank.own_by_column(s)),
                                                                                                ("own next video, history fixed", rank.own(s))) for k in range(1, GROUP + 1)]
    return ("share = users whose own stands at rank / users, by rank · grey line: 1 / 10",
            [plot(rule_y(y=[1 / GROUP], stroke=GUIDE), bar_y(frame(pd.DataFrame(rows)), x="rank", y="share", fx="asked", fill="#2a78d6"),
                  x_domain=[str(k) for k in range(1, GROUP + 1)], x_label="rank", y_label="share", fx_label=None, width=760, height=260, grid=True)],
            [f"users: {len(s)}", "rank: where the user's own scores among the ten of its group, 1 the highest (cassandra/rank.py)"])


def readout():
    r = pd.read_csv(data.fetch("s_decode", RUNS["s_decode"], "readout.csv"))
    layers = r[r.representation.str.startswith("layer")].assign(layer=lambda d: d.representation.str.split().str[1].astype(int))
    long = pd.concat([layers.assign(set="held out", score=layers.held_out), layers.assign(set="trained, not fitted", score=layers.val)])
    plots = []
    for label in r.label.unique():
        d, base = long[(long.label == label) & long.score.notna()], r[r.label == label].set_index("representation")
        rules = [rule_y(y=[base.loc["first codes watched", c]], stroke=SET["color_range"][i], stroke_dasharray="4 3", stroke_opacity=0.8)
                 for i, c in enumerate(("held_out", "val")) if not np.isnan(base.loc["first codes watched", c])]
        metric = "rho" if label in ("age", "tips_live_yuan") or label.startswith("rate_") else "AUC"
        plots.append(plot(*rules, line(frame(d), x="layer", y="score", stroke="set"), title=f"{named(label)} · {metric}", x_domain=[0, 35], x_label="layer", y_label=None,
                          width=250, height=170, grid=True, margin_top=30, **SET))
    return ("score against layer, held_out (orange) and val (blue), per label · dashed: the same read-out of first codes watched",
            plots, ["held_out: score among the users held out from the model's training", "val: score among trained users the read-out was not fitted on",
                    "AUC for a label of 0 and 1; rho, Spearman's, for a number", "a rate_ label is known of trained users only"])


def neurons():
    n = pd.read_json(data.fetch("s_decode", RUNS["s_decode"], "neurons.json"))
    n = n[n.held_out.notna()].assign(kind=lambda d: d.label.map(kind), name=lambda d: d.label.map(named), unit=lambda d: "L" + d.layer.astype(str) + "." + d.neuron.astype(str))
    edge = float(n.null_max.max())
    return (f"held_out against trained, the ten strongest neurons of each label · dashed: held_out = trained · grey lines: ±{edge:.3f}, the largest shuffled_max of any label",
            [plot(*(rule_x(x=[v], stroke=GUIDE) for v in (-edge, edge)), *(rule_y(y=[v], stroke=GUIDE) for v in (-edge, edge)),
                  line(x=[-0.5, 0.5], y=[-0.5, 0.5], stroke=GUIDE, stroke_dasharray="4 4"),
                  dot(frame(n[["trained", "held_out", "kind", "name", "unit", "beyond_codes", "null_max"]]), x="trained", y="held_out", fill="kind", r=4, fill_opacity=0.75,
                      channels=dict(attribute="name", neuron="unit", beyond_codes="beyond_codes", shuffled_max="null_max")),
                  x_domain=[-0.5, 0.5], y_domain=[-0.5, 0.5], x_label="trained", y_label="held_out", width=520, height=520, grid=True,
                  legend=legend("color", frame_anchor="bottom"), **kinds(n.label))],
            ["trained, held_out: AUC - 0.5 for a label of 0 and 1, rho for a number, among trained users and among held-out users",
             "shuffled_max: the largest |trained| of any neuron of any layer with the label shuffled among users",
             f"neurons: {len(n)}, of {n.label.nunique()} labels"])


def steer():
    t = pd.read_csv(data.fetch("s_steer", RUNS["s_steer"], "steer.csv"))
    t = t[t.move != "floor"].assign(kind=lambda d: d.label.map(kind), name=lambda d: d.label.map(named), side=lambda d: d.label + np.where(d.k > 0, "+", "-"))
    d = frame(t[["k", "toward_label", "label", "name", "side", "kind", "move", "scope", "kl", "mass_on_label_codes"]])
    return ("toward_label against k, a line per label and sign of k (k = 0 is not run), per move and scope · grey line: 0",
            [plot(rule_y(y=[0], stroke=GUIDE), line(d, x="k", y="toward_label", z="side", stroke="kind", fx="move", fy="scope", stroke_opacity=0.7),
                  dot(d, x="k", y="toward_label", fill="kind", fx="move", fy="scope", r=3, channels=dict(attribute="name", kl="kl", mass_on_label_codes="mass_on_label_codes")),
                  x_domain=[-1.1, 1.1], x_ticks=[-1, -0.5, 0.5, 1], y_domain=[-0.7, 0.7], x_label="k", y_label="toward_label", fx_label=None, fy_label=None,
                  width=800, height=520, margin_right=90, grid=True, legend=legend("color", frame_anchor="bottom"), **kinds(t.label))],
            ["toward_label: Spearman's rho, over first codes the trained users watch, of the change in prediction with how much more the label's users watch each",
             "k: the move, in differences between the mean neurons of the label's users and of the others", "move: that difference, or a random direction of the same size at each layer",
             "scope: at the layer where the label's read-out does best, or at every layer"])


def axes():
    a = json.load(open(data.fetch("s_axes", RUNS["s_axes"], "axes.json")))
    share = pd.DataFrame([dict(layer=int(l), component=f"PC{k + 1}", share=v) for l, r in a.items() for k, v in enumerate(r["share"][:3])])
    track = ("female", "ad_游戏", "rate_longview")
    r = pd.DataFrame([dict(layer=int(l), component=f"PC{k + 1}", attribute=named(n), r=abs(r_["labels"][k].get(n, np.nan)))
                      for l, r_ in a.items() for k in range(2) for n in track if n in r_["labels"][k]])
    pcs = dict(color_domain=["PC1", "PC2", "PC3"], color_range=["#2a78d6", "#eb6834", "#9a9a96"])
    return ("share against layer, the first three components · |r| against layer, of PC1 and PC2 with female, ad clicked games and long-view rate",
            [plot(line(frame(share), x="layer", y="share", stroke="component"), x_label="layer", y_label="share", width=480, height=300, grid=True, legend=legend("color", frame_anchor="bottom"), **pcs),
             plot(dot(frame(r), x="layer", y="r", fill="component", symbol="attribute", r=4), x_label="layer", y_label="|r|", y_domain=[0, 0.7], width=480, height=300, grid=True,
                  legend=[legend("color", frame_anchor="bottom"), legend("symbol", frame_anchor="bottom")], **pcs)],
            ["share: of all variance across trained users at the end, each neuron standardised", "|r|: with a component, among trained users; an attribute is shown where it is among the six a component correlates with most",
             "a component's sign is arbitrary"])


def battery():
    b = pd.read_parquet(data.fetch("s_battery", RUNS["s_battery"], "battery.parquet"))
    b = b[b.edit.isin(["drop fired", "drop random", "graft fired", "graft random"])]
    m = b.groupby(["unit", "edit"]).change_sd.median().reset_index().assign(pair=lambda d: d.edit.str.split().str[0], which=lambda d: d.edit.str.split().str[1])
    order = m[m.edit == "graft fired"].sort_values("change_sd").unit.tolist()
    return ("median change_sd by unit, the videos the unit fires most for (fired) against as many at random, per edit · grey line: 0",
            [plot(rule_x(x=[0], stroke=GUIDE), dot(frame(m), x="change_sd", y="unit", fill="which", fx="pair", r=5, channels=dict(edit="edit")), y_domain=order, x_label="change_sd",
                  y_label=None, fx_label=None, margin_left=90, width=760, height=440, grid=True, legend=legend("color", frame_anchor="bottom"),
                  color_domain=["fired", "random"], color_range=["#eb6834", "#9a9a96"])],
            ["change_sd: the unit at the end after the edit less before, in standard deviations across users", "drop: 20 videos removed from the history of a user the unit is highest for at the end",
             "graft: the last 20 videos of a user it is lowest for replaced by 20 of a high user's"])


def read():
    t = pd.read_csv(data.fetch("s_read", RUNS["s_read"], "reads.csv"))
    m = t.groupby(["unit", "control"]).agg(a=("a_balanced", "mean"), b=("b_balanced", "mean"), reading=("label", "first")).reset_index()  # "label" breaks the page's tooltips
    m = m.assign(kind=np.where(m.control, "control", "chosen"))
    long = pd.concat([m.assign(set="A, before feedback", score=m.a), m.assign(set="B, after feedback", score=m.b)])
    order = m.sort_values("b").unit.tolist()
    return ("balanced accuracy by unit, the reader's predictions on held-out videos A, then B after seeing how A went · grey line: 1/2",
            [plot(rule_x(x=[0.5], stroke=GUIDE), dot(frame(long), x="score", y="unit", fill="set", symbol="kind", r=5, channels=dict(reading="reading")), y_domain=order, x_domain=[0, 1],
                  x_label="balanced accuracy", y_label=None, margin_left=90, width=620, height=460, grid=True,
                  legend=[legend("color", frame_anchor="bottom"), legend("symbol", frame_anchor="bottom")], color_domain=["A, before feedback", "B, after feedback"], color_range=["#9a9a96", "#2a78d6"])],
            ["balanced accuracy: the mean of the right share among videos that fire the unit and among those that barely do, over two readers", "reading: the first reader's revised label, after A"])


def reach():
    r = json.load(open(data.fetch("s_reach", RUNS["s_reach"], "reach.json")))
    rows = [dict(writer=u, scope=s, reader=f"L{x['layer']}.{x['neuron']}", layer=x["layer"], effect_sd=x["effect_sd"], t=x["t"], tracks=", ".join(f"{k} {v:+.2f}" for k, v in x["profile"].items()))
            for u, v in r.items() if u != "captions" for s in ("end", "history") for x in v[s]["readers"]]
    d = pd.DataFrame(rows)
    plots = [plot(rule_y(y=[0], stroke=GUIDE), dot(frame(d[d.writer == u]), x="layer", y="effect_sd", fill="scope", r=4, channels=dict(reader="reader", t="t", tracks="tracks")),
                  title=f"{u} → readers", x_domain=[r[u]["layer"], 36], x_label="layer", y_label=None, width=250, height=170, grid=True, margin_top=30,
                  color_domain=["end", "history"], color_range=["#2a78d6", "#eb6834"]) for u in d.writer.unique()]
    return ("effect_sd against the reader's layer, a dot per reader, per chosen neuron · blue: scaled at the end, orange: over the history",
            plots, ["effect_sd: a later neuron's change at the end when the chosen neuron goes from 0 to 3 times itself, over 3, in standard deviations of the later neuron across users",
                    "readers kept: |t| of 4 or more over 40 users, the 15 largest per scope", "tracks: the profile labels the reader's own activation at the end correlates with most"])


# Each section's question in the plainest words, then its script and the function that draws it.
SECTIONS = [("A", "Does the model know which video a code stands for?", "s_codebook", codebook),
            ("B", "Does your history predict your next video?", "s_nextitem", nextitem),
            ("C", "What do the neurons know about you that your videos don't already say?", "s_decode", readout),
            ("D", "Do single neurons that know about you hold up on new users?", "s_decode", neurons),
            ("E", "Push the neurons toward a group: do the recommendations follow?", "s_steer", steer),
            ("F", "How many ways do users differ inside the model?", "s_axes", axes),
            ("G", "Does a neuron follow its favourite videos, or your latest ones?", "s_battery", battery),
            ("H", "Can a reader who knows nothing say what a neuron does?", "s_read", read),
            ("I", "What reads each neuron?", "s_reach", reach)]
# English glosses, by hand, of the descriptions of the videos of s_sample's run: by code, and for a predicted first
# code, of the video shown for it. The platform's Chinese is on hover.
SAMPLE_GLOSS = {
    "<|sid_begin|><s_a_5135><s_b_3846><s_c_6239><|sid_end|>": 'a young man in black under dim light; text: "sunny days are for meeting, rainy days for missing you"',
    "<|sid_begin|><s_a_2180><s_b_3767><s_c_3204><|sid_end|>": "a woman showing her outfits in an office, a corridor and a stairwell",
    "<|sid_begin|><s_a_134><s_b_7082><s_c_5642><|sid_end|>": '"the streamer\'s trousers got wet": a close-up of ankles, as a joke',
    "<|sid_begin|><s_a_176><s_b_4717><s_c_3083><|sid_end|>": "a woman's selfie, her changing feelings, missing the past",
    "<|sid_begin|><s_a_1409><s_b_4173><s_c_1647><|sid_end|>": "a boy's feelings for his mother as he grows up",
    "<|sid_begin|><s_a_3607><s_b_2405><s_c_7452><|sid_end|>": "a young man alone on a snowy city street at night",
    "<|sid_begin|><s_a_5006><s_b_6846><s_c_2880><|sid_end|>": "a playful, cute selfie of a young woman",
    "<s_a_3607>": "a man in period costume, lost in thought on a quiet street at night",
    "<s_a_176>": "a young woman between dreams and reality, missing the past",
    "<s_a_1409>": "two friends growing up together",
    "<s_a_7084>": "a young woman showing her outfit in her bedroom",
    "<s_a_1901>": "a young woman sharing her longing for love, and her disappointment",
}
EXAMPLE = 3  # the video of the sample's history whose code the page gives as the example
# The age brackets the profiles give, by the midpoint users.labels makes of each.
BRACKETS = {6.0: "0 to 12", 14.5: "12 to 17", 20.5: "18 to 23", 27.0: "24 to 30", 35.5: "31 to 40"}
SPENT = (("pays_games", "game payments"), ("pays_drama", "drama payments"), ("tips_live", "live-stream tips"), ("buys", "purchases"), ("searched", "searches"))
WORDS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")


def listed(xs, last="and"):
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + f" {last} " + xs[-1]


def gloss(code, chinese):
    """The gloss of a video, with the platform's description on hover."""
    if code not in SAMPLE_GLOSS:
        raise KeyError(f"no gloss for {code}: write one for s_sample's run {RUNS['s_sample']}")
    return f'<span class="gloss" title="{html.escape(chinese)}">{html.escape(SAMPLE_GLOSS[code])}</span>'


def intro():
    """data.INTRO with s_sample's run in its slots, then the links to the labels."""
    s = json.load(open(data.fetch("s_sample", RUNS["s_sample"], "sample.json")))
    short = lambda code: html.escape(code.removeprefix("<|sid_begin|>").removesuffix("<|sid_end|>"))
    ex = s["history"][EXAMPLE]
    rows = lambda cells: "".join(f"<tr>{''.join(f'<td>{c}</td>' for c in r)}</tr>" for r in cells)
    history = (f'<table class="sample"><tr><th>code</th><th>description (English gloss; the platform\'s Chinese on hover)</th></tr>'
               + rows([(f"<code>{short(h['code'])}</code>", gloss(h["code"], h["description"])) for h in s["history"]]) + "</table>")
    predicted = ('<table class="sample"><tr><th>first code</th><th>probability</th><th>a video that carries it</th></tr>'
                 + rows([(f"<code>{html.escape(p['first_code'])}</code>", f"{p['p']:.3f}", gloss(p["first_code"], p["description"])) for p in s["predicted"]]) + "</table>")
    mine = {h["code"].split("><")[1] for h in s["history"]}
    hits = sum(p["first_code"].strip("<>") in mine for p in s["predicted"])
    n, k = WORDS[len(s["predicted"])], WORDS[len(s["history"])]
    after = (f"{WORDS[hits].capitalize()} of these {n} {'is a first code' if hits == 1 else 'are first codes'} of videos among the user's last {k}. "
             f"The video this user was actually shown next was <code>{short(s['next']['code'])}</code> ({gloss(s['next']['code'], s['next']['description'])}), "
             f"and its first code is {'' if any(p['next_is_it'] for p in s['predicted']) else 'not '}among the {n}.")
    pr = s["profile"]
    ads = [GLOSS[k[3:]] for k, v in pr.items() if k.startswith("ad_") and v == 1]
    yes, no = [w for k, w in SPENT if pr.get(k) == 1], [w for k, w in SPENT if pr.get(k) == 0]
    profile = (" As an example, here is the profile of a different held-out user, also drawn at random; we never show a user's history and profile together. "
               f"This user is {'female' if pr['female'] == 1 else 'male'} and aged {BRACKETS[pr['age']]}"
               + (f", and clicked ads for {listed(ads)}" if ads else ", and clicked no ads") + "; "
               + (f"the profile records {listed(yes)}" + ("; " if no else "") if yes else "")
               + (f"no {listed(no, 'or')} {'is' if len(no) == 1 else 'are'} recorded" if no else "") + ".")
    slots = dict(example=f" For example, <code>{html.escape(ex['code'])}</code> stands for {gloss(ex['code'], ex['description'])}.",
                 history=f" Here are the last {WORDS[len(s['history'])]} of one held-out user's {s['videos']} videos:", predicted=" For the user above, the most likely first codes are:",
                 profile=profile)
    blocks = []
    for p in data.INTRO:
        if isinstance(p, tuple):
            blocks.append("<ul>" + "".join(f"<li>{html.escape(i)}</li>" for i in p) + "</ul>")
            continue
        blocks.append(f"<p>{html.escape(p).format(**slots)}</p>")
        if "{history}" in p:
            blocks.append(history)
        if "{predicted}" in p:
            blocks += [predicted, f"<p>{after}</p>"]
    readers = data.VIEWER.rsplit("/", 1)[0] + "/" + data.LABELS[1]
    blocks.append(f'<p><a href="{data.VIEWER}">The neurons\' labels</a> and <a href="{readers}">those of their readers</a> are in the dataset\'s viewer.</p>')
    blocks.append('<p><a href="reels.html">Neuron reels</a> shows each chosen neuron through the videos it fires at most, one user\'s history, '
                  'its readers and the first codes.</p>')
    return '<div class="intro">' + "".join(blocks) + "</div>"


def build():
    page, parts = HtmlPage(), []
    shown = lambda c: f"<div>{page.fragment(c)}</div>"
    for key, question, script, make in SECTIONS:
        heading, comps, lines = make()
        parts.append(f'<section id="s{key}"><h2>{key}. {html.escape(question)}</h2><p class="run">{script} · run {RUNS[script]}</p><h3>{html.escape(heading)}</h3><div class="row">'
                     + "".join(map(shown, comps)) + "</div>" + '<ul class="defs">' + "".join(f"<li>{html.escape(l)}</li>" for l in lines) + "</ul>"
                     + f'<details class="told"><summary>scripts/{script}.py</summary><pre>{html.escape(doc(script))}</pre></details></section>')
    nav = (f'<p class="nav"><span>{" · ".join(f"<a href=#s{k}>{k}</a>" for k, *_ in SECTIONS)} — data: {data.DATASET} · <a href="reels.html">Neuron reels</a></span>'
           '<button type="button" id="theme">Dark mode</button></p>')
    return PAGE.format(head=THEME + page.head(), body=nav + intro() + "\n".join(parts))


def write(out):
    """Writes both pages to `out`."""
    os.makedirs(out, exist_ok=True)
    with open(f"{out}/index.html", "w") as f:
        f.write(build())
    reels.write(out, RUNS, doc, THEME)


# The light and dark switch both pages share: a reader's choice is kept in the browser for both; until there is one,
# the system's theme holds. A browser that keeps nothing (a private window) only forgets the choice.
THEME = """<script>
(() => {
  const key = "cassandra-theme", root = document.documentElement, system = matchMedia("(prefers-color-scheme: dark)");
  try { const t = localStorage.getItem(key); if (t) root.dataset.theme = t; } catch (e) {}
  const dark = () => root.dataset.theme ? root.dataset.theme === "dark" : system.matches;
  const label = b => { b.textContent = dark() ? "Light mode" : "Dark mode"; };
  addEventListener("DOMContentLoaded", () => {
    const b = document.getElementById("theme");
    label(b);
    b.addEventListener("click", () => {
      root.dataset.theme = dark() ? "light" : "dark";
      try { localStorage.setItem(key, root.dataset.theme); } catch (e) {}
      label(b);
      dispatchEvent(new Event("themechange"));
    });
    system.addEventListener("change", () => { label(b); dispatchEvent(new Event("themechange")); });
  });
})();
</script>
"""


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>cassandra</title>
<style>
:root {{ --bg: #fcfcfb; --ink: #0b0b0b; --ink-2: #52514e; --rule: #e3e2de; --edge: #cccbc7; --well: #f1f0ec; --guide: #999999; --dotted: #9a9a96; --link: #1d5fc4; color-scheme: light; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg: #131416; --ink: #e9e8e4; --ink-2: #aaa9a4; --rule: #2e3033; --edge: #3a3c40; --well: #1c1d20; --guide: #74767c; --dotted: #7c7d82; --link: #86b4ff; color-scheme: dark; }} }}
:root[data-theme="dark"] {{ --bg: #131416; --ink: #e9e8e4; --ink-2: #aaa9a4; --rule: #2e3033; --edge: #3a3c40; --well: #1c1d20; --guide: #74767c; --dotted: #7c7d82; --link: #86b4ff; color-scheme: dark; }}
svg[class^="plot-"] {{ --plot-background: var(--bg); }}
/* Inspect Viz paints a legend's box from --bs-body-bg, else white, and draws its border inline. */
:root {{ --bs-body-bg: var(--bg); }}
.legend-container {{ border-color: var(--edge) !important; }}
a {{ color: var(--link); }}
#theme {{ font: inherit; font-size: 12px; border: 1px solid var(--edge); background: var(--bg); color: var(--ink); border-radius: 6px; padding: 2px 10px; cursor: pointer; }}
body {{ margin: 0; padding: 0 16px 40px; background: var(--bg); color: var(--ink); font-family: system-ui, -apple-system, "Segoe UI", Roboto, "Noto Sans", "Noto Sans CJK SC", "PingFang SC", Arial, sans-serif; }}
.intro {{ font-size: 14px; line-height: 1.5; max-width: 900px; margin: 16px 0 0; }}
.intro p {{ margin: 0 0 10px; }}
.intro ul {{ margin: 0 0 10px; padding-left: 22px; }}
.intro code {{ font: 12px ui-monospace, SFMono-Regular, Menlo, monospace; }}
.sample {{ border-collapse: collapse; margin: 0 0 12px; font-size: 13px; }}
.sample th, .sample td {{ text-align: left; padding: 3px 10px 3px 0; border-bottom: 1px solid var(--rule); vertical-align: top; }}
.sample th {{ font-weight: 600; color: var(--ink-2); }}
.gloss {{ border-bottom: 1px dotted var(--dotted); cursor: help; }}
.run {{ font: 12px ui-monospace, SFMono-Regular, Menlo, monospace; color: var(--ink-2); margin: 0; }}
.nav {{ font-size: 13px; color: var(--ink-2); position: sticky; top: 0; background: var(--bg); padding: 8px 0; border-bottom: 1px solid var(--edge); margin: 0; z-index: 10; display: flex; gap: 12px; justify-content: space-between; align-items: center; flex-wrap: wrap; }}
section {{ margin-top: 28px; scroll-margin-top: 50px; }}
h2 {{ font-size: 17px; margin: 0 0 4px; }}
h3 {{ font: 600 12.5px/1.4 ui-monospace, SFMono-Regular, Menlo, monospace; margin: 10px 0 6px; overflow-wrap: anywhere; }}
.row {{ display: flex; flex-wrap: wrap; gap: 18px; align-items: flex-start; }}
.row > div {{ max-width: 100%; overflow-x: auto; }}
.defs {{ margin: 6px 0 0; padding: 0; list-style: none; font: 11.5px/1.4 ui-monospace, SFMono-Regular, Menlo, monospace; color: var(--ink-2); overflow-wrap: anywhere; }}
.defs li {{ margin: 0 0 3px; }}
.told summary {{ cursor: pointer; font: 600 12px/1.4 ui-monospace, SFMono-Regular, Menlo, monospace; padding: 6px 0; }}
.told pre {{ margin: 2px 0 6px; padding: 8px 10px; max-width: 1100px; background: var(--well); font: 11.5px/1.45 ui-monospace, SFMono-Regular, Menlo, monospace; white-space: pre-wrap; overflow-wrap: anywhere; }}
@media (max-width: 800px) {{ body {{ padding: 0 10px 40px; }} .row svg[class^="plot-"] {{ max-width: none; }} }}
</style>
{head}
</head><body>
{body}
</body></html>
"""


if __name__ == "__main__":
    if sys.argv[1:] == ["space"]:
        with tempfile.TemporaryDirectory() as out:
            write(out)
            data.publish(out)
        sys.exit(print(f"https://huggingface.co/spaces/{data.SPACE}"))
    out = sys.argv[1] if len(sys.argv) > 1 else OUT
    write(out)
    for f in sorted(os.listdir(out)):
        print(f"{out}/{f}", os.path.getsize(f"{out}/{f}"), "bytes")
