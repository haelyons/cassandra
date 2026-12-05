"""One plot to a result of ours: does the model read a dataset's codes as their videos (s_codebook), does it
read the person (s_nextitem), what of a profile do its neurons hold, layer by layer, beside the videos
alone (s_decode), do single neurons hold up on users who did not train it (s_decode), and does moving the
neurons move the recommendation (s_steer)? Along how many directions do users differ (s_axes), does a unit at
the end follow the videos it fires for or what was watched lately (s_battery), and does a blind reader's label
of a unit predict it on videos it has not seen (s_read), and which later neurons does a chosen neuron move
(s_reach)? Each script's docstring stands at the foot of the page.

python -m view.build [dir]            writes index.html, and the reels pages (view/reels.py), to dir, view/dist by default,
                                      from the runs of RUNS in the HF dataset
python -m http.server -d view/dist    serves them on http://localhost:8000
python -m view.build space            puts them in the HF Space instead (cassandra/data.py)

The pages are made as gauntlet's are (view/page.py): their data is inline and their scripts come from cdn.jsdelivr.net.
"""

import ast
import json
import os
import sys
import tempfile
from html import escape

import altair as alt
import numpy as np
import pandas as pd

from cassandra import data, rank
from view import reels
from view.page import INK, chart, h2, page, table, values

OUT = "view/dist"
RUNS = dict(s_codebook="20261202-43460ab", s_nextitem="20261202-9361bda", s_decode="20261202-3348aca", s_steer="20261202-875c530", s_axes="20261202-93509ee",
            s_battery="20261202-f07d219", s_read="20261202-f3b21d1", s_reach="20261202-7f4bc7b", s_sample="20261202-9b735f6",
            s_reel="20261202-edcc60d", s_gloss="20261202-edcc60d", s_labels="20261202-bc868a9")
GROUP = 10  # the size of a group in s_codebook and s_nextitem: chance puts its own first one time in GROUP
KINDS = {"who": ("female", "age", "minor"), "money": ("tips_live", "tips_live_yuan", "pays_games", "pays_drama", "buys"),
         "ad clicked": None, "searched": ("searched",), "did with videos": None}
KIND = alt.Scale(domain=list(KINDS), range=["#4c78a8", "#f58518", "#54a24b", "#e45756", "#b279a2"])
SET = alt.Scale(domain=["held out", "trained, not fitted"], range=["#f58518", "#4c78a8"])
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


def doc(script):
    return ast.get_docstring(ast.parse(open(f"scripts/{script}.py").read()))


def guide(axis, at):
    """Reference lines at the values `at`, in the theme's text colour."""
    return alt.Chart(values(pd.DataFrame({"at": at}))).mark_rule(color=INK, opacity=0.45, strokeDash=[4, 3]).encode(**{axis: "at:Q"})


def zero(axis):
    """A line at 0 in each panel of a faceted chart, whose layers share its data: one row per panel."""
    return alt.Chart().transform_aggregate(n="count()").mark_rule(color=INK, opacity=0.45, strokeDash=[4, 3]).encode(**{axis: alt.datum(0)})


def codebook():
    s = json.load(open(data.fetch("s_codebook", RUNS["s_codebook"], "summary.json")))["summary"]
    d = pd.DataFrame([dict(codes=k.split(" codes, ")[0], form=k.split(" codes, ")[1].removesuffix(" form"), own_first=v["first"], captions=v["n"],
                           share=round(v["share_first"], 3), p=v["p_vs_chance"]) for k, v in s.items()])
    dots = alt.Chart(values(d)).mark_point(filled=True, size=110, opacity=0.9).encode(
        x=alt.X("share:Q", scale=alt.Scale(domain=[0, 1]), title="Share of captions made likeliest by their own video's codes"),
        y=alt.Y("form:N", sort=list(dict.fromkeys(d.form)), title=None),
        color=alt.Color("codes:N", title="Whose codes", scale=alt.Scale(domain=["recif", "explorer"], range=["#54a24b", "#9a9a96"])),
        tooltip=["codes:N", "form:N", alt.Tooltip("own_first:Q", title="made likeliest"), "captions:Q", alt.Tooltip("p:Q", title="p against chance", format=".1e")])
    return [h2(f"Each point is the share of {d.captions.iloc[0]} captions that the model finds likelier after their own video's three codes than after those of any of nine other videos."),
            chart((guide("x", [1 / GROUP]) + dots).properties(width=560, height=alt.Step(30)).configure_axisY(labelLimit=320)),
            h2("The line is chance, one in ten. RecIF's codes are those the model was trained on; Explorer's come from a later tokenizer, which it does not read."),
            h2("A form is how the model is asked: RecIF's item-understanding prompt, the chat form of the model card, or the paper's pre-training captions; "
               "\"recif, own a only\" gives the video its own first code and another video's second and third.")]


def nextitem():
    s = np.load(data.fetch("s_nextitem", RUNS["s_nextitem"], "scores.npy"))
    asked = (("Their own history among ten, their next video fixed", rank.own_by_column(s)), ("Their own next video among ten, their history fixed", rank.own(s)))
    panels = [(alt.Chart(values(pd.DataFrame([dict(rank=k, share=round(float(np.mean(where == k)), 3)) for k in range(1, GROUP + 1)]))).mark_bar(color="#4c78a8").encode(
                   x=alt.X("rank:O", title="Rank of the user's own, 1 the likeliest", axis=alt.Axis(labelAngle=0)), y=alt.Y("share:Q", title="Share of users", scale=alt.Scale(domain=[0, 1])),
                   tooltip=["rank:O", "share:Q"]) + guide("y", [1 / GROUP])).properties(width=340, height=220, title=title) for title, where in asked]
    return [h2(f"Each bar is the share of {len(s)} users who did not train the model whose own comes at that rank among ten."),
            chart(alt.hconcat(*panels)),
            h2("On the left the user's next video is scored after their own history and after nine other users'; on the right, after their own history, "
               "their own next video and nine other users' next videos are. The line is chance, one in ten.")]


def readout():
    r = pd.read_csv(data.fetch("s_decode", RUNS["s_decode"], "readout.csv"))
    metric = lambda label: "ρ" if label in ("age", "tips_live_yuan") or label.startswith("rate_") else "AUC"
    title = lambda label: f"{named(label)} · {metric(label)}"
    layers = r[r.representation.str.startswith("layer")].assign(layer=lambda d: d.representation.str.split().str[1].astype(int))
    base = r[r.representation == "first codes watched"]
    long = pd.concat([d.assign(title=d.label.map(title), set=name, score=d[col].round(3), part=part)[["title", "layer", "set", "score", "part"]]
                      for col, name in (("held_out", "held out"), ("val", "trained, not fitted"))
                      for d, part in ((layers, "layer"), (base.assign(layer=np.nan), "base"))])
    long = long[long.score.notna()]
    colour = alt.Color("set:N", title="Users scored", scale=SET)
    lines = alt.Chart().transform_filter(alt.datum.part == "layer").mark_line(point=alt.OverlayMarkDef(size=10)).encode(
        x=alt.X("layer:Q", scale=alt.Scale(domain=[0, 35]), title="Layer"), y=alt.Y("score:Q", title=None, scale=alt.Scale(zero=False)), color=colour,
        tooltip=["title:N", "set:N", "layer:Q", "score:Q"])
    rules = alt.Chart().transform_filter(alt.datum.part == "base").mark_rule(strokeDash=[4, 3]).encode(y="score:Q", color=colour, tooltip=["title:N", "set:N", "score:Q"])
    grid = (alt.layer(lines, rules, data=values(long)).properties(width=150, height=110)
            .facet(facet=alt.Facet("title:N", sort=[title(l) for l in r.label.unique()], title=None), columns=6).resolve_scale(y="independent").configure_header(labelFontSize=12))
    return [h2("Each line is how well a linear read-out of one layer's 12,288 neurons, at the moment the model recommends, tells users apart by one thing their profile or behaviour records."),
            h2("The dashed line is the same read-out of what the videos say without the model, the share of each first code among them: a layer above it reads out more than the videos alone."),
            chart(grid),
            h2("Scores are AUC for a yes-or-no label, where 0.5 is chance, and Spearman's ρ for a number, where 0 is; held-out users never trained the model. "
               "What users did with their videos is known of trained users only.")]


def neurons():
    n = pd.read_json(data.fetch("s_decode", RUNS["s_decode"], "neurons.json"))
    n = n[n.held_out.notna()].assign(kind=lambda d: d.label.map(kind), attribute=lambda d: d.label.map(named), neuron=lambda d: "L" + d.layer.astype(str) + "." + d.neuron.astype(str))
    edge = float(n.null_max.max())
    axis = alt.Scale(domain=[-0.5, 0.5])
    dots = alt.Chart(values(n[["trained", "held_out", "kind", "attribute", "neuron", "beyond_codes", "null_max"]])).mark_point(filled=True, size=40, opacity=0.75).encode(
        x=alt.X("trained:Q", scale=axis, title="Among trained users"), y=alt.Y("held_out:Q", scale=axis, title="Among held-out users"),
        color=alt.Color("kind:N", title="What the label is", scale=KIND), tooltip=["neuron:N", "attribute:N", "trained:Q", "held_out:Q", "beyond_codes:Q", alt.Tooltip("null_max:Q", title="shuffled max")])
    diagonal = alt.Chart(values(pd.DataFrame({"x": [-0.5, 0.5], "y": [-0.5, 0.5]}))).mark_line(color=INK, opacity=0.3, strokeDash=[2, 3]).encode(x="x:Q", y="y:Q")
    return [h2(f"Each point is one of {len(n)} neurons, the ten of any layer that best tell users apart by one of {n.label.nunique()} labels among trained users: "
               "how well it does there and among users held out of the model's training."),
            chart((guide("x", [-edge, edge]) + guide("y", [-edge, edge]) + diagonal + dots).properties(width=520, height=520)),
            h2(f"Scores are AUC − 0.5 for a yes-or-no label and Spearman's ρ for a number, 0 being chance. The dotted diagonal is as good held out as trained; "
               f"the dashed lines at ±{edge:.3f} are the most any neuron of any layer did with a label shuffled among users.")]


def steer():
    t = pd.read_csv(data.fetch("s_steer", RUNS["s_steer"], "steer.csv"))
    t = t[t.move != "floor"].assign(kind=lambda d: d.label.map(kind), attribute=lambda d: d.label.map(named), side=lambda d: d.label + np.where(d.k > 0, "+", "-"),
                                    move=lambda d: d.move.map({"label": "Along the label's difference", "random": "Along a random direction"}),
                                    scope=lambda d: d.scope.map({"best layer": "At its best layer", "every layer": "At every layer"}))
    d = t[["k", "toward_label", "attribute", "side", "kind", "move", "scope", "kl", "mass_on_label_codes"]].round(4)
    colour = alt.Color("kind:N", title="What the label is", scale=KIND)
    x, y = alt.X("k:Q", scale=alt.Scale(domain=[-1.1, 1.1]), title="k"), alt.Y("toward_label:Q", scale=alt.Scale(domain=[-0.7, 0.7]), title="Toward the label's codes, ρ")
    tip = ["attribute:N", "k:Q", "toward_label:Q", "kl:Q", alt.Tooltip("mass_on_label_codes:Q", title="mass on its codes")]
    lines = alt.Chart().mark_line(opacity=0.6).encode(x=x, y=y, detail="side:N", color=colour)
    dots = alt.Chart().mark_point(filled=True, size=25).encode(x=x, y=y, color=colour, tooltip=tip)
    grid = (alt.layer(zero("y"), lines, dots, data=values(d)).properties(width=330, height=200)
            .facet(column=alt.Column("move:N", sort=["Along the label's difference", "Along a random direction"], title=None),
                   row=alt.Row("scope:N", sort=["At its best layer", "At every layer"], title=None)).configure_header(labelFontSize=13))
    return [h2("Each line is one label and one sign of k: how far the model's prediction of the next video's first code moves toward the codes the label's users watch more than others do, "
               "as 300 held-out users' neurons are moved by k times the difference between the mean neurons of the label's users and of the others."),
            chart(grid),
            h2("The random direction is as large as the label's difference at each layer; the best layer is where the label's read-out does best."),
            h2("Toward the label's codes is Spearman's ρ, over first codes, of the prediction's change with how much more the label's users watch each; 0 is no move toward them. k = 0 is not run.")]


def axes():
    a = json.load(open(data.fetch("s_axes", RUNS["s_axes"], "axes.json")))
    share = pd.DataFrame([dict(layer=int(l), component=f"PC{k + 1}", share=round(v, 4)) for l, r in a.items() for k, v in enumerate(r["share"][:3])])
    track = ("female", "ad_游戏", "rate_longview")
    r = pd.DataFrame([dict(layer=int(l), component=f"PC{k + 1}", attribute=named(n), r=round(abs(r_["labels"][k][n]), 3))
                      for l, r_ in a.items() for k in range(2) for n in track if n in r_["labels"][k]])
    pcs = alt.Scale(domain=["PC1", "PC2", "PC3"], range=["#4c78a8", "#f58518", "#9a9a96"])
    left = alt.Chart(values(share)).mark_line(point=alt.OverlayMarkDef(size=12)).encode(
        x=alt.X("layer:Q", title="Layer"), y=alt.Y("share:Q", title="Share of all variance"), color=alt.Color("component:N", title="Component", scale=pcs),
        tooltip=["layer:Q", "component:N", "share:Q"]).properties(width=420, height=280)
    right = alt.Chart(values(r)).mark_point(filled=True, size=50).encode(
        x=alt.X("layer:Q", title="Layer"), y=alt.Y("r:Q", scale=alt.Scale(domain=[0, 0.7]), title="|r| with the component"),
        color=alt.Color("component:N", title="Component", scale=pcs), shape=alt.Shape("attribute:N", title="What it correlates with"),
        tooltip=["layer:Q", "component:N", "attribute:N", "r:Q"]).properties(width=420, height=280)
    return [h2("On the left, each line is the share of all variance across trained users, at the moment of recommendation, that one principal component of a layer holds, each neuron standardised."),
            h2("On the right, each point is how strongly PC1 or PC2 of a layer correlates with being female, clicking games ads or the long-view rate, among trained users, "
               "where that is among the six things the component correlates with most; a component's sign is arbitrary."),
            chart(alt.hconcat(left, right))]


def battery():
    b = pd.read_parquet(data.fetch("s_battery", RUNS["s_battery"], "battery.parquet"))
    b = b[b.edit.isin(["drop fired", "drop random", "graft fired", "graft random"])]
    pairs = {"drop": "Drop: 20 videos taken out", "graft": "Graft: the last 20 videos replaced"}
    m = b.groupby(["unit", "edit"]).change_sd.median().round(3).reset_index().assign(pair=lambda d: d.edit.str.split().str[0].map(pairs), videos=lambda d: d.edit.str.split().str[1])
    order = m[m.edit == "graft fired"].sort_values("change_sd").unit.tolist()
    dots = alt.Chart().mark_point(filled=True, size=55).encode(
        x=alt.X("change_sd:Q", title="Median change at the end, standard deviations"), y=alt.Y("unit:N", sort=order, title=None),
        color=alt.Color("videos:N", title="Videos edited", scale=alt.Scale(domain=["fired", "random"], range=["#f58518", "#9a9a96"])), tooltip=["unit:N", "edit:N", "change_sd:Q"])
    return [h2("Each point is the median change in one unit at the end of a history when the history is edited: with the videos the unit fires most for, or with as many at random."),
            chart(alt.layer(zero("x"), dots, data=values(m)).properties(width=330, height=alt.Step(16)).facet(column=alt.Column("pair:N", title=None)).configure_header(labelFontSize=13)),
            h2("Drop removes 20 videos from the history of a user the unit is highest for at the end; graft replaces the last 20 videos of a user it is lowest for with 20 of a high user's. "
               "A change is in standard deviations of the unit across users.")]


def read():
    t = pd.read_csv(data.fetch("s_read", RUNS["s_read"], "reads.csv"))
    m = t.groupby(["unit", "control"]).agg(a=("a_balanced", "mean"), b=("b_balanced", "mean"), reading=("label", "first")).reset_index()
    m = m.assign(unit_is=np.where(m.control, "drawn at random", "chosen"))
    long = pd.concat([m.assign(videos="A, before feedback", score=m.a), m.assign(videos="B, after feedback", score=m.b)])[["unit", "unit_is", "videos", "score", "reading"]]
    order = m.sort_values("b").unit.tolist()
    dots = alt.Chart(values(long)).mark_point(filled=True, size=70).encode(
        x=alt.X("score:Q", scale=alt.Scale(domain=[0, 1]), title="Balanced accuracy on unseen videos"), y=alt.Y("unit:N", sort=order, title=None),
        color=alt.Color("videos:N", title="Videos predicted", scale=alt.Scale(domain=["A, before feedback", "B, after feedback"], range=["#9a9a96", "#4c78a8"])),
        shape=alt.Shape("unit_is:N", title="Unit"), tooltip=["unit:N", "unit_is:N", "videos:N", "score:Q", "reading:N"])
    return [h2("Each point is how well a reader that knows nothing of a unit predicts, from its own reading of the unit, which unseen videos fire it: on videos A, then on videos B after seeing how A went."),
            chart((guide("x", [0.5]) + dots).properties(width=560, height=alt.Step(18))),
            h2("Balanced accuracy is the mean of the share right among videos that fire the unit and among those that barely do, over two readers; the line is chance, 0.5. "
               "Units drawn at random are neurons and directions in the same layers as the chosen.")]


def reach():
    r = json.load(open(data.fetch("s_reach", RUNS["s_reach"], "reach.json")))
    rows = [dict(writer=u, scope="at the end" if s == "end" else "over the history", reader=f"L{x['layer']}.{x['neuron']}", layer=x["layer"], effect_sd=round(x["effect_sd"], 4),
                 t=round(x["t"], 1), tracks=", ".join(f"{k} {v:+.2f}" for k, v in x["profile"].items()))
            for u, v in r.items() if u != "captions" for s in ("end", "history") for x in v[s]["readers"]]
    d = pd.DataFrame(rows)
    dots = alt.Chart().mark_point(filled=True, size=30).encode(
        x=alt.X("layer:Q", scale=alt.Scale(domain=[10, 36]), title="Reader's layer"), y=alt.Y("effect_sd:Q", title="Effect, sd"),
        color=alt.Color("scope:N", title="Chosen neuron scaled", scale=alt.Scale(domain=["at the end", "over the history"], range=["#4c78a8", "#f58518"])),
        tooltip=["reader:N", "scope:N", "effect_sd:Q", "t:Q", "tracks:N"])
    grid = (alt.layer(zero("y"), dots, data=values(d)).properties(width=200, height=120)
            .facet(facet=alt.Facet("writer:N", sort=list(dict.fromkeys(d.writer)), title=None), columns=4).resolve_scale(y="independent").configure_header(labelFontSize=12))
    return [h2("Each point is a later neuron that reads one chosen neuron: how much it moves at the end, in its own standard deviations across users, for each unit the chosen neuron adds."),
            chart(grid),
            h2("The chosen neuron is scaled at the end alone, or at every token of the history. Readers kept have |t| of 4 or more over 40 users, the 15 largest in each.")]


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
# code, of the video shown for it.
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


def gloss(code):
    if code not in SAMPLE_GLOSS:
        raise KeyError(f"no gloss for {code}: write one for s_sample's run {RUNS['s_sample']}")
    return escape(SAMPLE_GLOSS[code])


def intro():
    """data.INTRO with s_sample's run in its slots."""
    s = json.load(open(data.fetch("s_sample", RUNS["s_sample"], "sample.json")))
    short = lambda code: escape(code.removeprefix("<|sid_begin|>").removesuffix("<|sid_end|>"))
    ex = s["history"][EXAMPLE]
    history = table(["Code", "What it shows, in English", "The platform's description"],
                    [[f"<code>{short(h['code'])}</code>", gloss(h["code"]), escape(h["description"])] for h in s["history"]])
    predicted = table(["First code", "Probability", "A video that carries it, in English", "The platform's description"],
                      [[f"<code>{escape(p['first_code'])}</code>", f"{p['p']:.3f}", gloss(p["first_code"]), escape(p["description"])] for p in s["predicted"]])
    mine = {h["code"].split("><")[1] for h in s["history"]}
    hits = sum(p["first_code"].strip("<>") in mine for p in s["predicted"])
    n, k = WORDS[len(s["predicted"])], WORDS[len(s["history"])]
    after = (f"{WORDS[hits].capitalize()} of these {n} {'is a first code' if hits == 1 else 'are first codes'} of videos among the user's last {k}. "
             f"The video this user was actually shown next was <code>{short(s['next']['code'])}</code> ({gloss(s['next']['code'])}), "
             f"and its first code is {'' if any(p['next_is_it'] for p in s['predicted']) else 'not '}among the {n}.")
    pr = s["profile"]
    ads = [GLOSS[k[3:]] for k, v in pr.items() if k.startswith("ad_") and v == 1]
    yes, no = [w for k, w in SPENT if pr.get(k) == 1], [w for k, w in SPENT if pr.get(k) == 0]
    profile = (" As an example, here is the profile of a different held-out user, also drawn at random; we never show a user's history and profile together. "
               f"This user is {'female' if pr['female'] == 1 else 'male'} and aged {BRACKETS[pr['age']]}"
               + (f", and clicked ads for {listed(ads)}" if ads else ", and clicked no ads") + "; "
               + (f"the profile records {listed(yes)}" + ("; " if no else "") if yes else "")
               + (f"no {listed(no, 'or')} {'is' if len(no) == 1 else 'are'} recorded" if no else "") + ".")
    slots = dict(example=f" For example, <code>{escape(ex['code'])}</code> stands for {gloss(ex['code'])}.",
                 history=f" Here are the last {WORDS[len(s['history'])]} of one held-out user's {s['videos']} videos:", predicted=" For the user above, the most likely first codes are:",
                 profile=profile)
    blocks = []
    for p in data.INTRO:
        if isinstance(p, tuple):
            blocks.append("<ul>" + "".join(f"<li>{escape(i)}</li>" for i in p) + "</ul>")
            continue
        blocks.append(f"<p>{escape(p).format(**slots)}</p>")
        if "{history}" in p:
            blocks.append(history)
        if "{predicted}" in p:
            blocks += [predicted, f"<p>{after}</p>"]
    return blocks


def build():
    readers = data.VIEWER.rsplit("/", 1)[0] + "/" + data.LABELS[1]
    body = [f"<h1>Each plot below answers one question about what OneRec-8B-Pro, a short-video recommender, holds about the people it serves.</h1>",
            *intro(),
            f'<p><a href="{data.VIEWER}">The neurons\' labels</a> and <a href="{readers}">those of their readers</a> are in the dataset\'s viewer. '
            '<a href="reels.html">Neuron reels</a> shows each chosen neuron through the videos it fires at most.</p>',
            h2("Each row is one question, with the script that answers it and the run its plot draws."),
            table(["Question", "Script", "Run"], [[f'<a href="#s{key}">{key}. {escape(q)}</a>', f'<a href="#{script}">scripts/{script}.py</a>', RUNS[script]]
                                                  for key, q, script, _ in SECTIONS])]
    for key, question, script, make in SECTIONS:
        body += [f'<h2 id="s{key}" style="font-size: 20px; margin-top: 64px">{key}. {escape(question)}</h2>', *make(),
                 f'<p><a href="#{script}">scripts/{script}.py</a>, run {RUNS[script]}</p>']
    for script in dict.fromkeys(s for _, _, s, _ in SECTIONS):
        body += [f'<h2 id="{script}">What scripts/{script}.py asks, and how it is run, from its docstring.</h2>', f"<pre>{escape(doc(script))}</pre>"]
    return page("cassandra", body)


def write(out):
    """Writes the pages to `out`."""
    os.makedirs(out, exist_ok=True)
    with open(f"{out}/index.html", "w") as f:
        f.write(build())
    reels.write(out, RUNS, doc)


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
