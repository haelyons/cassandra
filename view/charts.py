"""The charts of the results pages, each from a run of ours as the HF dataset holds it, and what their captions and paragraphs count."""

import json

import altair as alt
import numpy as np
import pandas as pd

from cassandra import data, rank
from view.labels import KIND, READ_DOWNSTREAM, RUNS, kind, named, number, record, table
from view.page import INK, guide, values, zero

GROUP = 10  # the size of a group in s_codebook and s_nextitem: chance puts its own first one time in GROUP
HELD, TRAINING = "held-out users", "training users left out of the fit"
SET = alt.Scale(domain=[HELD, TRAINING], range=["#f58518", "#4c78a8"])
FORMS = {"recif": "benchmark prompt", "card": "model card prompt", "caption": "pre-training caption", "recif, own a only": "benchmark prompt, own first code only"}


def kinds(d):
    """The colours of the kinds of label in a chart's rows, each the same in every chart."""
    shown = [(k, c) for k, c in zip(KIND.domain, KIND.range) if k in set(d.kind)]
    return alt.Scale(domain=[k for k, _ in shown], range=[c for _, c in shown])


# ---- semantic IDs and next videos

def captions():
    s = record("s_codebook", "summary.json")["summary"]
    d = pd.DataFrame([dict(dataset={"recif": "RecIF", "explorer": "Explorer"}[k.split(" codes, ")[0]], form=FORMS[k.split(" codes, ")[1].removesuffix(" form")], own_first=v["first"], captions=v["n"],
                           share=round(v["share_first"], 3), p=v["p_vs_chance"]) for k, v in s.items()])
    dots = alt.Chart(values(d)).mark_point(filled=True, size=110, opacity=0.9).encode(
        x=alt.X("share:Q", scale=alt.Scale(domain=[0, 1]), title="Share of captions likeliest after their own video's semantic ID"),
        y=alt.Y("form:N", sort=list(FORMS.values()), title=None),
        color=alt.Color("dataset:N", title="Dataset", scale=alt.Scale(domain=["RecIF", "Explorer"], range=["#54a24b", "#9a9a96"])),
        tooltip=["dataset:N", "form:N", alt.Tooltip("own_first:Q", title="own video first"), "captions:Q", alt.Tooltip("p:Q", title="p against chance", format=".1e")])
    return (guide("x", [1 / GROUP]) + dots).properties(width=560, height=alt.Step(30)).configure_axisY(labelLimit=320), d


def next_videos():
    s = np.load(data.fetch("s_nextitem", RUNS["s_nextitem"], "scores.npy"))
    asked = (("Ten histories before one user's next video", "history", rank.own_by_column(s)), ("Ten next videos after one user's history", "next video", rank.own(s)))
    panels = [(alt.Chart(values(pd.DataFrame([dict(rank=k, share=round(float(np.mean(where == k)), 3)) for k in range(1, GROUP + 1)]))).mark_bar(color="#4c78a8").encode(
                   x=alt.X("rank:O", title=f"Rank of the user's own {what}, 1 the likeliest", axis=alt.Axis(labelAngle=0)), y=alt.Y("share:Q", title="Share of users", scale=alt.Scale(domain=[0, 1])),
                   tooltip=["rank:O", "share:Q"]) + guide("y", [1 / GROUP])).properties(width=340, height=220, title=title) for title, what, where in asked]
    return alt.hconcat(*panels), len(s), [float(np.mean(where == 1)) for _, _, where in asked]


# ---- profile labels

def readouts():
    """Every read-out of s_decode, and for each label the layer that did best on the training users left out of the fit."""
    r = table("s_decode", "readout.csv")
    layers = r[r.representation.str.startswith("layer")].assign(layer=lambda d: d.representation.str.split().str[1].astype(int))
    best = layers.loc[layers.groupby("label")["val"].idxmax()].set_index("label").reindex(r.label.unique())
    for rep in ("first codes watched", "predicted first code"):
        best[rep] = r[r.representation == rep].set_index("label").held_out
    return r, layers, best


def by_layer(r, layers):
    title = lambda label: f"{named(label).removeprefix('clicked ')} ({'ρ' if number(label) else 'AUC'})"
    base = r[r.representation == "first codes watched"]
    long = pd.concat([d.assign(title=d.label.map(title), set=name, score=d[col].round(3), part=part)[["title", "layer", "set", "score", "part"]]
                      for col, name in (("held_out", HELD), ("val", TRAINING)) for d, part in ((layers, "layer"), (base.assign(layer=np.nan), "base"))])
    long = long[long.score.notna()]
    colour = alt.Color("set:N", title="Users scored", scale=SET, legend=alt.Legend(orient="top", labelLimit=300))
    lines = alt.Chart().transform_filter(alt.datum.part == "layer").mark_line(point=alt.OverlayMarkDef(size=10)).encode(
        x=alt.X("layer:Q", scale=alt.Scale(domain=[0, 35]), title="Layer"), y=alt.Y("score:Q", title=None, scale=alt.Scale(zero=False)), color=colour,
        tooltip=["title:N", "set:N", "layer:Q", "score:Q"])
    rules = alt.Chart().transform_filter(alt.datum.part == "base").mark_rule(strokeDash=[4, 3]).encode(y="score:Q", color=colour, tooltip=["title:N", "set:N", "score:Q"])
    return (alt.layer(lines, rules, data=values(long)).properties(width=170, height=110)
            .facet(facet=alt.Facet("title:N", sort=[title(l) for l in r.label.unique()], title=None), columns=5).resolve_scale(y="independent").configure_header(labelFontSize=11, labelLimit=210))


def single():
    n = table("s_decode", "neurons.json")
    n = n[n.held_out.notna()].assign(kind=lambda d: d.label.map(kind), attribute=lambda d: d.label.map(named), neuron=lambda d: "L" + d.layer.astype(str) + "." + d.neuron.astype(str))
    edge = float(n.null_max.max())
    axis = alt.Scale(domain=[-0.5, 0.5])
    dots = alt.Chart(values(n[["trained", "held_out", "kind", "attribute", "neuron", "beyond_codes", "null_max"]])).mark_point(filled=True, size=40, opacity=0.75).encode(
        x=alt.X("trained:Q", scale=axis, title="Association with the label, training users"), y=alt.Y("held_out:Q", scale=axis, title="Association with the label, held-out users"),
        color=alt.Color("kind:N", title="Profile label", scale=kinds(n)),
        tooltip=["neuron:N", alt.Tooltip("attribute:N", title="label"), alt.Tooltip("trained:Q", title="training users", format=".3f"), alt.Tooltip("held_out:Q", title="held-out users", format=".3f"),
                 alt.Tooltip("beyond_codes:Q", title="without what the first codes predict", format=".3f"), alt.Tooltip("null_max:Q", title="most with the label shuffled", format=".3f")])
    diagonal = alt.Chart(values(pd.DataFrame({"x": [-0.5, 0.5], "y": [-0.5, 0.5]}))).mark_line(color=INK, opacity=0.3, strokeDash=[2, 3]).encode(x="x:Q", y="y:Q")
    return (guide("x", [-edge, edge]) + guide("y", [-edge, edge]) + diagonal + dots).properties(width=520, height=520), n, edge


def components():
    a = record("s_axes", "axes.json")
    share = pd.DataFrame([dict(layer=int(l), component=f"PC{k + 1}", share=round(v, 4)) for l, r in a.items() for k, v in enumerate(r["share"][:3])])
    track = ("female", "ad_游戏", "rate_longview")
    r = pd.DataFrame([dict(layer=int(l), component=f"PC{k + 1}", attribute=named(n), r=round(abs(r_["labels"][k][n]), 3))
                      for l, r_ in a.items() for k in range(2) for n in track if n in r_["labels"][k]])
    pcs = alt.Scale(domain=["PC1", "PC2", "PC3"], range=["#4c78a8", "#f58518", "#9a9a96"])
    left = alt.Chart(values(share)).mark_line(point=alt.OverlayMarkDef(size=12)).encode(
        x=alt.X("layer:Q", title="Layer"), y=alt.Y("share:Q", title="Share of the variance across users"), color=alt.Color("component:N", title="Principal component", scale=pcs),
        tooltip=["layer:Q", "component:N", "share:Q"]).properties(width=420, height=280)
    right = alt.Chart(values(r)).mark_point(filled=True, size=50).encode(
        x=alt.X("layer:Q", title="Layer"), y=alt.Y("r:Q", scale=alt.Scale(domain=[0, 0.7]), title="Size of the correlation with the label"),
        color=alt.Color("component:N", title="Principal component", scale=pcs), shape=alt.Shape("attribute:N", title="Profile label", legend=alt.Legend(symbolFillColor=INK, symbolStrokeColor=INK)),
        tooltip=["layer:Q", "component:N", alt.Tooltip("attribute:N", title="label"), "r:Q"]).properties(width=420, height=280)
    return alt.hconcat(left, right), a


# ---- steering

ALONG = {"label": "Along the label's difference", "random": "Along a random direction"}
SCOPES = {"best layer": "At the label's best layer", "every layer": "At every layer"}


def steered():
    t = table("s_steer", "steer.csv")
    d = t[t.move != "floor"].assign(kind=lambda d: d.label.map(kind), attribute=lambda d: d.label.map(named), side=lambda d: d.label + np.where(d.k > 0, "+", "-"),
                                    move=lambda d: d.move.map(ALONG), scope=lambda d: d.scope.map(SCOPES))
    d = d[["k", "toward_label", "attribute", "side", "kind", "move", "scope", "kl", "mass_on_label_codes"]].round(4)
    colour = alt.Color("kind:N", title="Profile label", scale=kinds(d))
    x, y = alt.X("k:Q", scale=alt.Scale(domain=[-1.1, 1.1]), title="k"), alt.Y("toward_label:Q", scale=alt.Scale(domain=[-0.7, 0.7]), title="Move toward the label's codes, ρ")
    tip = [alt.Tooltip("attribute:N", title="label"), "k:Q", alt.Tooltip("toward_label:Q", title="ρ"), alt.Tooltip("kl:Q", title="KL from the unmoved prediction"),
           alt.Tooltip("mass_on_label_codes:Q", title="probability moved onto the label's codes")]
    lines = alt.Chart().mark_line(opacity=0.6).encode(x=x, y=y, detail="side:N", color=colour)
    dots = alt.Chart().mark_point(filled=True, size=25).encode(x=x, y=y, color=colour, tooltip=tip)
    grid = (alt.layer(zero("y"), lines, dots, data=values(d)).properties(width=330, height=200)
            .facet(column=alt.Column("move:N", sort=list(ALONG.values()), title=None), row=alt.Row("scope:N", sort=list(SCOPES.values()), title=None)).configure_header(labelFontSize=13))
    return grid, t


# ---- twelve neurons

DROPPED, REPLACED = "20 videos taken out", "Last 20 videos replaced from another history"
EDITED = {"fired": "the 20 the neuron fires for most", "random": "20 others at random"}


def is_control(unit):
    from cassandra import units

    return unit not in {f"L{l}.{n}" for l, n in units.CHOSEN}


def edits():
    b = table("s_battery", "battery.parquet")
    b = b[b.edit.isin(["drop fired", "drop random", "graft fired", "graft random"])]
    m = b.groupby(["unit", "edit"]).change_sd.median().round(3).reset_index().assign(
        pair=lambda d: d.edit.str.split().str[0].map({"drop": DROPPED, "graft": REPLACED}), videos=lambda d: d.edit.str.split().str[1].map(EDITED),
        neuron=lambda d: d.unit.where(~d.unit.map(is_control), d.unit + " (at random)"))
    order = m[m.edit == "graft fired"].sort_values("change_sd").neuron.tolist()
    dots = alt.Chart().mark_point(filled=True, size=55).encode(
        x=alt.X("change_sd:Q", title="Median change at the end of the prompt, standard deviations"), y=alt.Y("neuron:N", sort=order, title=None),
        color=alt.Color("videos:N", title="Videos taken out or put in", scale=alt.Scale(domain=list(EDITED.values()), range=["#f58518", "#9a9a96"]), legend=alt.Legend(labelLimit=300)),
        tooltip=["neuron:N", "edit:N", "change_sd:Q"])
    return (alt.layer(zero("x"), dots, data=values(m.drop(columns="unit"))).properties(width=330, height=alt.Step(16))
            .facet(column=alt.Column("pair:N", sort=[DROPPED, REPLACED], title=None)).configure_header(labelFontSize=13)), m


FIRST, SECOND = "first 20, before the answers", "second 20, after them"


def blind():
    t = table("s_read", "reads.csv")
    m = t.groupby(["unit", "control"]).agg(a=("a_balanced", "mean"), b=("b_balanced", "mean")).reset_index()
    m["reading"] = m.unit.map(t.sort_values("b_balanced").groupby("unit").tail(1).set_index("unit").label)  # as s_labels picks a description
    m = m.assign(drawn=np.where(m.control, "control, at random", "one of the twelve"))
    long = pd.concat([m.assign(videos=FIRST, score=m.a), m.assign(videos=SECOND, score=m.b)])[["unit", "drawn", "videos", "score", "reading"]]
    dots = alt.Chart(values(long)).mark_point(filled=True, size=70).encode(
        x=alt.X("score:Q", scale=alt.Scale(domain=[0, 1]), title="Balanced accuracy on unseen videos"), y=alt.Y("unit:N", sort=m.sort_values("b").unit.tolist(), title=None),
        color=alt.Color("videos:N", title="Videos predicted", scale=alt.Scale(domain=[FIRST, SECOND], range=["#9a9a96", "#4c78a8"]), legend=alt.Legend(labelLimit=300)),
        shape=alt.Shape("drawn:N", title="Neuron or direction", sort=["one of the twelve", "control, at random"], legend=alt.Legend(symbolFillColor=INK, symbolStrokeColor=INK)),
        tooltip=[alt.Tooltip("unit:N", title="neuron"), alt.Tooltip("drawn:N", title="chosen"), "videos:N", "score:Q", alt.Tooltip("reading:N", title="description")])
    return (guide("x", [0.5]) + dots).properties(width=560, height=alt.Step(18)), t


END, HISTORY = "at the end of the prompt", "at every token before the end"


def downstream():
    r = record("s_reach", "reach.json")
    d = pd.DataFrame([dict(writer=u, scope=END if s == "end" else HISTORY, reader=f"L{x['layer']}.{x['neuron']}", layer=x["layer"], effect_sd=round(x["effect_sd"], 4),
                           t=round(x["t"], 1), tracks=", ".join(f"{named(k)} {v:+.2f}" for k, v in x["profile"].items()))
                      for u, v in r.items() if u != "captions" for s in ("end", "history") for x in v[s]["readers"]])
    dots = alt.Chart().mark_point(filled=True, size=30).encode(
        x=alt.X("layer:Q", scale=alt.Scale(domain=[10, 36]), title="Layer of the downstream neuron"), y=alt.Y("effect_sd:Q", title="Change, sd"),
        color=alt.Color("scope:N", title="Chosen neuron scaled", scale=alt.Scale(domain=[END, HISTORY], range=["#4c78a8", "#f58518"]), legend=alt.Legend(labelLimit=300, orient="top")),
        tooltip=[alt.Tooltip("reader:N", title="downstream neuron"), alt.Tooltip("scope:N", title="scaled"), alt.Tooltip("effect_sd:Q", title="change, sd"), "t:Q", alt.Tooltip("tracks:N", title="correlates with")])
    return (alt.layer(zero("y"), dots, data=values(d)).properties(width=210, height=120)
            .facet(facet=alt.Facet("writer:N", sort=list(dict.fromkeys(d.writer)), title=None), columns=4).resolve_scale(y="independent").configure_header(labelFontSize=12)), d


def seen_before():
    """How many of the videos the readers of s_read were tested on had their caption on the sheet too, and of how many."""
    run, tests = RUNS["s_read"], []
    for i in json.load(open(data.fetch("s_cards", run, "key.json"))):
        sheet = open(data.fetch("s_cards", run, f"cards/{i}.md")).read()
        tests += [bool(v["text"]) and v["text"][:60] in sheet for part in json.load(open(data.fetch("s_cards", run, f"heldout/{i}.json"))).values() for v in part]
    return sum(tests), len(tests)


def described():
    """The two blind readers' last verdicts, by neuron, of the twelve and their controls and of the downstream neurons."""
    return table("s_read", "reads.csv"), table("s_read", "reads.csv", READ_DOWNSTREAM)
