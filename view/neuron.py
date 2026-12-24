"""A page for each of the twelve neurons, from a run of s_reel, its glosses (s_gloss) and the neurons' labels (s_labels): the videos
it fires for most and least, its activation at the same video in different histories and at the end of the prompt, a history with
high and one with low activations, its mean by first code, and its downstream neurons."""

import re

import altair as alt
import numpy as np
import pandas as pd

from cassandra import units
from view.labels import named, number, record, table
from view.page import INK, guide, signed, values

POS, NEG = "#f58518", "#4c78a8"  # an activation above 0, and below


def file_of(name):
    return f"reels-{name.replace('.', '-')}.html"


class Recorded:
    """What the pages read of the twelve neurons and their downstream neurons."""

    def __init__(self):
        self.reel, self.en = record("s_reel", "reel.json"), record("s_gloss", "gloss.json")
        self.zh = self.reel["captions"]
        self.neurons, self.readers = table("s_labels", "neurons.csv").set_index("neuron"), table("s_labels", "readers.csv").set_index("reader")
        self.chosen = sorted((f"L{l}.{k}" for l, k in units.CHOSEN), key=lambda x: -self.neurons.loc[x, "fires_for_held_b"])

    def gloss(self, pid):
        return self.en[str(pid)] if self.zh[str(pid)] else "RecIF gives this video no caption."

    def caption(self, pid):
        """RecIF's caption of a video, without the name of a student whose papers one of the videos shows."""
        return re.sub(r"学生..的个人信息", "学生的个人信息", self.zh[str(pid)])

    def downstream(self, name):
        return [x for x, v in self.reel["units"].items() if v["reads"] and v["reads"][0] == name]

    def scaled(self, x):
        return "at the end of the prompt" if self.readers.loc[x, "scope"] == "end" else "at every token before the end"

    def chosen_for(self, name):
        """The label a neuron was chosen for, its association with it, and the measure of that."""
        label, v = self.neurons.loc[name, "chosen_for"].split()
        return named(label), signed(float(v), 3), "Spearman’s ρ" if number(label) else "AUC minus 0.5"

    def scores(self, name):
        n = self.neurons if name in self.neurons.index else self.readers
        return f"{n.loc[name, 'fires_for_held_a']:.2f}", f"{n.loc[name, 'fires_for_held_b']:.2f}"


def shelf(p, r, vs):
    p.table(["", "Mean activation", "Times seen", "Semantic ID", "Description in English", "RecIF’s caption"],
            [[i + 1, signed(v["mean"], 3), v["n"], (" ".join(map(str, v["code"])), None), r.gloss(v["pid"]), r.caption(v["pid"])] for i, v in enumerate(vs)], numeric=("Mean activation", "Times seen"))


def spread(u, r):
    """Each listed video's activation in every history it is in."""
    ticks = pd.DataFrame([dict(video=f"{part} {i + 1}", act=round(a, 4), gloss=g) for part, vs in (("highest", u["reels"]), ("highest, seen 3+", u["repeated"]), ("lowest", u["opposite"]))
                          for i, v in enumerate(vs) for g in [r.gloss(v["pid"])] for a in v["acts"]])
    strip = alt.Chart(values(ticks)).mark_tick(thickness=2, opacity=0.7).encode(
        x=alt.X("act:Q", title="Activation at the video's last token, each time it was seen"), y=alt.Y("video:N", sort=list(dict.fromkeys(ticks.video)), title=None),
        color=alt.condition(alt.datum.act >= 0, alt.value(POS), alt.value(NEG)), tooltip=["video:N", alt.Tooltip("act:Q", title="activation"), alt.Tooltip("gloss:N", title="description")])
    return (guide("x", [0]) + strip).properties(width=640, height=alt.Step(16))


def histogram(u):
    e, c = u["videos"]["edges"], u["videos"]["counts"]
    bins = pd.DataFrame(dict(start=e[:-1], end=e[1:], videos=c))
    bars = alt.Chart(values(bins[bins.videos > 0].round(4))).mark_bar(color=NEG, opacity=0.85).encode(
        x=alt.X("start:Q", title=None), x2="end:Q", y=alt.Y("videos:Q", scale=alt.Scale(type="symlog"), title="Videos, symmetric log scale"), y2=alt.datum(0),
        tooltip=["start:Q", "end:Q", "videos:Q"]).properties(width=720, height=200)
    ends = alt.Chart(values(pd.DataFrame({"end": np.round(u["end"], 4)}))).mark_tick(color=POS, opacity=0.35).encode(
        x=alt.X("end:Q", title="Activation"), tooltip=alt.Tooltip("end:Q", title="at the end of the prompt")).properties(width=720, height=24)
    return alt.vconcat(bars, ends, spacing=4).resolve_scale(x="shared")


def history(x, s, r):
    """One user's history: the neuron's activation and its downstream neurons' at every video and at the end of the prompt."""
    names, spike = list(s["acts"]), {i: k + 1 for k, i in enumerate(s["spikes"])}
    n = len(s["acts"][x])
    row = lambda y: y if y == x else f"{y}, downstream"  # noqa: E731
    tail = n + max(3, n // 40)  # where the end of the prompt stands, apart from the last video
    d = pd.DataFrame([dict(row=row(y), video=i + 1, act=round(a, 4), at="video", spike=spike.get(i), caption=r.caption(s["pids"][i]) if y == x else None)
                      for y in names for i, a in enumerate(s["acts"][y]) if a is not None]
                     + [dict(row=row(y), video=tail, act=round(s["end"][y], 4), at="end", spike=None, caption=None) for y in names])
    colour = alt.condition(alt.datum.act >= 0, alt.value(POS), alt.value(NEG))
    xs = alt.X("video:Q", title="Video of the history, oldest first, then the end of the prompt", scale=alt.Scale(domain=[0, tail + 1], nice=False))
    lines = alt.Chart().transform_filter(alt.datum.at == "video").mark_rule(strokeWidth=1.5).encode(
        x=xs, y=alt.Y("act:Q", title=None), y2=alt.datum(0), color=colour,
        tooltip=[alt.Tooltip("row:N", title="neuron"), "video:Q", alt.Tooltip("act:Q", title="activation"), alt.Tooltip("spike:Q", title="number"), "caption:N"])
    end = alt.Chart().transform_filter(alt.datum.at == "end").mark_point(filled=True, size=40, shape="diamond").encode(
        x=xs, y="act:Q", color=colour, tooltip=[alt.Tooltip("row:N", title="neuron"), alt.Tooltip("act:Q", title="at the end of the prompt")])
    marks = alt.Chart().transform_filter(alt.datum.spike != None).mark_text(dy=-8, fontSize=11, color=INK).encode(x=xs, y="act:Q", text="spike:Q")  # noqa: E711, a Vega expression
    return (alt.layer(lines, end, marks, data=values(d)).properties(width=1000, height=80)
            .facet(row=alt.Row("row:N", sort=[row(y) for y in names], title=None, header=alt.Header(labelAngle=0, labelAlign="left", labelLimit=320)))
            .resolve_scale(y="independent").configure_header(labelFontSize=12))


def codes(u, reel):
    """The 8,192 first codes where t-SNE of the model's input embedding puts them, by the neuron's mean at their videos."""
    m = np.array([np.nan if v is None else v for v in u["codes"]], dtype=float)
    q = float(np.nanpercentile(np.abs(m), 99))
    xy, best = np.round(np.array(reel["map"]), 2), {b["a"] for b in u["best"]}
    d = pd.DataFrame(dict(code=np.arange(len(m)), x=xy[:, 0], y=xy[:, 1], mean=np.round(m, 4), videos=reel["code_n"], best=[i in best for i in range(len(m))]))
    axis = dict(axis=None, scale=alt.Scale(zero=False))
    tip = [alt.Tooltip("code:Q", title="first code"), alt.Tooltip("mean:Q", title="mean activation"), "videos:Q"]
    unseen = alt.Chart().transform_filter("datum.mean === null").mark_circle(size=6, color="#9a9a96", opacity=0.35).encode(x=alt.X("x:Q", **axis), y=alt.Y("y:Q", **axis))
    seen = alt.Chart().transform_filter("datum.mean !== null").mark_circle(size=9, opacity=0.9).encode(
        x=alt.X("x:Q", **axis), y=alt.Y("y:Q", **axis), order="mean:Q", color=alt.Color("mean:Q", title="Mean activation", scale=alt.Scale(scheme="blueorange", domain=[-q, q], clamp=True)), tooltip=tip)
    ring = alt.Chart().transform_filter("datum.best").mark_point(size=120, color=INK, strokeWidth=1.5).encode(x=alt.X("x:Q", **axis), y=alt.Y("y:Q", **axis), tooltip=tip)
    return alt.layer(unseen, seen, ring, data=values(d)).properties(width=620, height=620)
