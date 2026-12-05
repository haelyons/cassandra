"""The reels pages view/build.py writes: reels.html, each chosen neuron with its reader's label, and a page for each, with
its reels, those seen in 3 or more histories and its other pole, its activation at videos and at the end of histories,
a scroll on each pole with its readers, where its first codes sit among the 8192, and its readers; from a run of s_reel,
its glosses (s_gloss) and the neurons' labels (s_labels), all as the HF dataset holds them."""

import json
from html import escape

import altair as alt
import numpy as np
import pandas as pd

from cassandra import data, units
from view.page import INK, chart, h2, page, table, values

POS, NEG = "#f58518", "#4c78a8"  # a neuron's activation above 0, and below


def name_of(l, k):
    return f"L{l}.{k}"


def href(name):
    return f"reels-{name.replace('.', '-')}.html"


def num(x):
    return f"{x:+.3f}"


def write(out, runs, doc):
    """Writes reels.html and a page for each chosen neuron to `out`, from the runs of s_reel, s_gloss and s_labels in
    `runs`; `doc` gives a script's docstring."""
    reel = json.load(open(data.fetch("s_reel", runs["s_reel"], "reel.json")))
    en = json.load(open(data.fetch("s_gloss", runs["s_gloss"], "gloss.json")))
    zh = reel["captions"]
    n = pd.read_csv(data.fetch("s_labels", runs["s_labels"], "neurons.csv")).set_index("neuron")
    r = pd.read_csv(data.fetch("s_labels", runs["s_labels"], "readers.csv")).set_index("reader")
    # Plain text, which a table escapes and a chart's tooltip shows as it is; a video with no caption has nothing to gloss.
    gloss = lambda p: en[str(p)] if zh[str(p)] else "RecIF gives this video no caption."
    caption = lambda p: zh[str(p)]
    mine = lambda name: [x for x, v in reel["units"].items() if v["reads"] and v["reads"][0] == name]
    said = lambda x: "at the end" if r.loc[x, "scope"] == "end" else "over the history"
    chosen = sorted((name_of(l, k) for l, k in units.CHOSEN), key=lambda x: -n.loc[x, "fires_for_held_b"])
    foot = [h2(f"These pages draw run {runs['s_reel']} of scripts/s_reel.py, run {runs['s_gloss']} of scripts/s_gloss.py and run {runs['s_labels']} of scripts/s_labels.py."),
            h2("Captions are RecIF's (OpenOneRec-RecIF, pid2caption); the English glosses are Claude's.")]
    for s in ("s_reel", "s_gloss"):
        foot += [h2(f"What scripts/{s}.py asks, and how it is run, from its docstring."), f"<pre>{escape(doc(s))}</pre>"]

    rows = [[f'<a href="{href(x)}">{x}</a>', escape(n.loc[x, "fires_for"]), f"{n.loc[x, 'fires_for_held_a']:.2f} → {n.loc[x, 'fires_for_held_b']:.2f}",
             f"{reel['units'][x]['own']:.2f}", escape(n.loc[x, "chosen_for"]), ", ".join(f"{y} ({said(y)})" for y in mine(x)) or "–"] for x in chosen]
    with open(f"{out}/reels.html", "w") as f:
        f.write(page("Neuron reels · cassandra", [
            '<p><a href="index.html">All results</a></p>',
            "<h1>Each neuron chosen for what it holds of users is shown through the videos it fires at most; open one for its reels.</h1>",
            h2(f"Each row is one of the {len(chosen)} chosen neurons, with the label a reader that knew nothing of it gave it, and how well that label predicted it on videos the reader had not seen."),
            table(["Neuron", "Its reader's label", "Balanced accuracy, before → after feedback", "Its variance at a video that is the video's own", "Chosen for, among trained users at the end",
                   "Later neurons that read it"], rows),
            h2("Balanced accuracy is 0.5 at chance. Chosen for is the label of the users it tells apart, with its AUC − 0.5 or Spearman's ρ; the own share is over videos seen in 3 or more of the 1,200 histories."),
            *foot]))

    for x in chosen:
        u = reel["units"][x]
        body = ['<p><a href="reels.html">All neurons</a> · <a href="index.html">All results</a></p>',
                f"<h1>{x} fires for what a reader that knew nothing of it called “{escape(n.loc[x, 'fires_for'])}”; on unseen videos that label scored "
                f"{n.loc[x, 'fires_for_held_a']:.2f} before feedback and {n.loc[x, 'fires_for_held_b']:.2f} after, where chance is 0.5.</h1>",
                *shelves(u, gloss, caption), *histogram(x, u), *scroll(x, "pos", reel["scrolls"][x]["pos"], said, gloss, caption),
                *scroll(x, "neg", reel["scrolls"][x]["neg"], said, gloss, caption), *codes(x, u, reel, gloss, caption), *readers(x, mine(x), reel, r, said, gloss), *foot]
        with open(f"{out}/{href(x)}", "w") as f:
            f.write(page(f"{x} · cassandra", body))


def shelves(u, gloss, caption):
    """Its reels, those seen in 3 or more histories and its other pole, as tables, and each video's activation in each of its histories."""
    shelf = lambda vs: table(["", "Mean activation", "Histories", "Codes", "What it shows, in English", "RecIF's caption"],
                             [[str(i + 1), num(v["mean"]), str(v["n"]), "<code>" + " ".join(map(str, v["code"])) + "</code>", escape(gloss(v["pid"])), escape(caption(v["pid"]))] for i, v in enumerate(vs)])
    ticks = pd.DataFrame([dict(video=f"{part} {i + 1}", act=round(a, 4), gloss=g) for part, vs in (("reel", u["reels"]), ("seen in 3+", u["repeated"]), ("other pole", u["opposite"]))
                          for i, v in enumerate(vs) for g in [gloss(v["pid"])] for a in v["acts"]])
    strip = alt.Chart(values(ticks)).mark_tick(thickness=2, opacity=0.7).encode(
        x=alt.X("act:Q", title="Activation at the video's last token, in one history"), y=alt.Y("video:N", sort=list(dict.fromkeys(ticks.video)), title=None),
        color=alt.condition(alt.datum.act >= 0, alt.value(POS), alt.value(NEG)), tooltip=["video:N", "act:Q", "gloss:N"])
    return [h2(f"Each row is one of the {len(u['reels'])} videos with the highest mean activation at their last token over the histories they are in."), shelf(u["reels"]),
            h2(f"Each row is one of the {len(u['repeated'])} videos with the highest mean activation among those in 3 or more of the 1,200 histories."), shelf(u["repeated"]),
            h2(f"Each row is one of the {len(u['opposite'])} videos with the lowest mean activation: its other pole."), shelf(u["opposite"]),
            h2("Each tick is one of these videos' activation in one history it is in: ticks close together are a video that moves the neuron alike wherever it is watched."),
            chart((alt.Chart(values(pd.DataFrame({"at": [0]}))).mark_rule(color=INK, opacity=0.45, strokeDash=[4, 3]).encode(x="at:Q") + strip)
                  .properties(width=640, height=alt.Step(16))),
            h2(f"Of its variance at videos seen in 3 or more histories, a share of {u['own']:.2f} is the video's own; the rest varies from one history to another for the same video.")]



def histogram(x, u):
    e, c = u["videos"]["edges"], u["videos"]["counts"]
    bins = pd.DataFrame(dict(start=e[:-1], end=e[1:], videos=c))
    bars = alt.Chart(values(bins[bins.videos > 0].round(4))).mark_bar(color="#4c78a8", opacity=0.85).encode(
        x=alt.X("start:Q", title=None), x2="end:Q", y=alt.Y("videos:Q", scale=alt.Scale(type="symlog"), title="Videos, symmetric log scale"), y2=alt.datum(0),
        tooltip=["start:Q", "end:Q", "videos:Q"]).properties(width=720, height=200)
    ends = alt.Chart(values(pd.DataFrame({"end": np.round(u["end"], 4)}))).mark_tick(color="#f58518", opacity=0.35).encode(
        x=alt.X("end:Q", title="Activation"), tooltip=alt.Tooltip("end:Q", title="at the end")).properties(width=720, height=24)
    return [h2(f"Each bar counts the videos of the 1,200 histories by {x}'s activation at them; each tick below is its activation at the end of one history, where the next video is predicted."),
            chart(alt.vconcat(bars, ends, spacing=4).resolve_scale(x="shared"))]


def scroll(x, pole, s, said, gloss, caption):
    """One user's history, the neuron's activation and its readers' at every video and at the end."""
    names = list(s["acts"])
    N = len(s["acts"][x])
    spike = {i: k + 1 for k, i in enumerate(s["spikes"])}
    row = lambda y: y if y == x else f"{y}, reads it {said(y)}"
    tail = N + max(3, N // 40)  # where the end stands, apart from the last video
    d = pd.DataFrame([dict(row=row(y), video=i + 1, act=round(a, 4), at="video", spike=spike.get(i), caption=caption(s["pids"][i]) if y == x else None)
                      for y in names for i, a in enumerate(s["acts"][y]) if a is not None]
                     + [dict(row=row(y), video=tail, act=round(s["end"][y], 4), at="end", spike=None, caption=None) for y in names])
    colour = alt.condition(alt.datum.act >= 0, alt.value(POS), alt.value(NEG))
    xs = alt.X("video:Q", title="Video of the history, oldest first; the point after the gap is the end", scale=alt.Scale(domain=[0, tail + 1], nice=False))
    lines = alt.Chart().transform_filter(alt.datum.at == "video").mark_rule(strokeWidth=1.5).encode(
        x=xs, y=alt.Y("act:Q", title=None), y2=alt.datum(0), color=colour, tooltip=["row:N", "video:Q", "act:Q", "spike:Q", "caption:N"])
    end = alt.Chart().transform_filter(alt.datum.at == "end").mark_point(filled=True, size=40, shape="diamond").encode(
        x=xs, y="act:Q", color=colour, tooltip=["row:N", alt.Tooltip("act:Q", title="at the end")])
    marks = alt.Chart().transform_filter(alt.datum.spike != None).mark_text(dy=-8, fontSize=11, color=INK).encode(x=xs, y="act:Q", text="spike:Q")  # noqa: E711, a Vega expression
    grid = (alt.layer(lines, end, marks, data=values(d)).properties(width=1000, height=80)
            .facet(row=alt.Row("row:N", sort=[row(y) for y in names], title=None, header=alt.Header(labelAngle=0, labelAlign="left", labelLimit=320)))
            .resolve_scale(y="independent").configure_header(labelFontSize=12))
    side, held = ("highest", "more") if pole == "pos" else ("lowest", "less"), "a held-out user's" if s["held_out"] else "a trained user's"
    spikes = table(["", "Video", "Activation", "What it shows, in English", "RecIF's caption"],
                   [[str(k + 1), str(i + 1), num(s["acts"][x][i]), escape(gloss(s["pids"][i])), escape(caption(s["pids"][i]))] for k, i in enumerate(s["spikes"])])
    return [h2(f"{'Where it fires' if pole == 'pos' else 'Its other pole'}: each line is {x}'s activation, or a reader's, at one video of {held} history, oldest first: "
               f"of the 1,200, the history that holds the most of its 200 {side[0]} activations at videos ({s['fired']} of its {N} videos at {num(s['threshold'])} or {side[1]})."),
            chart(grid),
            h2(f"Each reader is on its own scale. Each row below is a numbered video, one of the {len(s['spikes'])} furthest along the pole."),
            spikes]


def codes(x, u, reel, gloss, caption):
    """The 8192 first codes where t-SNE of the model's input embedding puts them, by the neuron's mean at their videos."""
    m = np.array([np.nan if v is None else v for v in u["codes"]], dtype=float)
    q = float(np.nanpercentile(np.abs(m), 99))
    xy = np.round(np.array(reel["map"]), 2)
    best = {b["a"] for b in u["best"]}
    d = pd.DataFrame(dict(code=np.arange(len(m)), x=xy[:, 0], y=xy[:, 1], mean=np.round(m, 4), videos=reel["code_n"], best=[i in best for i in range(len(m))]))
    axis = dict(axis=None, scale=alt.Scale(zero=False))
    unseen = alt.Chart().transform_filter("datum.mean === null").mark_circle(size=6, color="#9a9a96", opacity=0.35).encode(x=alt.X("x:Q", **axis), y=alt.Y("y:Q", **axis))
    seen = alt.Chart().transform_filter("datum.mean !== null").mark_circle(size=9, opacity=0.9).encode(
        x=alt.X("x:Q", **axis), y=alt.Y("y:Q", **axis), order="mean:Q",
        color=alt.Color("mean:Q", title="Mean activation", scale=alt.Scale(scheme="blueorange", domain=[-q, q], clamp=True)), tooltip=["code:Q", "mean:Q", "videos:Q"])
    ring = alt.Chart().transform_filter("datum.best").mark_point(size=120, color=INK, strokeWidth=1.5).encode(x=alt.X("x:Q", **axis), y=alt.Y("y:Q", **axis), tooltip=["code:Q", "mean:Q", "videos:Q"])
    best_rows = [[str(i + 1), f"<code>&lt;s_a_{b['a']}&gt;</code>", num(b["mean"]), str(b["n"]), escape(gloss(b["pid"])), escape(caption(b["pid"]))] for i, b in enumerate(u["best"])]
    return [h2(f"Each point is one of the 8,192 first codes, placed by t-SNE of the model's own input embedding of it, coloured by {x}'s mean activation at the recorded videos that carry it; "
               "grey codes were seen fewer than 5 times, and the ringed are the codes of the table below."),
            chart(alt.layer(unseen, seen, ring, data=values(d)).properties(width=620, height=620)),
            h2(f"A code's mean goes with the mean of its ten nearest codes in that embedding at Spearman's ρ = {u['near_rho']:.2f}."),
            h2(f"Each row is one of the {len(u['best'])} first codes with the highest mean activation at their videos, with one video that carries it."),
            table(["", "First code", "Mean activation", "Videos", "A video that carries it, in English", "RecIF's caption"], best_rows)]


def readers(x, ys, reel, r, said, gloss):
    if not ys:
        return [h2(f"No later neuron moved by {x} at the end was kept as its reader.")]
    rows = [[y, said(y), f"{r.loc[y, 'effect_sd']:+.3f}", escape(r.loc[y, "fires_for"]), f"{r.loc[y, 'fires_for_held_a']:.2f} → {r.loc[y, 'fires_for_held_b']:.2f}",
             f"{reel['units'][y]['own']:.2f}", "<br>".join(escape(gloss(v["pid"])) for v in reel["units"][y]["reels"][:4])] for y in ys]
    return [h2(f"Each row is a later neuron that reads {x} (s_reach): how much it moves at the end per unit of {x}, in its own standard deviations across users, its own reader's label and its first four reels."),
            table(["Reader", "Reads it", "Effect, sd", "Its reader's label", "Balanced accuracy, before → after", "Own share", "Its reels, in English"], rows)]
