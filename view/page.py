"""What every page is made of, as Styx's pages are (haelyons/styx, view/page.py): a page's headings, contents, figures and
captions, Altair's charts drawn by vega-embed, diagrams taken from other work with their credit, tables, and the system's light
or dark theme until a reader picks one."""

import html
import json
import math
import os
import re

import altair as alt
import pandas as pd

VEGA, VEGA_EMBED = "6.4.0", "7.3.0"  # vega-lite's version is altair's
INK = "#010203"  # the page's text colour, which the page's script puts in its place
PAGES = {}  # each page's file by its number, 0 the index and A.1 the first neuron: build() sets it
HEADINGS = {}  # each page's heading by its file, as write() leaves it: the site map names the pages by it
HOLDS = {}  # each page's sections by its file, (heading, anchor) each
FIGS = {}  # (page, figure) by a key a page cites it by: the index is written last, so it can cite any page
WRITTEN = {}  # each written page's parts by its number, which the index lifts figures from

HEAD = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{{title}}</title>
<script src="https://cdn.jsdelivr.net/npm/vega@{VEGA}"></script><script src="https://cdn.jsdelivr.net/npm/vega-lite@{alt.VEGALITE_VERSION}"></script><script src="https://cdn.jsdelivr.net/npm/vega-embed@{VEGA_EMBED}"></script>""" + """<style>
:root { color-scheme: light; --bg: #fff; --fg: #1d1d1f; --muted: #5f6368; --line: #dadce0; --link: #1a5fb4; --code: #f6f8fa; }
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) { color-scheme: dark; --bg: #17181a; --fg: #e8eaed; --muted: #9aa0a6; --line: #3c4043; --link: #8ab4f8; --code: #202124; } }
:root[data-theme="dark"] { color-scheme: dark; --bg: #17181a; --fg: #e8eaed; --muted: #9aa0a6; --line: #3c4043; --link: #8ab4f8; --code: #202124; }
body { font: 15px/1.5 system-ui, sans-serif; color: var(--fg); background: var(--bg); margin: 0 auto; max-width: 1280px; padding: 24px 16px; }
h1 { font-size: 22px; margin: 0 0 8px; padding-right: 120px; }
h2 { font-size: 21px; margin: 64px 0 4px; padding-top: 16px; border-top: 1px solid var(--line); }
h3 { font-size: 17px; margin: 40px 0 10px; }
a.ref { color: var(--muted); text-decoration: none; margin-right: 6px; }
p { max-width: 760px; }
p.nav { margin: 0 0 12px; font-size: 13px; max-width: none; }
a { color: var(--link); }
.wide { max-width: 100%; overflow-x: auto; }
table { border-collapse: collapse; font-size: 13px; margin: 8px 0; }
th, td { border-bottom: 1px solid var(--line); padding: 4px 10px; text-align: left; vertical-align: top; }
th { color: var(--muted); font-weight: 600; min-width: 4.5em; }
@media (max-width: 600px) { body { padding-top: 56px; } h1 { padding-right: 0; } .wide table { width: max-content; max-width: 1248px; } }
td.n, th.n { text-align: right; font-variant-numeric: tabular-nums; }
pre { background: var(--code); padding: 12px; white-space: pre-wrap; overflow-wrap: anywhere; font-size: 13px; max-width: 960px; }
p.note { color: var(--muted); font-size: 13px; margin: 4px 0; }
p.lead { font-size: 13px; font-style: italic; margin: 20px 0 2px; }
p.lead + p { margin-top: 0; }
nav { font-size: 14px; margin: 28px 0 0; }
nav b { display: block; margin-bottom: 4px; }
nav a { display: block; padding: 2px 0; text-decoration: none; }
nav a:hover { text-decoration: underline; }
img.diagram { display: block; box-sizing: border-box; width: 100%; background: #fff; padding: 12px; border: 1px solid var(--line); border-radius: 6px; }
.vega-embed { max-width: 100%; overflow-x: auto; }
#theme { position: fixed; top: 12px; right: 16px; font: 13px system-ui, sans-serif; padding: 4px 10px; border: 1px solid var(--line);
  border-radius: 6px; background: var(--bg); color: var(--fg); cursor: pointer; z-index: 1; }
</style><script>
try { const t = localStorage.getItem("theme"); if (t) document.documentElement.dataset.theme = t; } catch (e) {}
const charts = [];
const dark = () => (document.documentElement.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light")) === "dark";
function draw() {
  const ink = dark() ? "#e8eaed" : "#1d1d1f";
  for (const [id, spec] of charts) vegaEmbed("#" + id, JSON.parse(JSON.stringify(spec).replaceAll("#010203", ink)), {actions: false, theme: dark() ? "dark" : undefined, tooltip: {theme: dark() ? "dark" : "light"}, config: {background: "transparent"}});
  document.getElementById("theme").textContent = dark() ? "Light mode" : "Dark mode";
}
function toggle() {
  const t = dark() ? "light" : "dark";
  document.documentElement.dataset.theme = t;
  try { localStorage.setItem("theme", t); } catch (e) {}
  draw();
}
const MOVED = {};
function moved() {  // a link to a section that is now on another page
  const id = location.hash.slice(1);
  if (id && !document.getElementById(id) && MOVED[id]) location.replace(MOVED[id]);
}
addEventListener("load", moved);
addEventListener("hashchange", moved);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { if (!document.documentElement.dataset.theme) draw(); });
</script></head><body><button id="theme" onclick="toggle()">Dark mode</button>"""


class Page:
    def __init__(self, num):
        self.parts, self.n, self.num, self.figs, self.title, self.heading = [], 0, num, 0, "Cassandra", ""
        self.sections = []
        self.lifted, self.moved = set(), {}  # the keys of figures lifted from other pages, and where anchors this page once had went

    def add(self, s):
        self.parts.append(s)

    def nav(self):
        up = "" if isinstance(self.num, int) or self.num == "A.0" else f' | <a href="{PAGES[5]}">{HEADINGS[PAGES[5]]} (page 5)</a>'
        self.add(f'<p class="nav"><a href="index.html">Cassandra overview (page 0)</a>{up} | Page {self.num}</p>')

    def h1(self, text):
        self.title, self.heading = f"{text} | Cassandra", text
        self.add(f"<h1>{html.escape(text)}</h1>")

    def lead(self, *parts):
        """The small italic heading of one paragraph of a page's opening: what it is about, linked to the sections that show it."""
        self.para(*parts, cls="lead")

    def contents(self):
        """The page's sections, each a link, as write() finds them, so it can come before them."""
        self.add("\x03")

    def h2(self, text, anchor):
        self.sections.append((anchor, text))
        self.add(f'<h2 id="{anchor}">{html.escape(text)}</h2>')

    def h3(self, text):
        self.add(f"<h3>{html.escape(text)}</h3>")

    def fig(self, text, key=None):
        """A figure's heading, numbered page.figure, with an anchor to link to. A key lets a page cite it."""
        self.figs += 1
        ref = f"fig-{self.num}-{self.figs}"
        if key:
            FIGS[key] = (self.num, self.figs)
        self.add(f'<h3 id="{ref}"><a class="ref" href="#{ref}">Fig. {self.num}.{self.figs}</a> {html.escape(text)}</h3>')

    def lift(self, key):
        """The figure under `key` as its own page, already written, has it: its number, chart or diagram, caption and first paragraph of results, then a link to it there."""
        (n, i), self.lifted = FIGS[key], self.lifted | {key}
        parts, page = WRITTEN[n], PAGES[n]
        at = next(k for k, x in enumerate(parts) if x.startswith(f'<h3 id="fig-{n}-{i}"'))
        end = next(k for k, x in enumerate(parts[at + 1:], at + 1) if x.startswith("<p>"))
        for x in parts[at:end + 1]:
            if x.startswith('<div id="c'):
                self.n += 1
                x = re.sub(r'(<div id="|charts\.push\(\[")c\d+"', rf'\g<1>c{self.n}"', x)
            self.add(x.replace('href="#', f'href="{page}#'))
        self.note((f"Full results, {HEADINGS[page]} (page {n})", f"{page}#fig-{n}-{i}"))

    @staticmethod
    def inline(parts):
        """A part is text, or (text, href), a link; with no href, a code."""
        def one(x):
            if not isinstance(x, tuple):
                return html.escape(x)
            return f'<a href="{html.escape(x[1])}">{html.escape(x[0])}</a>' if x[1] else f"<code>{html.escape(x[0])}</code>"
        return "".join(map(one, parts))

    def para(self, *parts, cls=None):
        """A paragraph of parts, as inline() reads them."""
        inner = self.inline(parts)
        self.add(f'<p class="{cls}">{inner}</p>' if cls else f"<p>{inner}</p>")

    def say(self, text, cls=None):
        """A paragraph from text with its links as [words](target) and code in backticks. A target is an address, or the key of a
        figure, whose number then follows the words in brackets."""
        parts = []
        for m in re.finditer(r"\[([^\]]+)\]\(([^)]+)\)|`([^`]+)`|([^\[`]+)", text):
            if m[4]:
                parts.append(m[4])
            elif m[3]:
                parts.append((m[3], None))
            else:
                address = m[2].startswith("http") or ".html" in m[2] or "#" in m[2]
                parts += [(m[1], m[2])] if address else [(m[1], self.to(m[2])), *self.see(m[2])]
        (self.note if cls == "note" else self.para)(*parts, **({} if cls in (None, "note") else {"cls": cls}))

    def to(self, key):
        """A link to the figure under `key`; write() fills it in, so the figure may come later on this page or on a page written before."""
        return f"\x02{key}\x02"

    def see(self, *keys):
        """ (Fig. a, b): the numbers of the figures under `keys`, in brackets, each a link to its figure."""
        return [f" (Fig{'s' * (len(keys) > 1)}. ", *[x for i, k in enumerate(keys) for x in ([", "] if i else []) + [(f"\x01{k}\x01", self.to(k))]], ")"]

    def note(self, *parts):
        """The caption of the figure or table above it, small and grey; notes in a row are one caption."""
        if self.parts[-1].startswith('<p class="note">'):
            self.add(f"{self.parts.pop().removesuffix('</p>')} {self.inline(parts)}</p>")
        else:
            self.para(*parts, cls="note")

    @staticmethod
    def barred(pairs):
        """The parts of a line of links, (text, href) each, between bars."""
        return [x for i, pair in enumerate(pairs) for x in ([" | "] if i else []) + [pair]]

    def chart(self, c):
        """An Altair chart; the labels of its axes and legends are as wide as they need."""
        self.n += 1
        spec = json.dumps(c.to_dict(), separators=(",", ":"), allow_nan=False)
        self.add(f'<div id="c{self.n}"></div><script>charts.push(["c{self.n}", {spec}]);</script>')

    def diagram(self, d):
        """A diagram of view/sources.py, linked to where it is from, and its credit."""
        self.add(f'<a href="{html.escape(d.work.url)}"><img class="diagram" src="{d.file}" alt="{html.escape(d.alt)}" style="max-width: {d.width}px"></a>')
        self.note(*d.credit())

    def table(self, header, rows, numeric=()):
        """A cell is text, (text, href), or a list of parts, as inline() reads them; the columns named in `numeric` align right."""
        def td(i, v, tag="td"):
            cls = ' class="n"' if header[i] in numeric else ""
            return f"<{tag}{cls}>{self.inline(v if isinstance(v, list) else [v if isinstance(v, tuple) else str(v)])}</{tag}>"
        head = "".join(td(i, h, "th") for i, h in enumerate(header))
        body = "".join("<tr>" + "".join(td(i, v) for i, v in enumerate(r)) + "</tr>" for r in rows)
        self.add(f'<div class="wide"><table><tr>{head}</tr>{body}</table></div>')

    def pre(self, text):
        self.add(f"<pre>{html.escape(text)}</pre>")

    def write(self, out):
        def where(m):
            num, n = FIGS[m[1]]
            return f"{'' if num == self.num or m[1] in self.lifted else PAGES[num]}#fig-{num}-{n}"
        path = PAGES[self.num]
        HOLDS[path] = list(self.sections and [(text, anchor) for anchor, text in self.sections])
        toc = "<nav><b>Contents</b>" + "".join(f'<a href="#{anchor}">{html.escape(text)}</a>' for anchor, text in self.sections) + "</nav>"
        moved = f"<script>Object.assign(MOVED, {json.dumps(self.moved)});</script>" if self.moved else ""
        body = re.sub("\x02(\\w+)\x02", where, re.sub("\x01(\\w+)\x01", lambda m: "{}.{}".format(*FIGS[m[1]]), "".join(self.parts).replace("\x03", toc) + moved.replace("\\u0002", "\x02")))
        WRITTEN[self.num] = self.parts
        HEADINGS[path] = self.heading
        with open(os.path.join(out, path), "w") as f:
            f.write(HEAD.replace("{title}", html.escape(self.title)) + body + "<script>draw();</script></body></html>")


# ---- charts

def values(df: pd.DataFrame) -> alt.Data:
    """A frame's rows as a chart's inline data; a missing number is null, which JSON has and NaN is not."""
    rows = df.to_dict("records")
    return alt.Data(values=[{k: None if isinstance(v, float) and math.isnan(v) else v for k, v in r.items()} for r in rows])


def guide(axis, at):
    """Reference lines at the values `at`, in the theme's text colour."""
    return alt.Chart(values(pd.DataFrame({"at": at}))).mark_rule(color=INK, opacity=0.45, strokeDash=[4, 3]).encode(**{axis: "at:Q"})


def zero(axis):
    """A line at 0 in each panel of a faceted chart, whose layers share its data: one row per panel."""
    return alt.Chart().transform_aggregate(n="count()").mark_rule(color=INK, opacity=0.45, strokeDash=[4, 3]).encode(**{axis: alt.datum(0)})


# ---- words

def spelled(n):
    """A count as a sentence gives it: in words up to twenty."""
    return "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()[n] if 0 <= n <= 20 else f"{n:,}"


def portion(k, n):
    """A share as a sentence gives it, before "of the": in words, since the figure holds the number."""
    return "none" if not k else "all" if k == n else "few" if k / n < 0.2 else "some" if k / n < 0.4 else "about half" if k / n <= 0.6 else "most" if k / n < 0.9 else "nearly all"


def listed(vs, last="and"):
    """Words as a sentence lists them: a, b and c."""
    vs = list(vs)
    return f"{', '.join(vs[:-1])} {last} {vs[-1]}" if len(vs) > 1 else "".join(vs)


def signed(v, d=2):
    """A number with its sign, a minus as a minus sign."""
    return f"{v:+.{d}f}".replace("-", "−")
