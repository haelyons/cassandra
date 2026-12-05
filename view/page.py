"""What both pages are made of, as gauntlet's pages are (haelyons/gauntlet, gauntlet/view.py): plain sentences for
headings, Vega-Lite charts drawn by vega-embed from Altair's specs, tables, and the system's light or dark theme until
a reader picks one."""

import math
import uuid
from html import escape

import altair as alt
import pandas as pd

VEGA, VEGA_EMBED = "6.4.0", "7.3.0"  # vega-lite's version is altair's
# Colours by theme: the page follows the system's light or dark mode unless its button picks one.
LIGHT = "color-scheme: light; --bg: #fff; --fg: #1d1d1f; --muted: #5f6368; --line: #dadce0; --link: #1a5fb4; --code: #f6f8fa;"
DARK = "color-scheme: dark; --bg: #17181a; --fg: #e8eaed; --muted: #9aa0a6; --line: #3c4043; --link: #8ab4f8; --code: #202124;"
CSS = f"""
:root {{ {LIGHT} }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ {DARK} }} }}
:root[data-theme="dark"] {{ {DARK} }}
body {{ font: 15px/1.5 system-ui, sans-serif; color: var(--fg); background: var(--bg); margin: 0 auto; max-width: 1280px; padding: 24px 16px; }}
h1 {{ font-size: 22px; margin: 0 0 8px; padding-right: 120px; }}
h2 {{ font-size: 17px; margin: 44px 0 12px; }}
h2 + h2 {{ margin-top: 12px; }}
p {{ max-width: 960px; }}
a {{ color: var(--link); }}
table {{ border-collapse: collapse; font-size: 13px; margin: 8px 0; display: block; max-width: 100%; overflow-x: auto; }}
th, td {{ border-bottom: 1px solid var(--line); padding: 4px 10px; text-align: left; vertical-align: top; }}
th {{ color: var(--muted); font-weight: 600; }}
pre {{ background: var(--code); padding: 12px; white-space: pre-wrap; font-size: 13px; max-width: 960px; }}
.vega-embed {{ max-width: 100%; overflow-x: auto; }}
#theme {{ position: fixed; top: 12px; right: 16px; font: 13px system-ui, sans-serif; padding: 4px 10px; border: 1px solid var(--line);
  border-radius: 6px; background: var(--bg); color: var(--fg); cursor: pointer; }}
"""
# Charts are drawn once the page has loaded, and again when the theme changes: Vega's own dark theme,
# on the page's background, with INK, where a chart names a colour for plain text or marks, the
# theme's text colour. A remembered choice is read in a try, since a browser can refuse storage.
INK = "#010203"
SCRIPT = f"""
try {{ const t = localStorage.getItem("theme"); if (t) document.documentElement.dataset.theme = t; }} catch (e) {{}}
const charts = [];
const dark = () => (document.documentElement.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light")) === "dark";
function draw() {{
  const ink = dark() ? "#e8eaed" : "#1d1d1f";
  for (const [id, spec] of charts) vegaEmbed("#" + id, JSON.parse(JSON.stringify(spec).replaceAll("{INK}", ink)), {{actions: false, theme: dark() ? "dark" : undefined, tooltip: {{theme: dark() ? "dark" : "light"}}, config: {{background: "transparent"}}}});
  document.getElementById("theme").textContent = dark() ? "Light mode" : "Dark mode";
}}
function toggle() {{
  const t = dark() ? "light" : "dark";
  document.documentElement.dataset.theme = t;
  try {{ localStorage.setItem("theme", t); }} catch (e) {{}}
  draw();
}}
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {{ if (!document.documentElement.dataset.theme) draw(); }});
"""


def values(df: pd.DataFrame) -> alt.Data:
    """A frame's rows as a chart's inline data; a missing number is null, which JSON has and NaN is not."""
    rows = df.to_dict("records")
    return alt.Data(values=[{k: None if isinstance(v, float) and math.isnan(v) else v for k, v in r.items()} for r in rows])


def chart(c: alt.TopLevelMixin) -> str:
    div = "c" + uuid.uuid4().hex
    return f'<div id="{div}"></div><script>charts.push(["{div}", {c.to_json(indent=None)}]);</script>'


def table(head: list[str], rows: list[list[str]]) -> str:
    """Cells are HTML as given; the head is escaped."""
    th = "".join(f"<th>{escape(h)}</th>" for h in head)
    tr = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><tr>{th}</tr>{tr}</table>"


def h2(sentence: str) -> str:
    return f"<h2>{escape(sentence)}</h2>"


def page(title: str, body: list[str]) -> str:
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{escape(title)}</title>"
        f'<script src="https://cdn.jsdelivr.net/npm/vega@{VEGA}"></script>'
        f'<script src="https://cdn.jsdelivr.net/npm/vega-lite@{alt.VEGALITE_VERSION}"></script>'
        f'<script src="https://cdn.jsdelivr.net/npm/vega-embed@{VEGA_EMBED}"></script>'
        f"<style>{CSS}</style><script>{SCRIPT}</script></head>"
        f'<body><button id="theme" onclick="toggle()">Dark mode</button>{"".join(body)}<script>draw();</script></body></html>'
    )
