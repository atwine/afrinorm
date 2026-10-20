"""Render PAPER_DRAFT.md as a journal-style HTML reading copy, with every paragraph that
changed since a baseline version highlighted, so the author can follow edits as they land.

    python scripts/render_paper_html.py                     # baseline: last paper commit before today
    python scripts/render_paper_html.py --since 2026-10-19  # baseline: last commit before that date
    python scripts/render_paper_html.py --out path.html

Writes build/paper.html by default (build/ is gitignored). The page loads its fonts from
Google Fonts and needs nothing else.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import html
import re
import subprocess
import unicodedata
from pathlib import Path

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parent.parent
DRAFT = "PAPER_DRAFT.md"
MD = MarkdownIt("commonmark", {"html": True}).enable("table")

LATEX = [(r"\pm", "±"), (r"\times", "×"), (r"\approx", "≈"), (r"\to", "→"), (r"\rho", "ρ"),
         ("{,}", ","), (r"\text{DER}", "DER")]


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True,
                          encoding="utf-8", check=True).stdout


def baseline_text(since: str) -> tuple[str, str]:
    commit = git("log", "-1", f"--before={since} 00:00", "--format=%H", "--", DRAFT).strip()
    return (git("show", f"{commit}:{DRAFT}") if commit else ""), commit[:7]


def blocks(text: str) -> list[str]:
    """Blank-line separated blocks, keeping fenced code blocks whole."""
    out, current, fenced = [], [], False
    for line in text.splitlines():
        if line.startswith("```"):
            fenced = not fenced
        if not line.strip() and not fenced:
            if current:
                out.append("\n".join(current))
                current = []
            continue
        current.append(line)
    if current:
        out.append("\n".join(current))
    return out


def key(block: str) -> str:
    return " ".join(block.split())


def math(text: str) -> str:
    def convert(match: re.Match) -> str:
        body = match.group(1)
        for latex, symbol in LATEX:
            body = body.replace(latex, symbol)
        body = re.sub(r"\^\{([^}]*)\}", r"<sup>\1</sup>", body)
        return re.sub(r"\s+", " ", body).strip()
    return re.sub(r"\$([^$\n]+)\$", convert, text)


ACCENTS = {"`": "\u0300", "'": "\u0301", "^": "\u0302", '"': "\u0308", "~": "\u0303",
           "=": "\u0304", "v": "\u030c", "c": "\u0327", ".": "\u0307"}


def latex_text(value: str) -> str:
    r"""Turn BibTeX accents ({\'a}, {\=a}, {\v c}) into Unicode and drop protective braces."""
    def accent(match: re.Match) -> str:
        return unicodedata.normalize("NFC", match.group(2) + ACCENTS[match.group(1)])
    value = re.sub(r"\\([`'^\"~=.]|[vc](?=\s|\{))\s*\{?([A-Za-z])\}?", accent, value)
    return value.replace("{", "").replace("}", "")


def bib_entries(code: str) -> list[dict]:
    entries = []
    for match in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", code, flags=re.DOTALL):
        fields = {name.lower(): latex_text(" ".join(value.split()))
                  for name, value in re.findall(r"(\w+)\s*=\s*\{(.*?)\},?\s*$", match.group(3), flags=re.MULTILINE)}
        entries.append(fields | {"_key": match.group(2).strip()})
    return entries


def bib_html(code: str) -> str:
    items = []
    for e in bib_entries(code):
        authors = e.get("author", "").replace(" and ", "; ")
        venue = e.get("journal") or e.get("booktitle") or e.get("howpublished") or e.get("publisher", "")
        extra = ", ".join(x for x in (e.get("volume"), e.get("pages")) if x)
        doi = e.get("doi")
        link = f' <a href="https://doi.org/{html.escape(doi)}">doi:{html.escape(doi)}</a>' if doi else ""
        items.append(
            f'<li id="ref-{html.escape(e["_key"])}"><span class="ref-authors">{html.escape(authors)}</span> '
            f'({html.escape(e.get("year", "n.d."))}). <span class="ref-title">{html.escape(e.get("title", ""))}</span>. '
            f'<em>{html.escape(venue)}</em>{", " + html.escape(extra) if extra else ""}.{link}</li>')
    return '<ol class="refs">' + "".join(items) + "</ol>"


def slug(text: str) -> str:
    text = re.sub(r"<[^>]+>", "", text)
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60]


def figure_html(block: str) -> str:
    """A figure block is an image line followed by its bold caption line. The image is inlined
    as a data URI so the page stays a single self-contained file."""
    image, _, caption = block.partition("\n")
    match = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", image)
    alt, path = match.group(1), match.group(2)
    # The page is published, so only figure PNGs may be inlined, never another local file.
    figure = (ROOT / path).resolve()
    if figure.parent != (ROOT / "paper_figures").resolve() or figure.suffix != ".png":
        raise ValueError(f"figure path must be a PNG in paper_figures/: {path}")
    data = base64.b64encode(figure.read_bytes()).decode("ascii")
    return (f'<figure><div class="fig-frame"><img src="data:image/png;base64,{data}" '
            f'alt="{html.escape(alt)}" loading="lazy"></div>'
            f'<figcaption>{MD.renderInline(math(caption.strip()))}</figcaption></figure>')


def render_block(block: str) -> str:
    if block.startswith("```bibtex"):
        return bib_html(block)
    if block.startswith("!["):
        return figure_html(block)
    if block.startswith("> **[FIGURE PLACEHOLDER"):
        inner = MD.render(math("\n".join(line[2:] if line.startswith("> ") else line.lstrip(">")
                                         for line in block.splitlines())))
        return f'<aside class="fig-placeholder"><div class="fig-tag">Figure to be generated</div>{inner}</aside>'
    rendered = MD.render(math(block))
    if block.lstrip().startswith("|"):
        rendered = f'<div class="table-wrap">{rendered}</div>'
    return rendered


def build(since: str) -> str:
    text = (ROOT / DRAFT).read_text(encoding="utf-8")
    base, base_commit = baseline_text(since)
    base_keys = {key(b) for b in blocks(base)}
    head = git("log", "-1", "--format=%h", "--", DRAFT).strip()
    dirty = bool(git("status", "--porcelain", "--", DRAFT).strip())

    title = "AfriNorm draft"
    body, toc, changed_total = [], [], 0
    section = None
    for block in blocks(text):
        if block.startswith("**Title:**"):
            title = block.replace("**Title:**", "").strip()
            continue
        if block.startswith("# ") and not block.startswith("## "):
            continue
        changed = key(block) not in base_keys
        rendered = render_block(block)
        heading = re.match(r"^(#{2,3}) (.+)$", block)
        if heading:
            level, label = len(heading.group(1)), heading.group(2).strip()
            anchor = slug(label)
            rendered = f'<h{level} id="{anchor}">{html.escape(label)}</h{level}>'
            entry = {"level": level, "label": label, "anchor": anchor, "changed": 0}
            toc.append(entry)
            section = entry
            changed = False  # a renamed heading is shown by its section's count
        if changed:
            changed_total += 1
            if section:
                section["changed"] += 1
            rendered = f'<div class="changed" title="Changed since {base_commit}">{rendered}</div>'
        body.append(rendered)

    toc_html = "".join(
        f'<li class="lvl{e["level"]}"><a href="#{e["anchor"]}">{html.escape(e["label"])}</a>'
        + (f'<span class="badge" title="Changed paragraphs">{e["changed"]}</span>' if e["changed"] else "")
        + "</li>" for e in toc)
    stamp = dt.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M")
    version = f"{head}{' + uncommitted edits' if dirty else ''}"
    return TEMPLATE.format(title=html.escape(title), toc=toc_html, body="\n".join(body), stamp=stamp,
                           version=version, base=base_commit or "none", changed=changed_total)


TEMPLATE = """<meta charset="utf-8">
<title>AfriNorm Paper Draft</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Noto+Serif:ital,wght@0,400;0,600;0,700;1,400&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
/* Layout: a reading column of about 68 characters, with a sticky section list beside it on wide
   screens; changed paragraphs carry a highlighter wash and a margin rule. */
:root {{
  --paper: #fbfbf8; --ink: #1d232b; --muted: #5b6573; --rule: #d9dde2; --panel: #f0f2f4;
  --accent: #1f5f8b; --mark: #fff2b3; --mark-edge: #d8a400; --placeholder: #eef3f8;
  --serif: "Noto Serif", "Charis SIL", Georgia, "Times New Roman", serif;
  --sans: "IBM Plex Sans", "Segoe UI", system-ui, sans-serif;
  --mono: "IBM Plex Mono", Consolas, "SFMono-Regular", monospace;
}}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{
  --paper: #15191e; --ink: #e3e7ec; --muted: #9aa4b1; --rule: #2e353e; --panel: #1d232a;
  --accent: #7fb6dd; --mark: #3b3313; --mark-edge: #c9a227; --placeholder: #1b2733; color-scheme: dark; }} }}
:root[data-theme="dark"] {{
  --paper: #15191e; --ink: #e3e7ec; --muted: #9aa4b1; --rule: #2e353e; --panel: #1d232a;
  --accent: #7fb6dd; --mark: #3b3313; --mark-edge: #c9a227; --placeholder: #1b2733; color-scheme: dark; }}
body {{ background: var(--paper); color: var(--ink); font: 400 1.0625rem/1.65 var(--serif);
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); }}
.topbar {{ position: sticky; top: env(safe-area-inset-top, 0px); z-index: 2; background: var(--paper);
  border-bottom: 1px solid var(--rule); font: 500 0.8125rem/1.4 var(--sans); color: var(--muted);
  display: flex; flex-wrap: wrap; gap: 0.5rem 1.25rem; align-items: center; padding-block: 0.6rem; }}
.topbar strong {{ color: var(--ink); font-weight: 600; letter-spacing: 0.02em; }}
.topbar label {{ display: inline-flex; gap: 0.4rem; align-items: center; cursor: pointer; margin-left: auto; }}
.legend {{ display: inline-flex; align-items: center; gap: 0.4rem; }}
.legend i {{ display: inline-block; width: 0.9rem; height: 0.9rem; background: var(--mark); border-left: 3px solid var(--mark-edge); }}
.shell {{ display: grid; grid-template-columns: minmax(0, 15rem) minmax(0, 44rem); gap: 3rem; justify-content: center; padding-block: 2rem 4rem; }}
nav {{ position: sticky; top: 4rem; align-self: start; max-height: calc(100vh - 5rem); overflow-y: auto; font: 400 0.8125rem/1.45 var(--sans); }}
nav h2 {{ font: 600 0.7rem/1 var(--sans); letter-spacing: 0.12em; text-transform: uppercase; color: var(--muted); margin: 0 0 0.75rem; }}
nav ol {{ list-style: none; margin: 0; padding: 0; display: grid; gap: 0.35rem; }}
nav li {{ display: flex; gap: 0.5rem; align-items: baseline; justify-content: space-between; }}
nav li.lvl3 {{ padding-left: 0.9rem; }}
nav a {{ color: var(--ink); text-decoration: none; }}
nav a:hover, nav a:focus-visible {{ color: var(--accent); text-decoration: underline; }}
.badge {{ flex: none; font: 600 0.7rem/1 var(--sans); background: var(--mark); border: 1px solid var(--mark-edge); color: var(--ink); border-radius: 999px; padding: 0.15rem 0.45rem; }}
article {{ min-width: 0; }}
.masthead {{ border-bottom: 2px solid var(--ink); padding-bottom: 1.25rem; margin-bottom: 1.5rem; }}
.journal {{ font: 600 0.75rem/1 var(--sans); letter-spacing: 0.14em; text-transform: uppercase; color: var(--accent); }}
.masthead h1 {{ font: 700 2rem/1.2 var(--serif); margin: 0.6rem 0 0; text-wrap: balance; }}
h2 {{ font: 600 1.35rem/1.3 var(--serif); margin: 2.5rem 0 0.75rem; text-wrap: balance; scroll-margin-top: 4rem; }}
h3 {{ font: 600 1.075rem/1.35 var(--sans); margin: 1.75rem 0 0.5rem; text-wrap: balance; scroll-margin-top: 4rem; }}
p {{ margin: 0 0 1rem; hyphens: auto; }}
a {{ color: var(--accent); }}
code {{ font: 400 0.88em/1 var(--mono); background: var(--panel); padding: 0.05em 0.3em; border-radius: 3px; }}
pre {{ background: var(--panel); padding: 0.9rem 1rem; overflow-x: auto; border-radius: 4px; font: 400 0.82rem/1.5 var(--mono); }}
pre code {{ background: none; padding: 0; }}
blockquote {{ margin: 0 0 1rem; padding-left: 1rem; border-left: 3px solid var(--rule); color: var(--muted); }}
hr {{ border: 0; border-top: 1px solid var(--rule); margin: 2rem 0; }}
.table-wrap {{ overflow-x: auto; margin: 0 0 1.25rem; }}
table {{ border-collapse: collapse; width: 100%; font: 400 0.85rem/1.45 var(--sans); font-variant-numeric: tabular-nums; }}
th, td {{ padding: 0.4rem 0.6rem; border-bottom: 1px solid var(--rule); vertical-align: top; }}
thead th {{ border-bottom: 1.5px solid var(--ink); font-weight: 600; }}
tbody tr:last-child td {{ border-bottom: 1.5px solid var(--ink); }}
p > strong:only-child {{ display: block; font: 500 0.875rem/1.45 var(--sans); }}
.changed {{ background: var(--mark); box-shadow: -10px 0 0 var(--mark); border-left: 3px solid var(--mark-edge); margin-left: -13px; padding: 0.35rem 0 0.05rem 10px; }}
body.hide-changes .changed {{ background: none; box-shadow: none; border-left-color: transparent; }}
.fig-placeholder {{ border: 1.5px dashed var(--accent); background: var(--placeholder); border-radius: 6px; padding: 1rem 1.1rem 0.25rem; margin: 0 0 1.25rem; font: 400 0.875rem/1.5 var(--sans); }}
.fig-placeholder p {{ hyphens: manual; }}
figure {{ margin: 0.5rem 0 1.5rem; }}
.fig-frame {{ background: #ffffff; border: 1px solid var(--rule); border-radius: 4px; padding: 0.75rem; overflow-x: auto; }}
.fig-frame img {{ display: block; width: 100%; max-width: 100%; height: auto; min-width: 520px; }}
figcaption {{ font: 400 0.875rem/1.45 var(--sans); margin-top: 0.6rem; }}
figcaption strong {{ font-weight: 500; }}
.fig-tag {{ font: 600 0.7rem/1 var(--sans); letter-spacing: 0.12em; text-transform: uppercase; color: var(--accent); margin-bottom: 0.6rem; }}
.refs {{ font-size: 0.9rem; padding-left: 1.4rem; display: grid; gap: 0.45rem; }}
.ref-title {{ font-style: italic; }}
:focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; }}
@media (max-width: 900px) {{
  .shell {{ grid-template-columns: minmax(0, 1fr); gap: 1.5rem; }}
  nav {{ position: static; max-height: none; border-bottom: 1px solid var(--rule); padding-bottom: 1rem; }}
  .masthead h1 {{ font-size: 1.6rem; }}
}}
@media (prefers-reduced-motion: no-preference) {{ html {{ scroll-behavior: smooth; }} }}
</style>
<div class="topbar">
  <strong>AfriNorm · working draft</strong>
  <span>Built {stamp} from {version}</span>
  <span class="legend"><i></i>{changed} paragraphs changed since {base}</span>
  <label for="toggle-changes"><input type="checkbox" id="toggle-changes" checked> Show changes</label>
</div>
<div class="shell">
  <nav aria-label="Sections"><h2>Sections</h2><ol>{toc}</ol></nav>
  <article>
    <header class="masthead"><div class="journal">Draft for Language Resources and Evaluation</div><h1>{title}</h1></header>
    {body}
  </article>
</div>
<script>
(function () {{
  var box = document.getElementById("toggle-changes");
  var stored = null;
  try {{ stored = localStorage.getItem("afrinorm-show-changes"); }} catch (e) {{}}
  if (stored === "0") {{ box.checked = false; document.body.classList.add("hide-changes"); }}
  box.addEventListener("change", function () {{
    document.body.classList.toggle("hide-changes", !box.checked);
    try {{ localStorage.setItem("afrinorm-show-changes", box.checked ? "1" : "0"); }} catch (e) {{}}
  }});
}})();
</script>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--since", default=dt.datetime.now().astimezone().date().isoformat(),
                        help="Highlight changes against the last commit before this date (default: today).")
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "paper.html")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(build(args.since), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
