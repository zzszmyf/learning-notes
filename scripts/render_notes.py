#!/usr/bin/env python3
"""Render papers/*.md into GitHub-like HTML for visual QA.

Usage:
    python3 scripts/render_notes.py papers/vq-vae.md
    python3 scripts/render_notes.py --all
    python3 scripts/render_notes.py --all --out-dir preview

Requires one of: markdown-it-py (preferred), python-markdown, pandoc.
    pip install markdown-it-py

Math stays as $...$ / $$...$$ and is typeset in the browser by MathJax 3
(loaded from CDN). Display math is wrapped in its own div so it never breaks
lists or paragraphs; inline math is protected before markdown parsing so
underscores inside formulas are not treated as emphasis.
"""
from __future__ import annotations

import argparse
import html
import os
import pathlib
import re
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAPERS_DIR = ROOT / "papers"
DEFAULT_OUT_DIR = ROOT / "preview"

FENCE_OPEN_RE = re.compile(r"^\s*(`{3,}|~{3,})")


class MathKeeper:
    def __init__(self) -> None:
        self.blocks: list[str] = []
        self.inlines: list[str] = []

    def store_block(self, tex: str) -> str:
        self.blocks.append(tex)
        return f"@@MATHBLOCK{len(self.blocks) - 1}@@"

    def store_inline(self, tex: str) -> str:
        self.inlines.append(tex)
        return f"@@MATHINLINE{len(self.inlines) - 1}@@"


def _is_fence_close(line: str, fence: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    ch = fence[0]
    n = len(fence)
    return stripped.startswith(ch * n) and stripped.strip(ch) == ""


def extract_display_math(md_text: str, keeper: MathKeeper) -> str:
    """Replace $$...$$ blocks with standalone tokens before markdown parsing."""
    lines = md_text.splitlines()
    out: list[str] = []
    i = 0
    in_fence = False
    fence = ""
    while i < len(lines):
        line = lines[i]
        m = FENCE_OPEN_RE.match(line)
        if m:
            if not in_fence:
                in_fence = True
                fence = m.group(1)
            elif _is_fence_close(line, fence):
                in_fence = False
            out.append(line)
            i += 1
            continue
        if not in_fence and line.strip() == "$$":
            j = i + 1
            block: list[str] = []
            while j < len(lines) and lines[j].strip() != "$$":
                block.append(lines[j])
                j += 1
            if j < len(lines):
                tex = "$$\n" + "\n".join(block) + "\n$$"
                if out and out[-1].strip():
                    out.append("")
                out.append(keeper.store_block(tex))
                out.append("")
                i = j + 1
                continue
        out.append(line)
        i += 1
    return "\n".join(out)


def _protect_line_math(line: str, keeper: MathKeeper) -> str:
    result: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if ch == "`":
            j = i
            while j < n and line[j] == "`":
                j += 1
            ticks = j - i
            end = line.find("`" * ticks, j)
            if end == -1:
                result.append(line[i:])
                break
            result.append(line[i : end + ticks])
            i = end + ticks
            continue
        if ch == "\\" and i + 1 < n:
            result.append(line[i : i + 2])
            i += 2
            continue
        if ch == "$":
            j = i + 1
            while j < n:
                if line[j] == "\\":
                    j += 2
                    continue
                if line[j] == "$":
                    break
                j += 1
            if j < n and j > i + 1:
                result.append(keeper.store_inline(line[i : j + 1]))
                i = j + 1
                continue
            result.append(ch)
            i += 1
            continue
        result.append(ch)
        i += 1
    return "".join(result)


def protect_inline_math(md_text: str, keeper: MathKeeper) -> str:
    lines = md_text.splitlines()
    out: list[str] = []
    in_fence = False
    fence = ""
    for line in lines:
        m = FENCE_OPEN_RE.match(line)
        if m:
            if not in_fence:
                in_fence = True
                fence = m.group(1)
            elif _is_fence_close(line, fence):
                in_fence = False
            out.append(line)
            continue
        if in_fence:
            out.append(line)
            continue
        out.append(_protect_line_math(line, keeper))
    return "\n".join(out)


def restore_math(rendered: str, keeper: MathKeeper) -> str:
    def repl_block(match: re.Match[str]) -> str:
        tex = keeper.blocks[int(match.group(1))]
        return f'<div class="math-block">{html.escape(tex)}</div>'

    rendered = re.sub(r"<p>\s*@@MATHBLOCK(\d+)@@\s*</p>", repl_block, rendered)
    rendered = re.sub(r"@@MATHBLOCK(\d+)@@", repl_block, rendered)

    def repl_inline(match: re.Match[str]) -> str:
        tex = keeper.inlines[int(match.group(1))]
        return f'<span class="math-inline">{html.escape(tex)}</span>'

    return re.sub(r"@@MATHINLINE(\d+)@@", repl_inline, rendered)


def render_markdown(md_text: str) -> str:
    try:
        from markdown_it import MarkdownIt  # type: ignore

        parser = MarkdownIt("gfm-like", {"linkify": False})
        return parser.render(md_text)
    except ImportError:
        pass
    try:
        import markdown as mdlib  # type: ignore

        return mdlib.markdown(
            md_text,
            extensions=["tables", "fenced_code", "sane_lists"],
        )
    except ImportError:
        pass
    if shutil.which("pandoc"):
        proc = subprocess.run(
            ["pandoc", "-f", "gfm", "-t", "html"],
            input=md_text,
            text=True,
            capture_output=True,
            check=True,
        )
        return proc.stdout
    raise RuntimeError(
        "No markdown renderer found. Install one:\n"
        "  pip install markdown-it-py\n"
        "(or python-markdown / pandoc)."
    )


PAGE_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<base href="{base_href}">
<style>
  :root {{ color-scheme: light; }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: #f6f8fa;
    color: #1f2328;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC",
      "Hiragino Sans GB", "Microsoft YaHei", "Noto Sans CJK SC", Helvetica, Arial, sans-serif;
    font-size: 16px;
    line-height: 1.65;
  }}
  main {{
    max-width: 940px;
    margin: 28px auto;
    padding: 36px 44px 48px;
    background: #ffffff;
    border: 1px solid #d0d7de;
    border-radius: 12px;
  }}
  h1, h2, h3, h4 {{ line-height: 1.35; margin-top: 1.6em; margin-bottom: 0.7em; }}
  h1 {{ font-size: 1.9em; border-bottom: 1px solid #d8dee4; padding-bottom: 0.3em; margin-top: 0; text-wrap: balance; }}
  h2 {{ font-size: 1.45em; border-bottom: 1px solid #d8dee4; padding-bottom: 0.3em; }}
  h3 {{ font-size: 1.2em; }}
  p {{ margin: 0.85em 0; }}
  blockquote {{
    margin: 1em 0;
    padding: 0.2em 1em;
    color: #59636e;
    border-left: 0.25em solid #d0d7de;
    background: #f6f8fa;
    border-radius: 0 6px 6px 0;
  }}
  blockquote p {{ margin: 0.5em 0; }}
  a {{ color: #0969da; text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  code {{
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace;
    font-size: 85%;
    background: rgba(175, 184, 193, 0.2);
    padding: 0.18em 0.4em;
    border-radius: 6px;
  }}
  pre {{
    background: #f6f8fa;
    padding: 14px 16px;
    border-radius: 8px;
    overflow-x: auto;
    border: 1px solid #e4e8ec;
  }}
  pre code {{ background: transparent; padding: 0; font-size: 88%; }}
  table {{ border-collapse: collapse; display: block; width: max-content; max-width: 100%; overflow-x: auto; margin: 1em 0; }}
  th, td {{ border: 1px solid #d0d7de; padding: 7px 12px; vertical-align: top; }}
  th {{ background: #f6f8fa; font-weight: 600; }}
  tr:nth-child(2n) td {{ background: #fbfcfd; }}
  img {{ display: block; max-width: 100%; height: auto; margin: 1.1em auto; }}
  hr {{ border: 0; border-top: 1px solid #d8dee4; margin: 2em 0; }}
  ul, ol {{ padding-left: 1.6em; }}
  li {{ margin: 0.3em 0; }}
  .math-block {{
    margin: 1.1em 0;
    overflow-x: auto;
    overflow-y: hidden;
    text-align: center;
  }}
</style>
<script>
window.MathJax = {{
  tex: {{
    inlineMath: [['$', '$']],
    displayMath: [['$$', '$$']],
    processEscapes: true
  }},
  options: {{
    skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code']
  }},
  chtml: {{ scale: 1.05 }}
}};
</script>
<script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>
</head>
<body>
<main>
{content}
</main>
</body>
</html>
"""


def render_file(md_path: pathlib.Path, out_dir: pathlib.Path) -> pathlib.Path:
    keeper = MathKeeper()
    text = md_path.read_text(encoding="utf-8")
    text = extract_display_math(text, keeper)
    text = protect_inline_math(text, keeper)
    body = render_markdown(text)
    body = restore_math(body, keeper)

    # Use a relative base so the preview works both via file:// and when the
    # repo root is served over HTTP (screenshot_doc.sh serves it so assets
    # such as papers/assets/*.svg load under the same origin).
    base_href = (
        os.path.relpath(md_path.resolve().parent, out_dir.resolve())
        .replace(os.sep, "/")
        + "/"
    )
    page = PAGE_TEMPLATE.format(
        title=html.escape(md_path.stem),
        base_href=html.escape(base_href, quote=True),
        content=body,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{md_path.stem}.html"
    out_path.write_text(page, encoding="utf-8")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Render notes to HTML for visual QA.")
    parser.add_argument("files", nargs="*", help="Markdown files to render")
    parser.add_argument("--all", action="store_true", help="Render all papers/*.md")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="Output directory")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    files = [pathlib.Path(f) for f in args.files]
    if args.all or not files:
        files = sorted(PAPERS_DIR.glob("*.md"))
    if not files:
        print("No markdown files found.", file=sys.stderr)
        return 1

    out_dir = pathlib.Path(args.out_dir)
    rendered: list[pathlib.Path] = []
    for md_path in files:
        if not md_path.exists():
            print(f"missing: {md_path}", file=sys.stderr)
            return 1
        out_path = render_file(md_path, out_dir)
        rendered.append(out_path)
        if not args.quiet:
            print(out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
