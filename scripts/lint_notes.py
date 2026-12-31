#!/usr/bin/env python3
"""Static checks for GitHub Markdown / LaTeX / SVG rendering pitfalls.

Usage:
    python3 scripts/lint_notes.py            # lint all papers/*.md
    python3 scripts/lint_notes.py papers/vq-vae.md

Checks:
  * no Mermaid code fences (use standalone SVG instead)
  * no raw <br> line breaks
  * no LaTeX macros GitHub math rejects (e.g. \operatorname)
  * $$ display math only on its own line, with no list interruption
  * balanced $ inline math on every non-code line
  * inline math must not start/end with whitespace
  * table rows must not contain raw | inside inline math or inline code
  * relative links / images resolve to existing files
  * referenced SVG files are valid XML with viewBox + title
"""
from __future__ import annotations

import pathlib
import re
import sys
import xml.etree.ElementTree as ET

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAPERS_DIR = ROOT / "papers"

FENCE_OPEN_RE = re.compile(r"^\s*(`{3,}|~{3,})\s*(.*)$")
LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
INLINE_CODE_RE = re.compile(r"`+[^`]*`+")
LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
INLINE_MATH_RE = re.compile(r"(?<!\\)\$([^$\n]*?)(?<!\\)\$")
DISALLOWED_MACROS_RE = re.compile(
    r"\\(?:operatorname|DeclareMathOperator|newcommand|renewcommand|providecommand|"
    r"newenvironment|renewenvironment|def|gdef|edef|xdef|require|href|class|style|"
    r"cssId|htmlId|htmlClass|htmlStyle|bbox|unicode)\b"
)


def strip_code_spans(line: str) -> str:
    return INLINE_CODE_RE.sub("", line)


def count_unescaped_dollars(line: str) -> int:
    line = strip_code_spans(line)
    line = re.sub(r"\\\$", "", line)
    return line.count("$")


def is_fence_close(line: str, fence: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    ch = fence[0]
    n = len(fence)
    return stripped.startswith(ch * n) and stripped.strip(ch) == ""


def previous_nonblank(lines: list[str], idx: int) -> tuple[int, str] | None:
    j = idx - 1
    while j >= 0 and not lines[j].strip():
        j -= 1
    if j >= 0:
        return j, lines[j]
    return None


def check_file(path: pathlib.Path) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    svg_refs: set[pathlib.Path] = set()

    in_fence = False
    fence = ""
    fence_start = 0
    in_display = False
    display_start = 0

    for idx, line in enumerate(lines, start=1):
        fence_match = FENCE_OPEN_RE.match(line)
        if fence_match:
            if not in_fence:
                in_fence = True
                fence = fence_match.group(1)
                fence_start = idx
                info = fence_match.group(2).strip().lower()
                if info.startswith("mermaid"):
                    errors.append(
                        f"{path}:{idx}: Mermaid diagram found; draw a standalone SVG in papers/assets/ instead"
                    )
            elif is_fence_close(line, fence):
                in_fence = False
                fence = ""
            continue
        if in_fence:
            continue

        stripped = line.strip()

        # GitHub's math renderer rejects these macros ("The following macros
        # are not allowed: ..."). Use \mathrm / \text / \mathop instead.
        for macro in DISALLOWED_MACROS_RE.findall(strip_code_spans(line)):
            errors.append(
                f"{path}:{idx}: LaTeX macro \\{macro} is not allowed on GitHub; use \\mathrm/\\text/\\mathop instead"
            )

        # Display math delimiters must stand alone.
        if stripped == "$$":
            if not in_display:
                in_display = True
                display_start = idx
                prev = previous_nonblank(lines, idx - 1)
                if prev is not None:
                    prev_idx, prev_line = prev
                    if LIST_ITEM_RE.match(prev_line):
                        errors.append(
                            f"{path}:{idx}: $$ display math interrupts a list item at line {prev_idx}; "
                            "restructure as paragraphs or use inline math"
                        )
            else:
                in_display = False
            continue
        if "$$" in line:
            if in_display:
                # $$ inside a math block body should not happen in our docs
                errors.append(f"{path}:{idx}: unexpected $$ inside display math block")
            else:
                errors.append(f"{path}:{idx}: $$ must be on its own line")
            continue
        if in_display:
            continue

        if re.search(r"<br\s*/?>", line, re.IGNORECASE):
            errors.append(f"{path}:{idx}: raw <br> found; use paragraphs or list items instead")

        code_stripped = strip_code_spans(line)
        math_spans = INLINE_MATH_RE.findall(code_stripped)
        if TABLE_ROW_RE.match(line):
            for math_span in math_spans:
                if "|" in math_span:
                    errors.append(
                        f"{path}:{idx}: raw | inside inline math in a table row; use \\mid or \\vert"
                    )
            for code_match in re.finditer(r"(`+)(.*?)\1", line):
                if re.search(r"(?<!\\)\|", code_match.group(2)):
                    errors.append(
                        f"{path}:{idx}: raw | inside inline code in a table row; escape it as \\|"
                    )

        if count_unescaped_dollars(line) % 2 == 1:
            errors.append(f"{path}:{idx}: odd number of $ delimiters (unclosed inline math)")

        for span in math_spans:
            if span == "":
                errors.append(f"{path}:{idx}: empty inline math $$")
            elif span[0].isspace() or span[-1].isspace():
                errors.append(
                    f"{path}:{idx}: inline math has whitespace next to $ delimiter: ${span}$"
                )

        for target in LINK_RE.findall(line):
            target = target.strip()
            if not target or target.startswith("#"):
                continue
            if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target):
                continue
            rel = target.split("#", 1)[0].split("?", 1)[0]
            if not rel:
                continue
            resolved = (path.parent / rel).resolve()
            if not resolved.exists():
                errors.append(f"{path}:{idx}: missing relative link/image target: {target}")
            elif resolved.suffix.lower() == ".svg":
                svg_refs.add(resolved)

    if in_fence:
        errors.append(f"{path}:{fence_start}: unclosed code fence")
    if in_display:
        errors.append(f"{path}:{display_start}: unclosed $$ display math block")

    for svg in sorted(svg_refs):
        try:
            tree = ET.parse(svg)
        except ET.ParseError as exc:
            errors.append(f"{svg}: invalid SVG XML: {exc}")
            continue
        root = tree.getroot()
        tag = root.tag.split("}")[-1]
        if tag != "svg":
            errors.append(f"{svg}: root element is <{tag}>, expected <svg>")
        if not root.get("viewBox"):
            errors.append(f"{svg}: missing viewBox attribute")
        title_ns = "{http://www.w3.org/2000/svg}title"
        if root.find(title_ns) is None and root.find("title") is None:
            warnings.append(f"{svg}: missing <title> for accessibility")

    return errors, warnings


def main() -> int:
    files = [pathlib.Path(arg) for arg in sys.argv[1:]]
    if not files:
        files = sorted(PAPERS_DIR.glob("*.md"))
    if not files:
        print("No markdown files found.", file=sys.stderr)
        return 1

    all_errors: list[str] = []
    all_warnings: list[str] = []
    for path in files:
        if not path.exists():
            all_errors.append(f"missing file: {path}")
            continue
        errors, warnings = check_file(path)
        all_errors.extend(errors)
        all_warnings.extend(warnings)
        status = "ok" if not errors else f"{len(errors)} error(s)"
        print(f"{path}: {status}")

    for warning in all_warnings:
        print(f"warning: {warning}")
    for error in all_errors:
        print(f"error: {error}", file=sys.stderr)
    return 1 if all_errors else 0


if __name__ == "__main__":
    sys.exit(main())
