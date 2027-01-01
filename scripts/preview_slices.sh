#!/usr/bin/env bash
# Render a note to HTML and slice the page screenshot into readable chunks.
#
# Usage:
#   bash scripts/preview_slices.sh papers/vq-vae.md [slice-height-px]
#
# Output: preview/slices/<name>-00.png, -01.png, ... (gitignored preview/)
# Requires the same browser tooling as scripts/screenshot_doc.sh.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MD="${1:?usage: preview_slices.sh <markdown-file> [slice-height-px]}"
SLICE_H="${2:-1200}"
BASE="$(basename "${MD%.md}")"
OUT_DIR="$ROOT/preview"
SLICE_DIR="$OUT_DIR/slices"
mkdir -p "$OUT_DIR" "$SLICE_DIR"

if [ ! -f "$OUT_DIR/$BASE.html" ]; then
  python3 "$ROOT/scripts/render_notes.py" "$MD" --out-dir "$OUT_DIR" --quiet
fi
HTML="$OUT_DIR/$BASE.html"
[ -f "$HTML" ] || { echo "ERROR: render output not found: $HTML" >&2; exit 1; }

B="${GSTACK_BROWSE:-}"
if [ -z "$B" ]; then
  for cand in \
    "$ROOT/.claude/skills/gstack/browse/dist/browse" \
    "$HOME/.claude/skills/gstack/browse/dist/browse" \
    "/home/ubuntu/.claude/skills/gstack/browse/dist/browse"; do
    if [ -x "$cand" ]; then
      B="$cand"
      break
    fi
  done
fi
[ -n "$B" ] || { echo "ERROR: gstack browse not found (set GSTACK_BROWSE)" >&2; exit 1; }

if [ -d "$HOME/.bun/bin" ]; then
  PATH="$HOME/.bun/bin:$PATH"
  export PATH
fi
if [ -z "${PLAYWRIGHT_BROWSERS_PATH:-}" ] && [ -d "/home/ubuntu/.cache/ms-playwright" ]; then
  PLAYWRIGHT_BROWSERS_PATH=/home/ubuntu/.cache/ms-playwright
  export PLAYWRIGHT_BROWSERS_PATH
fi

PORT="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()')"
python3 -m http.server "$PORT" --bind 127.0.0.1 --directory "$ROOT" >/dev/null 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT
URL="http://127.0.0.1:$PORT/preview/$BASE.html"
for _ in 1 2 3 4 5; do
  python3 -c "import urllib.request; urllib.request.urlopen('$URL', timeout=1)" 2>/dev/null && break
  sleep 0.3
done

rm -f "$SLICE_DIR/$BASE"-[0-9][0-9].png
"$B" goto "$URL" >/dev/null
"$B" viewport 1280x900 >/dev/null
sleep 2
HEIGHT="$("$B" js "document.documentElement.scrollHeight" 2>/dev/null | tail -1 | tr -dc '0-9')"
[ -n "$HEIGHT" ] || { echo "ERROR: could not read page height" >&2; exit 1; }
# Clip coordinates are relative to the current viewport; make it full-height
# so every slice lies inside it.
"$B" viewport "1280x$HEIGHT" >/dev/null
sleep 0.5

i=0
start=0
while [ "$start" -lt "$HEIGHT" ]; do
  end=$((start + SLICE_H))
  [ "$end" -gt "$HEIGHT" ] && end="$HEIGHT"
  h=$((end - start))
  out="$SLICE_DIR/$(printf '%s-%02d.png' "$BASE" "$i")"
  "$B" screenshot --clip "0,$start,1280,$h" "$out" | tail -1
  start="$end"
  i=$((i + 1))
done
echo "slices: $SLICE_DIR (${i} files, page height ${HEIGHT}px)"
