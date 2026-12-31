#!/usr/bin/env bash
# Render one notes markdown file to HTML and take a full-page screenshot.
#
# Usage:
#   bash scripts/screenshot_doc.sh papers/vq-vae.md [output-name]
#
# Output:
#   preview/<name>.html   GitHub-like HTML preview (MathJax via CDN)
#   preview/<name>.png    Full-page screenshot for visual inspection
#
# Browser resolution order:
#   1. $GSTACK_BROWSE
#   2. gstack browse binary (repo / $HOME / /home/ubuntu/.claude/skills)
#   3. `browse` on PATH
#   4. Playwright via npx (fallback)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MD="${1:?usage: screenshot_doc.sh <markdown-file> [output-name]}"
BASE="$(basename "${MD%.md}")"
NAME="${2:-$BASE}"
OUT_DIR="$ROOT/preview"
mkdir -p "$OUT_DIR"

if ! python3 "$ROOT/scripts/render_notes.py" "$MD" --out-dir "$OUT_DIR" --quiet; then
  echo "Renderer missing or failed; trying: python3 -m pip install --user markdown-it-py" >&2
  python3 -m pip install --user --quiet markdown-it-py >/dev/null 2>&1 || true
  python3 "$ROOT/scripts/render_notes.py" "$MD" --out-dir "$OUT_DIR" --quiet
fi

HTML="$OUT_DIR/$BASE.html"
if [ ! -f "$HTML" ]; then
  echo "ERROR: render output not found: $HTML" >&2
  exit 1
fi
if [ "$BASE" != "$NAME" ]; then
  cp "$HTML" "$OUT_DIR/$NAME.html"
  HTML="$OUT_DIR/$NAME.html"
fi

PNG="$OUT_DIR/$NAME.png"

# serve the preview over HTTP: gstack browse blocks file:// URLs.
PORT="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()')"
python3 -m http.server "$PORT" --bind 127.0.0.1 --directory "$ROOT" >/dev/null 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT
URL="http://127.0.0.1:$PORT/preview/$BASE.html"
for _ in 1 2 3 4 5; do
  python3 -c "import urllib.request; urllib.request.urlopen('$URL', timeout=1)" 2>/dev/null && break
  sleep 0.3
done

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
if [ -z "$B" ] && command -v browse >/dev/null 2>&1; then
  B="$(command -v browse)"
fi

# gstack browse runs on bun; make the action-installed bun discoverable, and
# reuse the machine-wide Playwright cache when the runner HOME has none.
if [ -d "$HOME/.bun/bin" ]; then
  PATH="$HOME/.bun/bin:$PATH"
  export PATH
fi
if [ -z "${PLAYWRIGHT_BROWSERS_PATH:-}" ] && [ -d "/home/ubuntu/.cache/ms-playwright" ]; then
  PLAYWRIGHT_BROWSERS_PATH=/home/ubuntu/.cache/ms-playwright
  export PLAYWRIGHT_BROWSERS_PATH
fi

if [ -n "$B" ]; then
  "$B" goto "$URL"
  "$B" viewport 1280x900
  # Give the MathJax CDN script time to typeset formulas.
  sleep 2
  "$B" screenshot "$PNG"
  echo "html:       $HTML"
  echo "screenshot: $PNG"
  exit 0
fi

if command -v npx >/dev/null 2>&1; then
  npx --yes playwright screenshot \
    --full-page --viewport-size=1280,900 --wait-for-timeout=2500 \
    "$URL" "$PNG"
  echo "html:       $HTML"
  echo "screenshot: $PNG"
  exit 0
fi

echo "ERROR: no browser automation found (need gstack browse or Playwright)." >&2
echo "HTML preview is available at: $HTML" >&2
exit 1
