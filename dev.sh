#!/usr/bin/env bash
# Start Voice Studio: backend API on 127.0.0.1:8000, UI on http://localhost:5173
# Usage: ./dev.sh          (development, hot reload)
#        ./dev.sh --build  (build the UI once and serve everything from http://127.0.0.1:8000)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"

command -v uv >/dev/null || { echo "uv is required: https://docs.astral.sh/uv/"; exit 1; }
command -v ffmpeg >/dev/null || { echo "ffmpeg is required: brew install ffmpeg"; exit 1; }
command -v npm >/dev/null || { echo "Node.js (npm) is required"; exit 1; }

(cd "$ROOT/backend" && uv sync --extra engines --quiet)
[ -d "$ROOT/frontend/node_modules" ] || (cd "$ROOT/frontend" && npm install --no-audit --no-fund)

if [ "${1:-}" = "--build" ]; then
  (cd "$ROOT/frontend" && npm run build)
  echo "Voice Studio: http://127.0.0.1:8000"
  cd "$ROOT/backend" && exec uv run --extra engines uvicorn app.main:app --host 127.0.0.1 --port 8000
fi

cleanup() { kill 0 2>/dev/null || true; }
trap cleanup EXIT INT TERM
(cd "$ROOT/backend" && uv run --extra engines uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload --reload-dir app) &
(cd "$ROOT/frontend" && npm run dev -- --host 127.0.0.1) &
echo "Voice Studio: http://localhost:5173  (API on http://127.0.0.1:8000)"
wait
