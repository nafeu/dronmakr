#!/usr/bin/env bash
# Run dronmakr as a standalone web server (no Tauri window), serving the built
# pages from frontend/dist/. Rebuilds the pages on every start so a restart after
# `git pull` picks up template changes.
#
#   npm run serve                                # http://127.0.0.1:3766
#   DRONMAKR_SERVE_PORT=8080 npm run serve
#   DRONMAKR_SERVE_HOST=0.0.0.0 npm run serve    # reachable from your LAN (plain HTTP)
#
# dronmakr has no login of its own: anyone who can reach the port can use it.
# Browsers only allow microphone access (folysplitr recording) on localhost or
# over HTTPS, so other devices need an HTTPS reverse proxy in front of it.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HOST="${DRONMAKR_SERVE_HOST:-127.0.0.1}"
PORT="${DRONMAKR_SERVE_PORT:-3766}"

if [[ -x "${ROOT}/venv/bin/python" ]]; then
  PYTHON="${ROOT}/venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON="python3"
else
  PYTHON="python"
fi

cd "${ROOT}"
"${PYTHON}" scripts/build_frontend.py >/dev/null
exec "${PYTHON}" backend/backend_server.py --host "${HOST}" --port "${PORT}" "$@"
