#!/usr/bin/env bash
# Start the drowsiness monitor. All arguments go to run.py, e.g.
#   bash scripts/run.sh                       # USB camera /dev/video0, window on the Jetson desktop
#   bash scripts/run.sh --source 1            # other camera
#   bash scripts/run.sh --fullscreen
#   bash scripts/run.sh --no-display          # headless (SSH), status printed in the terminal
#   bash scripts/run.sh --benchmark 600 --report reports/bench.json
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -n "${VIRTUAL_ENV:-}" ]; then
  :                                   # a virtual environment is already active: use it
elif [ -f .venv/bin/activate ]; then
  # shellcheck disable=SC1091
  . .venv/bin/activate
elif [ -f ../.venv/bin/activate ]; then
  # shellcheck disable=SC1091
  . ../.venv/bin/activate              # venv created at the repository root
else
  echo "No .venv found (deploy_jetson/.venv or ../.venv): continuing with the system python3" >&2
fi
# Started over SSH while a desktop is logged in on the Jetson's monitor: show the window there.
if [ -z "${DISPLAY:-}" ] && [ -S /tmp/.X11-unix/X0 ] && [[ " $* " != *" --no-display "* ]]; then
  export DISPLAY=:0
fi
mkdir -p reports
exec python3 run.py "$@"
