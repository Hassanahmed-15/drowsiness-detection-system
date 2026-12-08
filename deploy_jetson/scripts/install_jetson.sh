#!/usr/bin/env bash
# One-time setup on the Jetson. Run from anywhere:  bash deploy_jetson/scripts/install_jetson.sh
#
#   1. apt: python3-venv, python3-opencv (system OpenCV with GStreamer/V4L2), v4l-utils
#   2. venv deploy_jetson/.venv with --system-site-packages (sees the system OpenCV)
#   3. pip: requirements-jetson.txt, then MediaPipe with --no-deps
#   4. models (SHA-256 checked), import check, test suite
#
# Needs internet and sudo (apt only). Does not install CUDA/TensorRT, change the power
# mode or touch the system Python packages. Override the MediaPipe version with
#   MEDIAPIPE_VERSION=1.2.3 bash scripts/install_jetson.sh
set -euo pipefail
cd "$(dirname "$0")/.."
DEPLOY="$(pwd)"
MP_VERSION="${MEDIAPIPE_VERSION:-1.1.0}"

say() { printf '\n==> %s\n' "$*"; }

say "Platform"
uname -m
if [ -f /etc/nv_tegra_release ]; then head -1 /etc/nv_tegra_release; else echo "WARNING: /etc/nv_tegra_release not found (not a Jetson?)"; fi
tr -d '\0' < /proc/device-tree/model 2>/dev/null && echo || true
python3 --version

say "System packages (sudo)"
sudo apt-get update
sudo apt-get install -y python3-venv python3-pip python3-opencv v4l-utils

say "Virtual environment $DEPLOY/.venv (with system site-packages)"
[ -d .venv ] || python3 -m venv --system-site-packages .venv
# shellcheck disable=SC1091
. .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-jetson.txt
if [ -n "${MEDIAPIPE_WHEEL:-}" ]; then
  pip install --no-deps --force-reinstall "$MEDIAPIPE_WHEEL"
else
  pip install --no-deps "mediapipe==${MP_VERSION}"
fi
# opencv-python/-contrib inside the venv would hide the system OpenCV: remove if something pulled it in
pip uninstall -y opencv-python opencv-contrib-python opencv-python-headless >/dev/null 2>&1 || true

say "Import check"
for attempt in 1 2 3 4 5; do
  if out=$(python -c "from mediapipe.tasks.python import vision" 2>&1); then break; fi
  missing=$(printf '%s\n' "$out" | sed -n "s/.*No module named '\([^'.]*\).*/\1/p" | tail -1)
  case "$missing" in
    ""|cv2|opencv*) printf '%s\n' "$out"; echo "MediaPipe import failed (see JETSON_DEPLOYMENT.md, Troubleshooting)"; exit 1;;
    *) echo "installing missing MediaPipe dependency: $missing"; pip install "$missing";;
  esac
done
python - <<'PY'
import cv2, numpy, onnxruntime, mediapipe, yaml
gst = [l.strip() for l in cv2.getBuildInformation().splitlines() if "GStreamer:" in l]
print("OpenCV     ", cv2.__version__, "from", cv2.__file__)
print("           ", gst[0] if gst else "GStreamer: unknown")
print("NumPy      ", numpy.__version__)
print("MediaPipe  ", getattr(mediapipe, "__version__", "?"))
print("onnxruntime", onnxruntime.__version__, onnxruntime.get_available_providers())
assert ".venv" not in cv2.__file__, "cv2 comes from a pip wheel inside the venv; the system OpenCV is required"
if not (gst and "YES" in gst[0]):
    print("WARNING: this OpenCV has no GStreamer support: USB cameras work, CSI cameras will not open")
PY

say "Models"
bash scripts/download_models.sh

say "Tests"
python -m pytest tests -q

cat <<EOF

Done. Start the monitor (from the Jetson desktop, USB camera on /dev/video0):
    bash $DEPLOY/scripts/run.sh
Optional, for best speed:  sudo bash $DEPLOY/scripts/jetson_performance.sh
EOF
