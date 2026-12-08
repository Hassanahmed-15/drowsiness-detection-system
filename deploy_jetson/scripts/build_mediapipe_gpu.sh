#!/usr/bin/env bash
# Build from an explicitly supplied upstream v0.10.23 checkout, inside a build venv.
# Requires the matching Bazel/Bazelisk toolchain and EGL/GLES development libraries.
# This is a source-build starting point, not a prevalidated JetPack 7 binary.
set -euo pipefail
if [ "$#" -ne 1 ]; then
  echo "Usage: bash scripts/build_mediapipe_gpu.sh /absolute/path/to/mediapipe-v0.10.23" >&2
  exit 2
fi
cd "$1"
[ "$(git describe --tags --exact-match)" = "v0.10.23" ] || { echo 'Expected upstream v0.10.23 checkout'; exit 1; }
[ -n "${VIRTUAL_ENV:-}" ] || { echo 'Activate a dedicated build venv first'; exit 1; }
command -v bazel >/dev/null
# Upstream setup.py reads this environment variable; CUDA is not the Tasks GPU delegate.
export MEDIAPIPE_DISABLE_GPU=0
python setup.py bdist_wheel
printf '\nBuilt wheels under %s/dist. Install the matching wheel in the deployment venv, then run check_gpu.py.\n' "$PWD"
