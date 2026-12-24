#!/usr/bin/env bash
# Puts the two model files in deploy_jetson/models/ and verifies their SHA-256.
#   face_landmarker.task   MediaPipe Face Landmarker, the exact file SG1 committed on module_sg1
#   eye_state_cnn_v2.onnx  SG2 CNN check (primary Config G), GitHub release sg2-models-v2
# Models are not committed on this branch (repo rule). Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models
REPO_URL=https://github.com/Hassanahmed-15/drowsiness-detection-system
FL_SHA=64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff
CNN_SHA=e819f4757ed8dd671f2284f394b6429b2fd1f484061ddbf641a9152d361ee955

check() {  # file sha (sha256sum on Linux, shasum on macOS)
  [ -f "$1" ] || return 1
  if command -v sha256sum >/dev/null; then echo "$2  $1" | sha256sum -c --status -
  else echo "$2  $1" | shasum -a 256 -c --status -; fi
}

if check models/face_landmarker.task "$FL_SHA"; then
  echo "ok: models/face_landmarker.task"
else
  echo "getting face_landmarker.task (SG1's committed copy)..."
  cp ../module_sg1/face_landmarker.task models/face_landmarker.task 2>/dev/null || \
  git show origin/module_sg1:face_landmarker.task > models/face_landmarker.task 2>/dev/null || \
  { git fetch --depth 1 origin module_sg1 >/dev/null 2>&1 && \
    git show FETCH_HEAD:face_landmarker.task > models/face_landmarker.task; } || \
  curl -fL -o models/face_landmarker.task "$REPO_URL/raw/module_sg1/face_landmarker.task"
  check models/face_landmarker.task "$FL_SHA" || { echo "SHA-256 mismatch: face_landmarker.task"; exit 1; }
  echo "ok: models/face_landmarker.task"
fi

if check models/eye_state_cnn_v2.onnx "$CNN_SHA"; then
  echo "ok: models/eye_state_cnn_v2.onnx"
else
  echo "downloading eye_state_cnn_v2.onnx (release sg2-models-v2)..."
  curl -fL -o models/eye_state_cnn_v2.onnx "$REPO_URL/releases/download/sg2-models-v2/eye_state_cnn_v2.onnx"
  check models/eye_state_cnn_v2.onnx "$CNN_SHA" || { echo "SHA-256 mismatch: eye_state_cnn_v2.onnx"; exit 1; }
  echo "ok: models/eye_state_cnn_v2.onnx"
fi
