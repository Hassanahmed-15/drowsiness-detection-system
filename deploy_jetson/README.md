# deploy_jetson: the integrated drowsiness monitor for NVIDIA Jetson

Runs SG1 → SG2 + SG3 → SG4 → SG5 live on a USB camera with an on-screen alert.
Full guide: **[JETSON_DEPLOYMENT.md](JETSON_DEPLOYMENT.md)**.

```bash
bash deploy_jetson/scripts/install_jetson.sh      # once: venv, packages, models, tests
bash deploy_jetson/scripts/run.sh                 # start (q to quit)
```

| Path | Contents |
|---|---|
| `run.py` | command-line entry point (`--help`) |
| `configs/jetson.yaml` | camera, model paths, module choices |
| `drowsy/` | new code: camera, shared landmark stage, adapters, pipeline, display, replay |
| `vendor/` | module code copied unchanged from the module branches ([VENDORED.md](vendor/VENDORED.md)) |
| `scripts/` | install, run, model download, pre-flight check, power mode |
| `tests/` | integration tests and their data (SG2 sample + mock streams, no images) |
| `models/` | downloaded models (not committed) |

On a Mac or other development PC (MediaPipe has macOS arm64 wheels; pip OpenCV is fine there): `pip install -r deploy_jetson/requirements-dev.txt`, `bash deploy_jetson/scripts/download_models.sh`,
then `python3 deploy_jetson/run.py --source 0` (or a video file). macOS asks once for camera permission for the Terminal app.
No camera: `python3 deploy_jetson/run.py --replay tests/data/mock_sg1_drowsy.jsonl` shows the alert on recorded landmarks.

GPU execution diagnostics, sustained head-down and head-tilt alerts, the GPIO alarm
output (one pin toggling a MOSFET for the LED + buzzer), frame-rate tuning and expanded
latency tests are documented in [HARDWARE_AND_GPU.md](HARDWARE_AND_GPU.md).
