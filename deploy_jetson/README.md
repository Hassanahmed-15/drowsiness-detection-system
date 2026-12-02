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

On a development PC: `pip install -r deploy_jetson/requirements-dev.txt`, `bash deploy_jetson/scripts/download_models.sh`,
then `python3 deploy_jetson/run.py --source 0` (or a video file).
