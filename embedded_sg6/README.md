# SG-6 Embedded platform: the integrated drowsiness monitor on the Jetson Orin Nano

This folder holds the complete system as it runs on the target board, an NVIDIA **Jetson Orin
Nano 8 GB** developer kit with a USB webcam (A4tech FHD, `/dev/video0`, 640x480 MJPG at 30 fps),
monitor, and the LED + buzzer alarm on the 40-pin header. It runs SG1 → SG2 + SG3 → SG4 → SG5
live on the camera, shows the on-screen alert and drives the GPIO alarm.

It has two parts: the SG-6 board bring-up from the midterm, and the integrated pipeline. The
pipeline was built in `deploy_jetson/` (branch `deploy/jetson`) and moved here for the final
release, so the whole embedded system is in one place.

## Run

```bash
bash embedded_sg6/scripts/install_jetson.sh      # once: venv, packages, models, tests
bash embedded_sg6/scripts/run.sh                 # start (q to quit)
cd embedded_sg6 && python3 run.py --delegate gpu --gpio   # MediaPipe on the GPU + LED/buzzer alarm
```

On a Mac or other development PC (MediaPipe has macOS arm64 wheels; pip OpenCV is fine there):
`pip install -r embedded_sg6/requirements-dev.txt`, `bash embedded_sg6/scripts/download_models.sh`,
then `python3 embedded_sg6/run.py --source 0` (or a video file). macOS asks once for camera
permission for the Terminal app. No camera: `cd embedded_sg6 && python3 run.py --replay tests/data/mock_sg1_drowsy.jsonl`
shows the alert on recorded landmarks.

Full guide: **[JETSON_DEPLOYMENT.md](JETSON_DEPLOYMENT.md)**. GPU execution, sustained head-down and
head-tilt alerts, the GPIO alarm output, frame-rate tuning and latency tests:
**[HARDWARE_AND_GPU.md](HARDWARE_AND_GPU.md)**.

## Contents

### Integrated system

| Path | Contents |
|---|---|
| [`run.py`](run.py) | command-line entry point (`--help`): live camera, video file or `--replay` of recorded landmarks |
| [`configs/jetson.yaml`](configs/jetson.yaml) | camera, model paths, module choices, thresholds, GPIO |
| [`drowsy/`](drowsy/) | integration code: camera thread, shared landmark stage, adapters, pipeline, head-down / head-tilt, recovery countdown, display, GPIO alarm, replay |
| [`vendor/`](vendor/) | sub-group module code copied unchanged from the module branches ([VENDORED.md](vendor/VENDORED.md)) |
| [`scripts/`](scripts/) | install, run, model download, pre-flight check, GPU check, power mode, GPIO test |
| [`tests/`](tests/) | integration tests and their data (SG2 sample + mock streams, no images) |
| `models/` | downloaded models (not committed; see [`models/README.md`](models/README.md)) |

### Board bring-up (midterm)

| File | What it does |
|---|---|
| [`hardware_test.py`](hardware_test.py) | Non-destructive inventory: OS / L4T, Python, OpenCV build (GStreamer, CUDA), USB and V4L2 devices, Argus/CSI support, permissions, memory and disk. Writes [`reports/hardware_report.json`](reports/hardware_report.json); exit code 1 if a critical check fails |
| [`midterm/camera_preview.py`](midterm/camera_preview.py) | Live USB/V4L2 preview: probes `/dev/video*` until one gives frames (`--device /dev/video0` to pick one); `q`/`Esc` quits |
| [`midterm/ReadMe.md`](midterm/ReadMe.md) | Midterm notes for both scripts |
| [`reports/hardware_report.json`](reports/hardware_report.json) | The report recorded on the team's board |

```bash
python3 embedded_sg6/hardware_test.py            # inventory -> embedded_sg6/reports/hardware_report.json
python3 embedded_sg6/midterm/camera_preview.py   # live camera check (needs a desktop session)
```

Neither bring-up script installs software or changes permissions.

## Hardware

LED + buzzer alarm, wiring and set-up: [`documentation/hardware/LED_BUZZER_ALARM.md`](../documentation/hardware/LED_BUZZER_ALARM.md).
Board connections: [`documentation/figures/fig_hardware_connections.png`](../documentation/figures/fig_hardware_connections.png)
(drawn at the midterm, when the buzzer was still planned).

Demo videos: [`demo_videos/SG6_Embedded_Jetson_Demo.mp4`](../demo_videos/SG6_Embedded_Jetson_Demo.mp4) and
[`demo_videos/Integrated_System_Jetson_Live_Run.mp4`](../demo_videos/Integrated_System_Jetson_Live_Run.mp4).
