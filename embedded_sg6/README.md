# SG-6 Embedded platform (Jetson Orin Nano)

Brings up the target board that runs the integrated system: NVIDIA **Jetson Orin Nano 8 GB**
developer kit with a USB webcam (A4tech FHD, `/dev/video0`, 640x480 MJPG at 30 fps), monitor,
and the LED + buzzer alarm on the 40-pin header.

| File | What it does |
|---|---|
| [`hardware_test.py`](hardware_test.py) | Non-destructive inventory: OS / L4T, Python, OpenCV build (GStreamer, CUDA), USB and V4L2 devices, Argus/CSI support, permissions, memory and disk. Writes [`reports/hardware_report.json`](reports/hardware_report.json); exit code 1 if a critical check fails |
| [`midterm/camera_preview.py`](midterm/camera_preview.py) | Live USB/V4L2 preview: probes `/dev/video*` until one gives frames (`--device /dev/video0` to pick one); `q`/`Esc` quits |
| [`midterm/ReadMe.md`](midterm/ReadMe.md) | Midterm notes for both scripts |
| [`reports/hardware_report.json`](reports/hardware_report.json) | The report recorded on the team's board |

## Run (on the Jetson)

```bash
python3 embedded_sg6/hardware_test.py            # inventory -> embedded_sg6/reports/hardware_report.json
python3 embedded_sg6/midterm/camera_preview.py   # live camera check (needs a desktop session)
```

Neither script installs software or changes permissions.

## From bring-up to the final system

The integrated pipeline that runs on this board is in [`deploy_jetson/`](../deploy_jetson/):
installer (`scripts/install_jetson.sh`), pre-flight check (`scripts/check_jetson.py`), GPU check
(`scripts/check_gpu.py`), power mode (`scripts/jetson_performance.sh`) and the GPIO alarm test
(`scripts/test_gpio.py`). Wiring of the LED + buzzer: [`documentation/hardware/LED_BUZZER_ALARM.md`](../documentation/hardware/LED_BUZZER_ALARM.md).
Board connections: [`documentation/figures/fig_hardware_connections.png`](../documentation/figures/fig_hardware_connections.png)
(drawn at the midterm, when the buzzer was still planned).

Demo video: [`demo_videos/SG6_Embedded_Jetson_Demo.mp4`](../demo_videos/SG6_Embedded_Jetson_Demo.mp4).
