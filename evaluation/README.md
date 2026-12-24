# Evaluation of the final build (v1.0-final)

Measured on 24 Dec 2026 on a MacBook (macOS, Python 3.12.13, MediaPipe 1.4.0, OpenCV 5.1.0,
onnxruntime 1.32.0), from a clean clone of `main` with the models fetched by
`deploy_jetson/scripts/download_models.sh` (SHA-256 checked).

## Automated tests

| Suite | Command (from the folder) | Result |
|---|---|---|
| Integrated system | `cd deploy_jetson && python -m pytest -q` | **47 passed** with the models downloaded (46 passed, 1 skipped without them) |
| SG-2 eye state | `cd module_sg2 && python -m pytest tests -q` | **24 passed** |
| SG-3 yawn / head cues | `cd module_sg3 && python -m pytest -q` | **25 passed** |
| SG-4 temporal analysis | `cd module_sg4 && python -m pytest -q` | **31 passed** |

SG-1, SG-5 and SG-6 have no pytest suite; SG-1 and SG-5 are covered inside the integrated tests
(their code is vendored in `deploy_jetson/vendor/`), SG-6 is a hardware inventory run on the board.

## End-to-end runs of the integrated pipeline

`python run.py --replay <stream> --no-display --state-csv states.csv` runs SG-1 records through
SG-2, SG-3, SG-4 and SG-5 exactly as on the camera path. State changes logged:

| Stream | Frames | State changes (time) | Result |
|---|---|---|---|
| `tests/data/mock_sg1_drowsy.jsonl` (synthetic drowsy driver) | 1800 | NORMAL (5.0 s) -> WARNING (14.8 s) -> NORMAL (27.2 s) -> WARNING (31.5 s) -> **DROWSY, alarm** (32.5 s, longest closure 1500 ms) -> NORMAL (45.0 s) -> **DROWSY, alarm** (47.5 s, closure 2000 ms) | alarm raised as expected |
| `tests/data/mock_sg1_alert.jsonl` (synthetic alert driver) | 1800 | NORMAL from 5.0 s to the end (PERCLOS 0.05) | no false alarm |
| `tests/data/eb8_09_real_sg1.jsonl` (real Eyeblink8 video 9, SG-1 landmarks) | 600 | NORMAL from 5.0 s to the end (8 normal blinks, PERCLOS 0.03) | no false alarm |

A video-file run (`--source <video> --delegate cpu --benchmark 150`) also completed through all stages.
The first 5 s are SG-4's warm-up, so no state is given before then.

## Live run on the Jetson Orin Nano

[`demo_videos/Integrated_System_Jetson_Live_Run.mp4`](../demo_videos/Integrated_System_Jetson_Live_Run.mp4)
(7 Dec 2026, USB camera 640x480, CPU delegate): NORMAL while alert, DROWSINESS ALERT after eye
closure and yawns; the overlay shows about 15.5 fps processed, landmarks about 36 ms per frame,
0 dropped frames. Later work on `feature/jetson-gpio-fps-head-tilt` (threaded camera / processing /
display, GPU delegate input, head-tilt alarm, GPIO LED + buzzer) is in this release; how to
measure its frame rate and latency on the board is in
[`deploy_jetson/HARDWARE_AND_GPU.md`](../deploy_jetson/HARDWARE_AND_GPU.md#4-latency-test).

## Module results

| Module | Headline result | Details |
|---|---|---|
| SG-1 | End-to-end landmark latency per configuration | [`module_sg1/midterm/latency.md`](../module_sg1/midterm/latency.md) |
| SG-2 | Closed-eye F1 **0.947** (95% range 0.93-0.96), blink F1 0.951, 21 false alarms on 5 held-out Eyeblink8 test videos (Config G) | [`module_sg2/README.md`](../module_sg2/README.md#current-performance) |
| SG-3 | 25/25 code tests | [`module_sg3/README.md`](../module_sg3/README.md) |
| SG-4 | Window features checked against mock ground truth, parameter sweep | [`module_sg4/README.md`](../module_sg4/README.md) |
| SG-5 | Hybrid fusion 6/6 basic and 8/8 borderline test cases, about 1.7 µs per decision | [`module_sg5/README.md`](../module_sg5/README.md#results) |
