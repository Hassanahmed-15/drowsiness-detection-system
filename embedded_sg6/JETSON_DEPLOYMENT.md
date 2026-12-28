# Driver Drowsiness Monitor: NVIDIA Jetson deployment guide

Folder `embedded_sg6/` on `main` (developed on branch `deploy/jetson`, merged into SG-6 for the final release). This runs the team's five modules as one live system on the Jetson Orin Nano:

```
USB camera ─► SG1 face & landmarks ─┬─► SG2 eye state & blinks ─┐
  (thread,       (MediaPipe, once    └─► SG3 yawn & head cues ───┴─► SG4 30 s window ─► SG5 decision ─► on-screen alert
   newest frame)   per frame)
```

The module code is in `vendor/`, copied **unchanged** from each module branch (commits and file hashes in [`vendor/VENDORED.md`](vendor/VENDORED.md), checked by a test). No module's detection logic, thresholds or model was changed. Everything new is in `drowsy/`, `run.py`, `configs/` and `scripts/`.

---

## 1. Target hardware and software

Recorded by SG6's `embedded_sg6/reports/hardware_report.json` (28 Oct 2026):

| Item | Value |
|---|---|
| Board | NVIDIA Jetson Orin Nano Engineering Reference Developer Kit **Super**, 8 GB |
| Jetson Linux | **L4T R36.4.7** (JetPack 6.2.x line), kernel 5.15.148-tegra |
| OS / Python | Ubuntu 22.04.5 LTS, **Python 3.10.12** (`/usr/bin/python3`) |
| OpenCV | **4.5.4** (Ubuntu `python3-opencv`), GStreamer YES, CUDA no |
| CUDA / TensorRT | `nvidia-jetpack` not installed, `nvcc` not on PATH. **Not needed** (section 7) |
| Camera | A4tech FHD 1080P PC Camera (USB, UVC) on `/dev/video0` (`/dev/video1` is the same device) |
| Memory / disk | 7.8 GB RAM + 3.9 GB swap; 29 GB free |
| Display | monitor on the Jetson desktop (the alert is on-screen only) |

Requirements: about 1 GB of disk for the venv and models, internet for the one-time install, and a user in the `video` group (the default `sanan` user already is).

## 2. What was added, and why

| Added | Why |
|---|---|
| **One shared landmark stage** (`drowsy/landmarks.py`) | SG1, SG2's tools and SG3's front end each created their own MediaPipe landmarker. Running it once per frame and sharing the result costs one third to one half as much. The SG1 face block is built by SG1's own `build_sg1_packet()`. |
| `face.mouth_inner_pts` (extra field) | SG3's yawn measure needs **8 inner-lip points**; SG1's V1 `mouth_pts` has 4 outer points, so SG3 rejected every frame (`mouth_valid` false on 3,242 / 3,242 frames). The 8 points use SG3's own landmark indices (`78, 82, 13, 312, 308, 317, 14, 87`). SG1's V1 fields are untouched. |
| SG1 → SG2 adapter | SG1 nests the face block under `face`; SG2 reads it at the top level and otherwise returns `unknown` on every frame **without an error**. |
| SG1 → SG3 head-pose sign: `sg3.pitch_down_sign: -1` | SG1's solvePnP reports head-down as **negative** pitch; SG3 expects positive. Measured on 300 real frames: SG1 mean pitch −13.1°, SG3 +13.1° on the same landmarks. Without the setting, `head_nod` would fire when the head goes **up**. This uses SG3's own config option. |
| SG2 + SG3 → SG4 adapter | Field names differ (`eye_valid`/`eye_state` vs `eyes_valid`/`eyes_closed`). SG4 → SG5 already match. |
| Live camera input (`drowsy/camera.py`) | SG1 only read video files and timed frames from the file's FPS. Live sources now use a reader thread that always hands over the newest frame (no backlog), MJPG at 640×480, and monotonic capture timestamps. |
| On-screen alert (`drowsy/display.py`) | SG5 sets `alarm_flag` but nothing showed it. The banner shows SG5's state as SG5 decides it; DROWSY also flashes a red border. |
| Portable config and paths | All paths are relative to `embedded_sg6/`; no `/home/...` paths, and no model download at run time. |

## 3. Install (once, on the Jetson)

```bash
git clone https://github.com/Hassanahmed-15/drowsiness-detection-system.git
cd drowsiness-detection-system            # main has the complete system
bash embedded_sg6/scripts/install_jetson.sh
```

The script:
1. `apt install python3-venv python3-pip python3-opencv v4l-utils` (needs sudo)
2. creates `embedded_sg6/.venv` with `--system-site-packages`, so `import cv2` is the **system** OpenCV
3. `pip install -r requirements-jetson.txt` (NumPy < 2, PyYAML, onnxruntime 1.23.2, pandas < 2.3, MediaPipe's runtime dependencies), then `pip install --no-deps mediapipe==1.1.0`
4. checks imports, downloads and SHA-256-checks the models, runs the test suite (expect `13 passed`)

Why these pins:
- **No pip OpenCV.** MediaPipe's wheel depends on `opencv-contrib-python`. Installed into the venv it would shadow the system OpenCV, and its build has no GStreamer. The script installs MediaPipe with `--no-deps` and removes any pip OpenCV.
- **NumPy < 2.** The Ubuntu OpenCV 4.5.4 is compiled against NumPy 1.x; with NumPy 2 `import cv2` fails.
- **onnxruntime 1.23.2** is the newest CPU wheel on PyPI for Python 3.10 on aarch64 (SG2's finding).
- **MediaPipe 1.1.0** is the version SG2 confirmed has a `manylinux_2_28_aarch64` wheel. Newer versions also have one; to try another: `MEDIAPIPE_VERSION=1.2.3 bash embedded_sg6/scripts/install_jetson.sh`.

Check the result at any time:

```bash
embedded_sg6/.venv/bin/python embedded_sg6/scripts/check_jetson.py --camera 0
```

## 4. Models

`bash embedded_sg6/scripts/download_models.sh` (run by the installer) places, and verifies:

| File | Source | SHA-256 |
|---|---|---|
| `models/face_landmarker.task` (3.6 MB) | SG1's committed copy on `module_sg1` (MediaPipe Face Landmarker, float16, 478 points) | `64184e22…0bc9ff` |
| `models/eye_state_cnn_v2.onnx` (285 KB) | release `sg2-models-v2` (SG2 primary Config G). Input `eye` float32 (N,1,32,32), output `closed_logit` (N,1) | `e819f475…ee955` |

No conversion is done. The models run exactly as the modules were evaluated.

## 5. Camera

USB (default): `camera.source: "0"` in `configs/jetson.yaml`, 640×480, 30 fps, MJPG.

```bash
v4l2-ctl --list-devices                     # which /dev/videoN is the camera
v4l2-ctl -d /dev/video0 --list-formats-ext  # MJPG 640x480 30 fps should be listed
```

- If `/dev/video0` gives no frames, try `--source 1`.
- If the camera does not offer MJPG at 640×480, set `fourcc: YUYV` (YUYV at 30 fps can exceed USB 2.0 bandwidth at higher resolutions).
- CSI camera: `--source csi` (or `csi:1`) uses `nvarguscamerasrc`. Any full GStreamer pipeline ending in `appsink` also works as the source.
- Mount the camera in front of the driver at about face height, with even light on the face. SG2's thresholds were tuned on near-frontal faces.

## 6. Run

From the Jetson desktop (terminal on the Jetson's own monitor):

```bash
bash embedded_sg6/scripts/run.sh                 # window + on-screen alert
bash embedded_sg6/scripts/run.sh --fullscreen
bash embedded_sg6/scripts/run.sh --source 1      # another camera
```

Over SSH with the desktop logged in, `run.sh` shows the window on the Jetson's monitor (`DISPLAY=:0`). Without a display, `--no-display` prints every state change in the terminal.

Keys: `q`/`Esc` quit, `r` reset (new driver: restarts SG2's per-driver EAR calibration and SG4's window), `f` fullscreen.

What the screen shows:

| Banner | Meaning |
|---|---|
| grey `CALIBRATING...` | first ~5 s: SG4 warm-up (SG4 `warmup_ms` 5000), no decision yet |
| grey `NO FACE DETECTED` / `LOW FACE VISIBILITY` | SG5 refuses to decide: less than 70% of the window had valid eye data |
| green `NORMAL`, amber `WARNING: SIGNS OF FATIGUE` | SG5 state |
| red `DROWSINESS ALERT` + flashing red border | SG5 `DROWSY` (`alarm_flag` true) |

SG5's DROWSY rule (unchanged): PERCLOS ≥ 0.35, or a closure ≥ 1.5 s in the last 30 s, or a current closure ≥ 2 s, or ≥ 3 yawns in the window. Because SG4's window is 30 s, the alert stays on for up to 30 s after a long closure. That is the modules' design, not added smoothing.

No camera? `python3 run.py --replay tests/data/mock_sg1_drowsy.jsonl` replays SG2's scripted drowsy driver (recorded landmarks, drawn as a schematic face): NORMAL, then WARNING after the 1.2 s closure (about 15 s), then DROWSINESS ALERT at about 32.5 s. Add `--save demo.mp4` to any run to record what the window shows.

Other options: `--sg2-config vendor/sg2/configs/backup.yaml` (SG2 backup, no CNN), `--sg5-method rules` (SG5 backup), `--state-csv reports/states.csv` (state changes only, no images), `--records reports/frames.jsonl` (every stage's per-frame output). The system never saves camera images.

## 7. Performance

### Where the time goes

| Stage | Dev machine, measured (x86-64 VM, Python 3.13, MediaPipe 0.10.32, 1000×650 video, 900 frames) | Jetson |
|---|---|---|
| SG1 landmarks (MediaPipe, CPU) | mean 11.5 ms, p95 16.7 ms | **not measured yet** |
| SG2 (adaptive EAR + CNN check) | 0.56 ms | not measured |
| SG3 + SG4 + SG5 | 0.11 ms | not measured |
| End to end | 12.2 ms mean (77 fps from a file) | not measured |

MediaPipe on the CPU is about 95% of the work. On the Jetson the camera's 30 fps is the target; measure with:

```bash
bash embedded_sg6/scripts/run.sh --no-display --benchmark 600 --report reports/bench_jetson.json
```

The report records the board, versions, camera mode, per-stage mean/p50/p95/max and dropped camera frames.

### Speed-ups applied (none changes a detection result)

- **One landmark model per frame** instead of one per module.
- **`max_faces: 1`** (SG1's module default is 3). With fewer faces in view than `num_faces`, MediaPipe runs its face detector on every frame instead of only tracking. With one driver in view, 1 gives the same face. Set it back to 3 if passengers are visible; SG1's driver selection (largest face inside `driver_region`) is still applied.
- **Threaded capture, newest frame only**: a slow frame never builds a queue, so the alert reacts to the current image.
- **640×480 MJPG**: decoding is cheap and landmark cost does not grow with a 1080p frame.
- **SG2's CNN runs only when EAR says "closed"** (SG2's design), single-threaded ONNX Runtime.
- **Power mode**: `sudo bash embedded_sg6/scripts/jetson_performance.sh --apply` sets MAXN SUPER (`nvpmodel -m 2` on Orin Nano) and runs `jetson_clocks`. Keep the fan connected.

### TensorRT / FP16: assessed, not applied

- **Face Landmarker**: a TFLite model inside MediaPipe's `.task` bundle, run by MediaPipe (XNNPACK on the CPU). TensorRT would mean extracting and converting MediaPipe's internal graph and re-implementing its pre/post-processing and tracking. That is a different face pipeline from the one SG1 evaluated, so it was not done. MediaPipe's own GPU delegate (`landmarks.delegate: gpu`) exists but is untested on the Jetson. Try it only after the CPU benchmark, and compare results.
- **SG2 CNN**: 72k parameters, 2 × 32×32 crops, 0.46 ms on a laptop CPU (SG2), and only on frames where EAR already says closed. GPU launch and copy overhead would exceed the compute saved. FP16 could also move P(closed) around SG2's tuned 0.525 threshold. If you still want it: install JetPack's CUDA/TensorRT (`sudo apt install nvidia-jetpack`) and `onnxruntime-gpu` from `https://pypi.jetson-ai-lab.io/jp6/cu126`, then compare against the CPU results on SG2's test videos. NVIDIA lists a known L4T 36.4.7 issue ("unable to allocate CUDA0 buffer" after package updates), which is one more reason the default stays on the CPU.

## 8. Testing and validation

### Verified on the development machine (not the Jetson)

| Check | Result |
|---|---|
| Original module test suites | SG2 24/24, SG3 25/25, SG4 31/31 passed; SG5 evaluation 8/8 (hybrid and rules) |
| Integration tests (`python -m pytest embedded_sg6/tests -q`) | 13 passed |
| SG2 inside the pipeline == SG2 alone (primary and backup) | identical records on 600 real frames; 8/8 annotated blinks |
| SG2's scripted drowsy driver (closures 1.2 s, 2.0 s, 2.8 s) | DROWSY + `alarm_flag` 1.5 s into the 2.0 s closure (32–33 s) |
| SG2's scripted alert driver | never DROWSY |
| Synthetic yawns (3 × 2.5 s, MAR 0.9) | SG4 counts 3, SG5 → DROWSY |
| Head pitched down (SG1's own 3D model, projected) | `head_nod` with the deployed sign, not with SG3's default |
| Full pipeline on a real video (3,242 frames) | runs; on all 1,200 face-valid frames `mouth_valid` is true, closed-mouth MAR ≈ 0.01, no false yawns or head cues |
| Install/run scripts | `bash -n` syntax check; all Python parsed with Python 3.10 grammar |
| Model download | both files fetched and SHA-256 verified |

### Not verified: needs the physical Jetson

- `install_jetson.sh` end to end on L4T 36.4.7. In particular: MediaPipe 1.1.0 importing with NumPy 1.x and the system OpenCV, and onnxruntime 1.23.2.
- Python 3.10 at run time (this machine has 3.11–3.13; the code uses no 3.11+ features).
- Live USB capture with MJPG at 640×480 / 30 fps.
- Frame rate, latency, CPU/memory use and temperature on the board.
- A real yawn and a real nod on camera (tested so far with synthetic signals only).
- Fullscreen window and the alert's visibility on the actual monitor.

### Live-camera checklist on the Jetson

1. `python embedded_sg6/scripts/check_jetson.py --camera 0` → `RESULT: ready`, about 30 fps measured.
2. `bash embedded_sg6/scripts/run.sh --benchmark 600 --report reports/bench_jetson.json`. Record `end_to_end_fps`, SG1 p95 and `camera_frames_dropped`. Target: SG1 p95 under 33 ms.
3. Start the monitor and sit normally for 10 s: `CALIBRATING...` for about 5 s, then `NORMAL`; eye outlines green, blinks turn them red briefly.
4. Normal blinking for 1 minute: stays `NORMAL` (note any `WARNING`/`DROWSY`).
5. Close your eyes for about 3 s: `DROWSINESS ALERT` while still closed, about 1.5 s into the closure (longest closure ≥ 1.5 s); it may stay on for up to 30 s afterwards (window design).
6. Three wide yawns (about 2 s each, ≥ 3 s apart) within 30 s: yawn count reaches 3, then `DROWSY`.
7. Nod the head down: `cues head_nod` appears in the status line. Head up must **not** show it.
8. Turn away or leave the frame: `NO FACE DETECTED` / `LOW FACE VISIBILITY` within a few seconds, and no alarm.
9. Repeat 3–5 with glasses, dim light and a niqab if relevant (lower `landmarks.face_conf_min` to 0.2 if the face is lost too often; SG2's occlusion results).
10. Run for 30 minutes: no slowdown, no growth in memory (`tegrastats`), temperature stable.
11. Commit `reports/bench_jetson.json` and the observations to `embedded_sg6/reports/`.

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| `ImportError: numpy.core.multiarray failed to import` / `cv2` fails after install | NumPy 2 got installed: `pip install "numpy<2"` in the venv |
| `check_jetson.py`: OpenCV comes from `.venv` | `pip uninstall opencv-python opencv-contrib-python opencv-python-headless` |
| MediaPipe import fails with a missing module | `pip install <module>`, except any `opencv*` package |
| `mediapipe==1.1.0` not found for this platform | try `MEDIAPIPE_VERSION=1.2.3` (also has an aarch64 wheel) |
| `could not open video source '0'` | `v4l2-ctl --list-devices`; try `--source 1`; check `groups` contains `video`; close other apps using the camera |
| Camera opens but about 15 fps | low light makes UVC cameras lengthen exposure; add light, or check `v4l2-ctl -d /dev/video0 --list-formats-ext` and the `fourcc` setting |
| Window does not appear / `cannot open display` | run from the Jetson desktop, or `export DISPLAY=:0`; otherwise use `--no-display` |
| Always `LOW FACE VISIBILITY` | face too small, off-centre or too dark; check the eye outlines are drawn; lower `face_conf_min` |
| `[sg2] CNN check unavailable ... falling back` | `models/eye_state_cnn_v2.onnx` missing or onnxruntime not installed: run `download_models.sh`; the system keeps working with SG2's backup method |
| Low FPS | apply `jetson_performance.sh --apply`; keep `max_faces: 1`, 640×480; check `tegrastats` for throttling |

## 10. Open items for the team

- SG1 V1 interface: decide whether `mouth_inner_pts` (8 inner-lip points) becomes part of SG1's official output, and agree the head-pose sign with SG3 (the spec leaves it open, D-01).
- SG1 rounds eye points to whole pixels (`int()`), while SG2 tuned its thresholds on sub-pixel points from its own landmark tool. This changes EAR slightly; compare on SG2's test videos before relying on the exact thresholds.
- SG4 and SG5 thresholds are placeholders by their own READMEs; tune them on labelled drives.
- `main` still holds only READMEs; the module branches and this branch need review and merging.
