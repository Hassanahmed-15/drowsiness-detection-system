# Orin Nano GPU, frame rate, head-down/head-tilt detection, and alerts

Target: user-confirmed Jetson Orin Nano 8 GB, JetPack 7.2.1, 3.3 V buzzer/LED.
The original installer and requirements target JetPack 6 / Python 3.10. Do not assume
that a JetPack 6 wheel fits JetPack 7. Read actual Python/L4T versions first.
These additions have not been validated on physical Jetson hardware.

## 1. GPU first

From `embedded_sg6`, using your existing working Python environment:

```bash
python scripts/check_jetson.py
python scripts/check_gpu.py --report gpu-check.json
# Prefer an actual face image to exercise the landmark network too:
python scripts/check_gpu.py --image /absolute/path/face.jpg --report gpu-face-check.json
```

The GPU check requests GPU explicitly, creates a landmarker, and performs synchronous
inference. It exits nonzero on failure and records the original exception. There is
no application-level CPU fallback. A successful run confirms the requested path
executes, not that every graph operation runs on GPU. Check the MediaPipe startup
log for the NVIDIA GL renderer/delegate and observe `tegrastats` during a camera run.
Blank-image timings exercise face detection, not the full landmark network.

MediaPipe Tasks GPU inference on Linux uses EGL/OpenGL ES (3.1+), rather than the
CUDA provider used by some other frameworks. CUDA availability or an ONNX Runtime
CUDA provider does not prove MediaPipe GPU support. Source:
[MediaPipe GPU documentation](https://ai.google.dev/edge/mediapipe/framework/getting_started/gpu_support).

If the error says GPU support was disabled at build time, use a GPU-enabled wheel
built for the board's architecture, Python ABI, and system libraries. If it mentions
EGL/context creation, inspect NVIDIA EGL installation and session/device access.
Do not install Mesa software rendering as a substitute for the NVIDIA driver.
Do not replace a working environment until a separate GPU environment passes the check.

A source-build starting point is upstream MediaPipe v0.10.23, whose
[setup.py](https://github.com/google-ai-edge/mediapipe/blob/v0.10.23/setup.py)
supports `MEDIAPIPE_DISABLE_GPU=0`. This older source is **not certified here for
JetPack 7.2.1**; its compiler/Bazel/Python dependencies must be resolved on the board.
Use the [upstream build prerequisites](https://ai.google.dev/edge/mediapipe/framework/getting_started/install),
a dedicated build venv, and Bazelisk honoring the checkout's `.bazelversion`:

```bash
git clone --branch v0.10.23 --depth 1 https://github.com/google-ai-edge/mediapipe.git /tmp/mediapipe-gpu-src
# In a dedicated build venv, install upstream requirements and build prerequisites first.
bash scripts/build_mediapipe_gpu.sh /tmp/mediapipe-gpu-src
# In the deployment GPU test venv, install the resulting ABI-compatible wheel:
python -m pip install --no-deps /absolute/path/to/built-mediapipe.whl
python scripts/check_gpu.py --image /absolute/path/face.jpg --report gpu-face-check.json
python run.py --delegate gpu --source 0
```

The installer also accepts an absolute `MEDIAPIPE_WHEEL` path, but its other pins
remain the JetPack 6 baseline. It is not a JetPack 7 migration script. The GPU source
build and target performance remain pending the board diagnostic; no speedup is claimed.

## 2. Head-down marker and alarm

The existing SG3 `head_nod` cue never affected SG5's decision. A deployment-layer
monitor now measures downward pitch relative to configurable `neutral_pitch_deg`.
Defaults: enter at 20 degrees down, release below 15 degrees, alarm after 1000 ms.
A gap over 500 ms or an invalid pose resets accumulation; upward pitch never triggers.
The overlay shows signed downward angle, duration, and HEAD DOWN ALERT.

The head-down alarm operates independently of SG4 warm-up/eye validity. It is logged
as `alarm_type: HEAD_DOWN` in SG5 and drives the same outputs as other drowsiness
alarms. Pose is retained outside SG1's face block when eye/mouth ROIs fail validation.
If landmarks disappear entirely, pitch is unknown and the head-down alarm clears;
this does not solve total face occlusion. Looking down intentionally can also trigger
it: tune and evaluate on labelled recordings before relying on the thresholds.

Set `neutral_pitch_deg` to the raw SG1 pitch with the driver upright at the actual
camera position. `pitch_down_sign: -1` follows SG1's tested synthetic convention;
verify the overlay angle increases when the real driver tilts down. Reset (`r`) clears
the timer, not the configured neutral angle. Vendor modules remain unchanged.

## 2b. Head-tilt (roll) alarm

A dozing driver's head often falls sideways towards a shoulder instead of straight
down, which the pitch-based head-down monitor does not see. `drowsy/head_tilt.py`
measures the tilt as the angle of the line through the two outer eye corners
(MediaPipe landmarks 33 and 263). That is the visible tilt itself, so it does not
depend on SG1's approximate solvePnP camera model, and turning or nodding the head
hardly changes it. It is measured on every frame with a detected face, also when SG1
marks the face invalid (for example a hand over the mouth); replayed recordings use
the first point of SG1's eye points, which are the same two corners.

Defaults (`head_tilt:` in `configs/jetson.yaml`): alarm when the head stays tilted more
than 25 degrees to either side for 1.5 s; the timer resets below 18 degrees, after a gap
of more than 0.5 s, or when no face is found. The overlay shows the signed angle, the
side (left/right shoulder, for an unmirrored camera) and the duration; the banner shows
HEAD TILT ALERT, SG5 logs `alarm_type: HEAD_TILT`, and the GPIO output switches on.
If SG5 already raised an alarm (e.g. eye closure), its alarm type is kept.

Calibrate `neutral_roll_deg` with the driver sitting upright at the real camera position
if the camera is not mounted level. The thresholds are starting values: check them on
labelled recordings, because leaning to look in a mirror also tilts the head.

## 2c. Countdown to NORMAL (top right)

During WARNING or DROWSY the window shows "NORMAL IN 23 s" in the top-right corner
(red for DROWSY, amber for WARNING): how long until the state clears **if the driver
stays alert from now on**. Past eye closures and yawns keep the state raised until they
slide out of SG4's 30 s window, so the time is computed exactly by copying SG4's current
state, feeding the copy simulated alert frames (eyes open, no yawn) and running SG5 on
each until it says NORMAL (`drowsy/recovery.py`). It is recomputed every 0.5 s and counts
down in between (under 2 ms per update on a laptop).

**Faster return to NORMAL (`recovery.release_after_s: 12`).** Waiting for old events to
leave the 30 s window can take up to 30 s, so an alert is also released after 12 s of alert
behaviour: no eye closure longer than a blink (0.5 s) and no yawn. Detection is unchanged
(SG4 keeps its 30 s window), and any new long closure or yawn brings the alert back at
once. The countdown shows whichever comes first, so it never shows more than 12 s.
Set `release_after_s: 0` to wait for the window only. If the driver closes their eyes or
yawns again, the time goes back up. It never changes the decision itself.
For a head-down or head-tilt alarm the box says RAISE / STRAIGHTEN YOUR HEAD instead,
because those alarms clear as soon as the head is upright.

## 3. Circuit: one GPIO pin, one MOSFET, LED + buzzer

One header pin switches one low-side N-channel MOSFET. The LED (with its resistor) and
the active buzzer are wired **in parallel** as the MOSFET's load, so the pin turns both
on together. Use physical **BOARD** numbers on the Orin Nano developer kit's J12 40-pin
header (default pin 29). For a third-party carrier, verify its header mapping first.
Power down before wiring. The GPIO signal is 3.3 V; never put 5 V on it.

Parts: one N-channel logic-level MOSFET with RDS(on) specified at 2.5 V gate drive
(e.g. AO3400A on a breakout; check its actual G/D/S pinout), a 1 kOhm gate resistor, a
100 kOhm gate-to-source pulldown, a 330 Ohm LED resistor, an active buzzer rated for the
load supply (3.3 V or 5 V), and a flyback diode (e.g. 1N4148) for a magnetic buzzer.
A passive buzzer needs a PWM tone and is not supported by this on/off output.

```
 load supply +V (3.3 V or 5 V) ──┬────────────────┬──────────┐
                                 │                │          │
                               330 Ω        active buzzer   diode (cathode to +V,
                                 │           +        −      magnetic buzzer only)
                                LED          │        │      │
                                 │           │        │      │
                                 └───────────┴────────┴──────┘
                                             │
                                             D (drain)
 J12 pin 29 ── 1 kΩ ──┬──────────────── G   Q1  AO3400A
                      │                      S (source)
                   100 kΩ                    │
                      │                      │
 J12 pin 6 (GND) ─────┴──────────────────────┴──── load supply GND
```

| Connection | Wiring |
| --- | --- |
| Gate | J12 pin 29 through 1 kOhm to Q1 gate; 100 kOhm from gate to source (keeps it off at boot) |
| Ground | J12 pin 6 to Q1 source and to the load supply ground |
| LED branch | +V to 330 Ohm to LED anode; LED cathode to Q1 drain |
| Buzzer branch | +V to buzzer +; buzzer − to Q1 drain |
| Magnetic buzzer diode | Across the buzzer: cathode/striped end to +V, anode to Q1 drain |

Total load current (LED about 5-10 mA + buzzer about 15-30 mA) is far below the MOSFET's
rating. Take +V from a regulated supply rated for that current, sharing ground with J12
pin 6. J12 pin 2/4 (5 V) or pin 1 (3.3 V) can power this small load after checking the
carrier power budget; never connect an external supply's positive output to a Jetson power pin.

**Pin 29 set to input in the pinmux (JetPack 7 / L4T R39, seen on our board).** If the LED
does not light although `test_gpio.py` prints `pin 29 steady`, run the test once with
`sudo -E env PATH=$PATH python scripts/test_gpio.py --seconds 2`. If it warns
`set to input in pinmux`, configure the pin as an output (lost on reboot):

```bash
sudo apt install -y busybox
sudo busybox devmem 0x2430068 w 0x8      # the value Jetson.GPIO prints for BOARD pin 29
sudo busybox devmem 0x2430068            # read back: 0x00000008
```

To apply it at every boot, create `/etc/systemd/system/pin29-gpio-output.service` with
`ExecStart=/usr/bin/busybox devmem 0x2430068 w 0x8` (`Type=oneshot`,
`WantedBy=multi-user.target`) and run `sudo systemctl enable --now pin29-gpio-output.service`.
The warning `Could not open /dev/mem for pinmux check` without sudo is harmless; the code
hides it. Do not run the monitor as root or open `/dev/mem` to normal users to silence it.

Install `Jetson.GPIO` in the runtime environment and follow NVIDIA's GPIO group/udev
setup. Configure the pin as a GPIO output in the board's pinmux; the Python library
cannot always do this. Keep pinmux warnings visible.
In-vehicle version of this circuit (24 V battery, 12 V buck converter feeding the Jetson and a
12 V LED + piezo alarm, J12 pin 7): [`documentation/hardware/LED_BUZZER_ALARM.md`, section 7](../documentation/hardware/LED_BUZZER_ALARM.md#7-in-vehicle-installation-design).
See [NVIDIA Jetson.GPIO](https://github.com/NVIDIA/jetson-gpio) and
[Orin Nano hardware layout and carrier specification](https://docs.nvidia.com/jetson/orin-nano-devkit/user-guide/latest/hardware_layout.html).

```bash
python -m pip install Jetson.GPIO
python scripts/test_gpio.py --seconds 1                      # steady on for 1 s
python scripts/test_gpio.py --mode toggle --seconds 3       # flashes at 8 Hz
python run.py --delegate gpu --gpio                          # live, alarm drives pin 29
```

Behaviour (`gpio:` in `configs/jetson.yaml`, enable with `--gpio`):

| Setting | Meaning |
| --- | --- |
| `pin: 29` | BOARD pin driving the MOSFET gate (7, 15, 29, 31, 32 or 33) |
| `mode: toggle` | during an alarm the pin toggles at `toggle_hz` (default 8 Hz: 0.06 s on / 0.06 s off; change with `--toggle-hz`), so the buzzer beeps and the LED flashes; a small ticker thread keeps the rhythm independent of the camera frame rate. `steady` keeps it on for the whole alarm |
| `trigger: alarm` | on when SG5 raises an alarm: DROWSY from eyes/yawns, HEAD_DOWN or HEAD_TILT. `warning` also switches on for WARNING |
| `active_high: true` | set `false` only for an inverted driver stage |

The output is LOW at start, LOW whenever there is no valid alarm, LOW on reset (`r`),
on normal exit, Ctrl-C and handled exceptions. The pin is set by the processing thread
straight after SG5, so drawing the window never delays it. Hard kills and power faults
cannot run Python cleanup; the 100 kOhm pulldown keeps the MOSFET off when the pin is not
driven. Older configs with `led_pin` + `buzzer_pin` still work (both pins follow the alarm).

## 4. Latency test

Use the same recorded face video and settings for repeatable runs, or camera input
for real-time throughput. Run only after the GPU diagnostic passes:

```bash
python run.py --delegate gpu --source 0 --no-display --gpio --benchmark 600 --report gpu-latency.json
python run.py --delegate cpu --source 0 --no-display --gpio --benchmark 600 --report cpu-latency.json
```

Each report excludes 30 warm-up frames and gives mean/p50/p95/p99/max host wall-clock
latency for SG1–SG5, SG1 preprocessing/inference/postprocessing, pipeline total, capture wait, GPIO update, JSONL logging
and the processing loop, plus `display_and_save_ms` (timed separately on the display thread),
`camera_fps` and `frames_not_displayed`. Live sources also report `capture_to_gpio`, from completion of OpenCV
capture to completion of the GPIO update, including application queue time. Measured
FPS excludes shutdown. Dropped frames cover the measurement interval.

These metrics overlap; do not sum them all. `total` is the sum of SG stage times.
`gpio` measures the software call (or disabled no-op), not electrical response.
`logging` measures JSONL serialization/write, not state CSV or disk persistence.
JSONL records themselves omit their own logging/full-loop timing; the benchmark JSON
contains those timings. Camera exposure, driver/USB buffers, actual display scanout,
and physical buzzer/LED response require external measurement. A logic analyser or
oscilloscope can measure GPIO transition; a photodiode/microphone can measure physical
response. The 1000 ms head-down and 1500 ms head-tilt holds are intentional detection delays,
separate from processing latency. Replay runs do not measure MediaPipe or camera performance.

## 5. Frame rate: from 15 fps towards the camera's 30 fps

At 15 fps every frame takes about 66 ms. The old main loop ran capture hand-off,
MediaPipe, SG1-SG5, drawing and `imshow` one after another on one thread, so their times
added up, and a UVC webcam in dim light can itself fall to exactly 15 fps. The changes:

| Change | Where | Effect |
| --- | --- | --- |
| Processing and display on separate threads | `run.py` | The processing thread (MediaPipe → SG1-SG5 → GPIO) no longer waits for drawing and `imshow`; the window shows the newest result. Frame time becomes the slowest stage instead of the sum of all stages |
| Camera keeps its frame rate in dim light | `drowsy/camera.py`, `camera.fixed_framerate` | Sets the UVC control `exposure_dynamic_framerate=0` (or `exposure_auto_priority=0` on older kernels) with `v4l2-ctl`, so auto-exposure cannot halve the frame rate. Needs `sudo apt install v4l-utils`; the result is printed in the start-up line |
| GPU delegate in the Jetson config | `configs/jetson.yaml` | `landmarks.delegate: gpu`, since `scripts/check_gpu.py` passed on the board |
| RGBA input for the GPU | `drowsy/landmarks.py`, `landmarks.input_format: auto` | MediaPipe's GPU path works on 4-channel images; it now gets RGBA directly instead of converting RGB on the CPU every frame. Landmarks are identical (measured: 0.00 px difference) |
| Optional smaller MediaPipe input | `landmarks.input_scale` / `--input-scale` | Shrinks only the image given to MediaPipe (0.5 = a quarter of the pixels to convert and upload). SG1 still uses the full frame for pixel positions and eye/mouth crops. Off by default (1.0) |
| No duplicate SG1 work | `drowsy/landmarks.py` | The driver face is found once per frame instead of twice, and SG1's head pose is reused instead of running `solvePnP` a second time |
| OpenCV threads capped | `performance.opencv_threads: 2` | OpenCV's thread pool no longer competes with MediaPipe, the camera and display threads |
| Cheaper overlay | `drowsy/display.py` | No frame copy and no float conversion when darkening the text strip |

None of this changes a detection result: the same frames give the same SG1-SG5 output.
These changes have **not been timed on the Jetson yet**. Measure on the board:

```bash
sudo apt install v4l-utils
sudo bash scripts/jetson_performance.sh --apply        # MAXN SUPER + jetson_clocks
v4l2-ctl -d /dev/video0 --list-formats-ext             # MJPG 640x480 30 fps must be listed
python run.py --source 0 --benchmark 600 --report bench-display.json            # with the window
python run.py --source 0 --no-display --benchmark 600 --report bench-headless.json
sudo tegrastats --interval 500                         # in a second terminal: GR3D_FREQ = GPU load
```

Read the report like this:

| What the report shows | Bottleneck | What to do |
| --- | --- | --- |
| `camera_fps` about 15 | the camera | more light on the driver's face; check the start-up line says `exposure_dynamic_framerate=0`; confirm `fourcc MJPG` (YUYV at 640x480 is often limited to 15 fps over USB 2) |
| `camera_fps` about 30, `end_to_end_fps` about 15, `stages_ms.sg1` about 60 | MediaPipe | check `tegrastats` shows GR3D activity; compare `--delegate cpu` (XNNPACK on the 6 Arm cores is sometimes as fast as the GPU for this small model because of the CPU→GPU image upload) and keep the faster one |
| `end_to_end_fps` near `camera_fps` but the window looks slow | display only | `display_and_save_ms` in the report; this no longer slows detection or the GPIO alarm |
| `stages_ms.sg1_preprocess` or `sg1_inference` high with the GPU delegate | image conversion / upload | try `--input-scale 0.75`, then `0.5`, and keep the smallest that still gives the same alerts on your recordings (see the accuracy table below) |
| `stages_ms.sg2` high on closed-eye frames | SG2 CNN check | it only runs when EAR already says closed; leave it on the CPU |

Accuracy cost of `input_scale`, measured on a 360-frame face clip (MediaPipe CPU, macOS),
compared with the full 640x480 input:

| `input_scale` | Landmark difference | EAR difference | Head-tilt difference | Alerts on the test clip |
| --- | --- | --- | --- | --- |
| 1.0 (default) | reference | reference | reference | reference |
| 0.75 (480x360) | 0.24 px | 0.0018 | 0.03 deg | identical |
| 0.5 (320x240) | 0.73 px | 0.0026 | 0.05 deg | identical |

SG2's closed-eye EAR threshold is about 0.13, so these differences are small, but check
blink/closure detection on real driver recordings before using a smaller scale. On the
CPU delegate a smaller input does not save time (the model cost stays the same); the
saving is only in the GPU path's image conversion and upload.

The processing rate can never be higher than the camera's frame rate. If MediaPipe is
fast enough and the camera lists 60 fps at 640x480 (`v4l2-ctl --list-formats-ext`), set
`camera.fps: 60`.

`end_to_end_fps` is now the processing rate, which is what the drowsiness timers and
the GPIO alarm run at; `frames_not_displayed` counts results the window skipped because a
newer one was ready.

Optional, untested: decode MJPEG with the Jetson's hardware decoder instead of the CPU by
passing a GStreamer pipeline as the source (needs JetPack's OpenCV, which has GStreamer):

```bash
python run.py --source "v4l2src device=/dev/video0 io-mode=2 ! image/jpeg,width=640,height=480,framerate=30/1 ! nvv4l2decoder mjpeg=1 ! nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! appsink drop=1 max-buffers=1"
```
