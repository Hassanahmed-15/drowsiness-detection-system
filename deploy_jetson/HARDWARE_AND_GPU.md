# Orin Nano GPU, head-down detection, and alerts

Target: user-confirmed Jetson Orin Nano 8 GB, JetPack 7.2.1, 3.3 V buzzer/LED.
The original installer and requirements target JetPack 6 / Python 3.10. Do not assume
that a JetPack 6 wheel fits JetPack 7. Read actual Python/L4T versions first.
These additions have not been validated on physical Jetson hardware.

## 1. GPU first

From `deploy_jetson`, using your existing working Python environment:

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

## 3. Circuit: two low-side MOSFET switches

Use physical **BOARD** numbers on the Orin Nano developer kit's J12 40-pin header.
For a third-party carrier, verify its header mapping first. Power down before wiring.
The GPIO signals are 3.3 V; never put 5 V on them.

Parts: two N-channel logic-level MOSFETs with RDS(on) specified at 2.5 V gate drive
(e.g. AO3400A on suitable breakouts; check the actual G/D/S pinout), two 1 kOhm gate
resistors, two 100 kOhm gate-to-source pulldowns, one 330 Ohm LED resistor, an active
3.3 V buzzer, and a flyback diode for a magnetic buzzer. These circuits assume a bare
LED and a two-terminal active buzzer; a passive buzzer requires PWM and is not supported
by this on/off driver. A module with an input pin needs its own input specification.

| Connection | Wiring |
| --- | --- |
| Ground | J12 pin 6 to both MOSFET sources and supply ground |
| LED control | J12 pin 29 through 1 kOhm to Q1 gate; 100 kOhm from gate to source |
| LED load | 3.3 V supply to 330 Ohm resistor to LED anode; LED cathode to Q1 drain |
| Buzzer control | J12 pin 31 through 1 kOhm to Q2 gate; 100 kOhm from gate to source |
| Buzzer load | 3.3 V supply to buzzer +; buzzer − to Q2 drain |
| Magnetic buzzer diode | Across buzzer: cathode/striped end to +3.3 V, anode to Q2 drain |

Use a regulated 3.3 V load supply rated for the buzzer current, sharing ground with
J12 pin 6. Do not connect the external supply's positive output to a Jetson power pin.
The board's J12 pin 1 is an alternative 3.3 V source only after checking total load
against the carrier power budget. GPIO pins carry only the MOSFET gate signal.
For an LED assembly with a built-in resistor, follow its rated supply specification.

Install `Jetson.GPIO` in the runtime environment and follow NVIDIA's GPIO group/udev
setup. Configure pins 29 and 31 as GPIO outputs in the board's pinmux; the Python
library cannot always perform this configuration. Keep pinmux warnings visible.
See [NVIDIA Jetson.GPIO](https://github.com/NVIDIA/jetson-gpio) and
[Orin Nano hardware layout and carrier specification](https://docs.nvidia.com/jetson/orin-nano-devkit/user-guide/latest/hardware_layout.html).

```bash
python -m pip install Jetson.GPIO
python scripts/test_gpio.py --seconds 1
python run.py --delegate gpu --gpio
```

Both outputs turn on for a valid alarm, off otherwise, and off on normal exit,
Ctrl-C or handled exceptions. Hard kills/power faults cannot guarantee Python cleanup.
The pulldowns keep gates low when GPIOs are not driven. GPIO remains disabled by default;
`--gpio` explicitly enables it, including during replay.

## 4. Latency test

Use the same recorded face video and settings for repeatable runs, or camera input
for real-time throughput. Run only after the GPU diagnostic passes:

```bash
python run.py --delegate gpu --source 0 --no-display --gpio --benchmark 600 --report gpu-latency.json
python run.py --delegate cpu --source 0 --no-display --gpio --benchmark 600 --report cpu-latency.json
```

Each report excludes 30 warm-up frames and gives mean/p50/p95/p99/max host wall-clock
latency for SG1–SG5, SG1 preprocessing/inference/postprocessing, pipeline total, capture wait, GPIO update, display/save, JSONL logging,
and full loop. Live sources also report `capture_to_gpio`, from completion of OpenCV
capture to completion of the GPIO update, including application queue time. Measured
FPS excludes shutdown. Dropped frames cover the measurement interval.

These metrics overlap; do not sum them all. `total` is the sum of SG stage times.
`gpio` measures the software call (or disabled no-op), not electrical response.
`logging` measures JSONL serialization/write, not state CSV or disk persistence.
JSONL records themselves omit their own logging/full-loop timing; the benchmark JSON
contains those timings. Camera exposure, driver/USB buffers, actual display scanout,
and physical buzzer/LED response require external measurement. A logic analyser or
oscilloscope can measure GPIO transition; a photodiode/microphone can measure physical
response. The 1000 ms head-down hold is an intentional detection delay, separate from
processing latency. Replay runs do not measure MediaPipe or camera performance.
