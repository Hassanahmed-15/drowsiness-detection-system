# Driver Drowsiness Monitoring System

**CS477 Computer Vision, SEECS, Fall 2026, Group D1.** Final submission, release **`v1.0-final`**.

A camera watches the driver. Six sub-groups each built one stage, and the integrated system runs
all of them in one process on an NVIDIA Jetson Orin Nano 8 GB. When the driver keeps their eyes
closed, yawns repeatedly, drops their head or lets it tilt to one side, the screen shows
**DROWSINESS ALERT** and an LED plus buzzer on the Jetson's GPIO header flash and beep.

```
Camera -> SG-1 face + landmarks -> SG-2 eye state  -> SG-4 30 s window -> SG-5 decision -> screen banner
                                -> SG-3 yawn + pose ->                     (+ head down / tilt) -> GPIO pin 29 -> LED + buzzer
```

![Final pipeline](documentation/figures/fig_final_pipeline.png)

## Deliverables

| # | Deliverable | Where |
|---|---|---|
| 1 | System Engineering Document | [`documentation/system_engineering/`](documentation/system_engineering/) |
| 2 | Face-off presentation (PPT) | Attached to the [v1.0-final release](https://github.com/Hassanahmed-15/drowsiness-detection-system/releases/tag/v1.0-final) when added |
| 3 | Sub-group demo videos | [`demo_videos/`](demo_videos/) (SG1 to SG6), also attached to the release |
| 4 | Complete end-to-end demo video | [`demo_videos/Complete_End_to_End_Demo.mp4`](demo_videos/Complete_End_to_End_Demo.mp4) (live run on the Jetson, all alerts) and the raw [Jetson live run](demo_videos/Integrated_System_Jetson_Live_Run.mp4); project presentation: [`demo_videos/presentation.mp4`](demo_videos/presentation.mp4) (5.5 min walkthrough) |
| 5 | Sub-group source code | [`module_sg1/`](module_sg1/) to [`module_sg5/`](module_sg5/), [`embedded_sg6/`](embedded_sg6/) |
| 6 | Complete integrated source code | [`embedded_sg6/`](embedded_sg6/) (see [`integration/`](integration/)) |
| 7 | GitHub release | Tag [`v1.0-final`](https://github.com/Hassanahmed-15/drowsiness-detection-system/releases/tag/v1.0-final) |

Hardware alarm (LED + buzzer) wiring and behaviour: [`documentation/hardware/LED_BUZZER_ALARM.md`](documentation/hardware/LED_BUZZER_ALARM.md).
Schematics: [bench alarm circuit](documentation/figures/fig_led_buzzer_circuit.png) (used in the demo) and
[in-vehicle installation](documentation/figures/fig_vehicle_alarm_schematic.png) (24 V battery, 12 V buck, Jetson + alarm).

## Repository layout

| Folder | Sub-group | What it holds |
|---|---|---|
| [`module_sg1/`](module_sg1/) | SG-1 Face & landmarks | MediaPipe Face Landmarker pipeline: face box, 6+6 eye points, 8 lip points, head pose (solvePnP) |
| [`module_sg2/`](module_sg2/) | SG-2 Eye state | Adaptive EAR + CNN check (Config G), blink and closure events, evaluation on Eyeblink8 |
| [`module_sg3/`](module_sg3/) | SG-3 Yawn & head cues | Mouth Aspect Ratio to yawn probability, head nod / tilt cues |
| [`module_sg4/`](module_sg4/) | SG-4 Temporal analysis | 30 s sliding window: PERCLOS, blink rate, longest/current closure, yawn count |
| [`module_sg5/`](module_sg5/) | SG-5 Decision fusion | Rule-based, weighted and hybrid fusion to NORMAL / WARNING / DROWSY |
| [`embedded_sg6/`](embedded_sg6/) | SG-6 Embedded + Integration | The complete system on the Jetson Orin Nano: camera thread, SG1 to SG5, head-down/tilt alarms, display, GPIO alarm; plus the SG-6 hardware inventory and camera preview |
| [`interfaces/`](interfaces/) | all | Message schemas, mock streams and real examples between stages |
| [`datasets/`](datasets/) | all | Dataset download scripts (raw data is not committed) |
| [`evaluation/`](evaluation/) | all | Test results of the final build |
| [`documentation/`](documentation/) | all | System engineering document, hardware wiring, figures, meeting notes |
| [`demo_videos/`](demo_videos/) | all | Sub-group demos, the end-to-end demo and the project presentation |

Each sub-group's folder has its own README with set-up, interface and results.

## Run the integrated system

On the Jetson (JetPack, Python 3.10):

```bash
bash embedded_sg6/scripts/install_jetson.sh     # once: venv, packages, models, tests
cd embedded_sg6
python3 run.py --delegate gpu --gpio             # live USB camera, LED + buzzer on BOARD pin 29
python3 scripts/test_gpio.py --mode toggle --seconds 3   # check the LED + buzzer on their own
```

On a laptop (macOS / Windows / Linux), no Jetson needed:

```bash
pip install -r embedded_sg6/requirements-dev.txt
bash embedded_sg6/scripts/download_models.sh    # face_landmarker.task + SG2 CNN (SHA-256 checked)
cd embedded_sg6
python3 run.py --source 0                         # webcam
python3 run.py --replay tests/data/mock_sg1_drowsy.jsonl   # no camera: recorded landmarks
python3 -m pytest -q                              # integration tests
```

Keys in the window: `q`/`Esc` quit, `r` reset the session, `f` fullscreen.
Full guide: [`embedded_sg6/JETSON_DEPLOYMENT.md`](embedded_sg6/JETSON_DEPLOYMENT.md).

## Test status of this release

Run on 24 Dec 2026 (macOS, Python 3.12, MediaPipe 1.4, OpenCV 5.1). Details in [`evaluation/`](evaluation/).

| Suite | Result |
|---|---|
| Integrated system `embedded_sg6/tests` | 47 passed (with models downloaded) |
| SG-2 `module_sg2/tests` | 24 passed |
| SG-3 `module_sg3/tests` | 25 passed |
| SG-4 `module_sg4/tests` | 31 passed |
| Integrated replay, drowsy stream | NORMAL -> WARNING -> DROWSY, alarm raised |
| Integrated replay, alert stream and real Eyeblink8 sample | stays NORMAL, no false alarm |

## Contributors (from commit history)

| Part | GitHub accounts |
|---|---|
| SG-1 | MujtabaAhmd, tehreemfaisall (Tehreem Faisal, Mujtaba Ahmad) |
| SG-2 | Hassanahmed-15 (Hassan Ahmed) |
| SG-3 | Muhammad Sabih / sabihjil, Iqra Shakeel |
| SG-4 | MujtabaAhmd |
| SG-5 | alveenashahidd (Alveena Shahid, Abdullah Umar) |
| SG-6 | SoulX1122 |
| Integration (Jetson) | Hassanahmed-15, abdullah0x5c |

## Branches

`main` is the final integrated branch. The sub-group branches (`module_sg1` ... `module_sg5`, `embedded_sg6`)
and the Jetson branches (`deploy/jetson`, `feature/jetson-gpu-head-down-gpio`, `feature/jetson-gpio-fps-head-tilt`)
are kept for history; all of them are merged into `main`, with their commits preserved.
SG-1, SG-4 and SG-6 kept their code at the root of their branch, so on `main` it sits in their own folder.
The integrated Jetson system, built in `deploy_jetson/` on the Jetson branches, was moved into
`embedded_sg6/` for the final release, so the whole embedded system lives in one folder.
