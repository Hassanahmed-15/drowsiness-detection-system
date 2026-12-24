# Hardware alarm: LED + buzzer on the Jetson GPIO

When the system decides the driver is drowsy, an LED flashes and a buzzer beeps, on top of the
red banner on the screen. Both are driven from **one GPIO pin** of the Jetson Orin Nano through
**one N-channel MOSFET**. The LED and the buzzer are wired in parallel as the MOSFET's load, so
the pin switches both together.

Code: [`deploy_jetson/drowsy/gpio_alert.py`](../../deploy_jetson/drowsy/gpio_alert.py) ·
settings: `gpio:` in [`deploy_jetson/configs/jetson.yaml`](../../deploy_jetson/configs/jetson.yaml) ·
stand-alone test: [`deploy_jetson/scripts/test_gpio.py`](../../deploy_jetson/scripts/test_gpio.py) ·
full engineering notes (GPU, latency, pinmux): [`deploy_jetson/HARDWARE_AND_GPU.md`](../../deploy_jetson/HARDWARE_AND_GPU.md).

![LED + buzzer circuit](../figures/fig_led_buzzer_circuit.png)

## 1. When it goes off

| Event | Source | GPIO |
|---|---|---|
| **DROWSY**: long eye closures / high PERCLOS / repeated yawns | SG-4 window features fused by SG-5 | on (flash + beep) |
| **HEAD_DOWN**: head pitched down more than 20° for 1 s | `drowsy/head_down.py` | on |
| **HEAD_TILT**: head rolled more than 25° to one side for 1.5 s | `drowsy/head_tilt.py` | on |
| WARNING | SG-5 | off by default (`trigger: warning` switches it on here too) |
| NORMAL, no face, invalid decision | | off |

With the default `mode: toggle` the pin switches at **8 Hz** during an alarm (0.06 s on, 0.06 s off),
so the buzzer beeps and the LED flashes. A small ticker thread keeps that rhythm, so it does not
depend on the camera frame rate. `mode: steady` keeps both on for the whole alarm instead.

The pin is set by the processing thread straight after SG-5, so drawing the window never delays
the alarm. It is driven **LOW** at start, whenever there is no valid alarm, on reset (`r`), on normal
exit, on Ctrl-C and on handled exceptions. If Python is killed, the 100 kΩ pull-down keeps the
MOSFET off.

## 2. Parts

| Part | Value / example | Why |
|---|---|---|
| Q1 | N-channel logic-level MOSFET, RDS(on) rated at 2.5 V gate drive, e.g. **AO3400A** breakout | the GPIO pin gives only 3.3 V and a few mA |
| Gate resistor | 1 kΩ | limits the gate charging current from the pin |
| Gate pull-down | 100 kΩ, gate to source | keeps the MOSFET off at boot and when the pin is not driven |
| LED resistor | 330 Ω | about 5 to 10 mA through the LED |
| Buzzer | **active** buzzer rated for the supply (3.3 V or 5 V) | an active buzzer beeps on DC; a passive one would need PWM, which this output does not do |
| Flyback diode | 1N4148 across the buzzer | only for a magnetic buzzer |

Total load is about 20 to 40 mA, far below the MOSFET's rating.

## 3. Wiring (Orin Nano developer kit, J12 40-pin header, BOARD numbering)

Power the Jetson down before wiring. **The GPIO is 3.3 V logic: never connect 5 V to pin 29.**

| From | To |
|---|---|
| J12 **pin 29** (GPIO out) | 1 kΩ, then the MOSFET **gate** |
| MOSFET gate | 100 kΩ to the MOSFET **source** |
| J12 **pin 6** (GND) | MOSFET **source** and supply ground |
| +V (J12 pin 1 = 3.3 V, or pin 2/4 = 5 V) | 330 Ω, then LED anode; LED cathode to MOSFET **drain** |
| +V | buzzer **+**; buzzer **−** to MOSFET **drain** |
| (magnetic buzzer only) | diode across the buzzer, cathode (striped end) to +V |

Pin 29 is the default. Pins 7, 15, 31, 32 and 33 are also accepted (`gpio.pin` or `--pin` in the test script).
On a third-party carrier board, check its header mapping first.

## 4. Software set-up and test

```bash
cd deploy_jetson
python -m pip install Jetson.GPIO                         # inside the project venv
python scripts/test_gpio.py --seconds 1                   # LED + buzzer steady on for 1 s
python scripts/test_gpio.py --mode toggle --seconds 3     # flash + beep at 8 Hz
python run.py --delegate gpu --gpio                       # live system, alarm drives pin 29
python run.py --delegate gpu --gpio --toggle-hz 4         # slower blink
python run.py --replay tests/data/mock_sg1_drowsy.jsonl --gpio   # alarm from recorded data, no camera
```

The start-up line shows the GPIO state, for example `GPIO pin 29 toggle 8 Hz`.

**If the LED stays dark although the test prints `pin 29 steady`:** on JetPack 7 (L4T R39) our board
had pin 29 set as an input in the pinmux. Run the test once with sudo to see the warning, then set
the pin as an output (lost on reboot):

```bash
sudo -E env PATH=$PATH python scripts/test_gpio.py --seconds 2   # warns "set to input in pinmux"
sudo apt install -y busybox
sudo busybox devmem 0x2430068 w 0x8      # BOARD pin 29 as output
sudo busybox devmem 0x2430068            # read back: 0x00000008
```

To keep it after a reboot, create `/etc/systemd/system/pin29-gpio-output.service` with
`Type=oneshot`, `ExecStart=/usr/bin/busybox devmem 0x2430068 w 0x8`, `WantedBy=multi-user.target`,
then `sudo systemctl enable --now pin29-gpio-output.service`.

## 5. Settings (`gpio:` in `configs/jetson.yaml`)

```yaml
gpio:
  enabled: false         # or pass --gpio
  pin: 29                # BOARD pin driving the MOSFET gate
  mode: toggle           # toggle = beep/flash during an alarm; steady = on the whole time
  toggle_hz: 8.0         # 0.2 to 20 Hz
  trigger: alarm         # alarm = DROWSY, HEAD_DOWN, HEAD_TILT; warning = also on WARNING
  active_high: true      # false only for an inverted driver stage
```

Older configs with separate `led_pin` and `buzzer_pin` still work: both pins follow the alarm.

## 6. Tests

`deploy_jetson/tests/test_alerts.py` checks the GPIO logic with the hardware library replaced by
a fake: steady mode and clean-up, the toggle rhythm starting on and ending LOW, the ticker toggling
with no new frames, the warning trigger and active-low option, rejected settings, that a disabled
output never touches the hardware, and the pinmux warning handling. These pass in the final build
(see [`evaluation/`](../../evaluation/)). The electrical response time of the LED and buzzer is not
measured by the software; a logic analyser on pin 29 would measure it.
