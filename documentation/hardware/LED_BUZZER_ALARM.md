# Hardware alarm: LED + buzzer on the Jetson GPIO

When the system decides the driver is drowsy, an LED flashes and a buzzer beeps, on top of the
red banner on the screen. Both are driven from **one GPIO pin** of the Jetson Orin Nano through
**one N-channel MOSFET**. The LED and the buzzer are wired in parallel as the MOSFET's load, so
the pin switches both together.

Code: [`embedded_sg6/drowsy/gpio_alert.py`](../../embedded_sg6/drowsy/gpio_alert.py) ·
settings: `gpio:` in [`embedded_sg6/configs/jetson.yaml`](../../embedded_sg6/configs/jetson.yaml) ·
stand-alone test: [`embedded_sg6/scripts/test_gpio.py`](../../embedded_sg6/scripts/test_gpio.py) ·
full engineering notes (GPU, latency, pinmux): [`embedded_sg6/HARDWARE_AND_GPU.md`](../../embedded_sg6/HARDWARE_AND_GPU.md).

![LED + buzzer circuit](../figures/fig_led_buzzer_circuit.png)

This is the bench circuit used in the demo. The in-vehicle version (24 V battery, 12 V buck
converter powering the Jetson and a 12 V alarm) is in [section 7](#7-in-vehicle-installation-design).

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
cd embedded_sg6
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

`embedded_sg6/tests/test_alerts.py` checks the GPIO logic with the hardware library replaced by
a fake: steady mode and clean-up, the toggle rhythm starting on and ending LOW, the ticker toggling
with no new frames, the warning trigger and active-low option, rejected settings, that a disabled
output never touches the hardware, and the pinmux warning handling. These pass in the final build
(see [`evaluation/`](../../evaluation/)). The electrical response time of the LED and buzzer is not
measured by the software; a logic analyser on pin 29 would measure it.

## 7. In-vehicle installation (design)

The bench circuit above takes its power from the Jetson header. In a vehicle, the Jetson and the
alarm both run from the vehicle battery through one regulated 12 V rail. This is a design: the
demo and the tests above use the bench circuit.

![In-vehicle schematic: 24 V battery, 12 V buck, Jetson, MOSFET, LED + 12 V piezo](../figures/fig_vehicle_alarm_schematic.png)

| Ref | Part | Role |
|---|---|---|
| B1 | Vehicle battery, 24 V nominal | supply |
| U1 | DC-DC buck converter, 12 V regulated out | one +12 V rail for the Jetson and the alarm |
| — | Jetson Orin Nano developer kit | powered at J16 (DC jack, center +) from +12 V; J16 sleeve to common ground |
| R2 | 2.2 kΩ | gate resistor from J12 **pin 7** (GPIO09, 3.3 V) to the Q1 gate |
| R3 | 100 kΩ, gate to ground | keeps Q1 off at boot and if the software stops |
| Q1 | IRLZ44N logic-level N-MOSFET, low side | source to common ground, drain to the alarm loads |
| R1 + D1 | 1 kΩ ¼ W + red LED | +12 V → R1 → LED → Q1 drain, about 10 mA (R1 dissipates about 0.1 W) |
| BZ1 | 12 V **active** piezo buzzer | +12 V → BZ1 + ; BZ1 − → Q1 drain (a piezo needs no flyback diode) |

With R2 and R3 the gate sits at about 3.2 V when the pin is high, enough for the IRLZ44N to switch
the few tens of mA of the LED and buzzer. All grounds (U1 OUT−, Jetson, R3, Q1 source) meet at one
common ground. Keep the 3.3 V GPIO isolated from the 12 V rail: only R2 connects to the pin.

**Software:** this wiring uses J12 pin 7 instead of the bench default pin 29. Set it in
`configs/jetson.yaml`:

```yaml
gpio:
  pin: 7
```

or test it with `python scripts/test_gpio.py --pin 7 --mode toggle --seconds 3`. Pin 7 is one of the
supported pins in `drowsy/gpio_alert.py`. The pinmux fix in section 4 gives the register for pin 29
only. If pin 7 is also set as an input, run the test once with sudo and use the register address
that Jetson.GPIO prints for pin 7.
