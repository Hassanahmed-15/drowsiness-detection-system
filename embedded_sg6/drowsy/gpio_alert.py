"""GPIO alarm output: one header pin drives a low-side N-channel MOSFET.

The LED (with its series resistor) and the active buzzer are both wired as the
MOSFET's load, so a single GPIO pin switches both (see HARDWARE_AND_GPU.md).
Pins are physical BOARD numbers on the Orin Nano 40-pin header.

    mode: steady  pin HIGH for as long as the alarm lasts
    mode: toggle  pin toggles at ``toggle_hz`` while the alarm lasts
                  (beeping buzzer + flashing LED), and is LOW otherwise

``trigger: alarm`` follows SG5's ``alarm_flag`` (DROWSY, including the head-down
and head-tilt alarms); ``trigger: warning`` also switches on for WARNING.
The output always starts LOW and is driven LOW on reset, exit and errors.

In toggle mode a small ticker thread keeps the rhythm steady, so the beeping
does not depend on the camera frame rate. The pipeline only reports whether the
alarm is on; the ticker and update() share a lock, so only one of them writes
the pin at a time.
"""
import threading
import time
import warnings

SUPPORTED_PINS = (7, 15, 29, 31, 32, 33)
# Jetson.GPIO reads /dev/mem (root only) to double-check the pinmux. As a normal user that
# check is skipped with a warning; GPIO output still works. Run scripts/test_gpio.py once to
# confirm the LED really switches, which is the check that matters.
_PINMUX_WARNING = "Could not open /dev/mem for pinmux check"


class GPIOAlert:
    def __init__(self, enabled=False, pin=29, extra_pins=(), mode="steady", toggle_hz=2.0,
                 trigger="alarm", active_high=True, led_pin=None, buzzer_pin=None, gpio=None,
                 clock=time.monotonic, ticker=True):
        self.gpio = None
        self.pins = []
        self.level = False          # current output (True = LED + buzzer on)
        self.state = False          # alarm active, as last reported by the pipeline
        self.mode = mode
        self.toggle_hz = float(toggle_hz)
        self.trigger = trigger
        self.active_high = bool(active_high)
        self.clock = clock
        self._alarm_start = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        if mode not in ("steady", "toggle"):
            raise ValueError("gpio.mode must be steady or toggle")
        if mode == "toggle" and not 0.2 <= self.toggle_hz <= 20:
            raise ValueError("gpio.toggle_hz must be between 0.2 and 20")
        if trigger not in ("alarm", "warning"):
            raise ValueError("gpio.trigger must be alarm or warning")
        if not enabled:
            return
        # The older two-pin wiring (led_pin + buzzer_pin) still works: both pins follow the alarm.
        pins = [p for p in (led_pin, buzzer_pin) if p is not None] or [pin, *extra_pins]
        if len(set(pins)) != len(pins) or any(p not in SUPPORTED_PINS for p in pins):
            raise ValueError(f"use distinct supported GPIO BOARD pins {SUPPORTED_PINS}, got {pins}")
        if gpio is None:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=_PINMUX_WARNING)
                import Jetson.GPIO as gpio
        self.gpio = gpio
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=_PINMUX_WARNING)
                gpio.setmode(gpio.BOARD)
                for p in pins:
                    self.pins.append(p)
                    gpio.setup(p, gpio.OUT, initial=self._electrical(False))
        except Exception:
            self.close()
            raise
        if mode == "toggle" and ticker:
            self._thread = threading.Thread(target=self._tick, name="gpio-toggle", daemon=True)
            self._thread.start()

    def _electrical(self, on):
        high = on if self.active_high else not on
        return self.gpio.HIGH if high else self.gpio.LOW

    def _active(self, decision):
        if not decision.get("decision_valid"):
            return False
        if decision.get("alarm_flag"):
            return True
        return self.trigger == "warning" and decision.get("state") == "WARNING"

    def _write(self, now):
        """Drive the pins for the current state (caller holds the lock)."""
        level = self.state
        if self.state and self.mode == "toggle":
            # first half-period ON, so the alarm is heard/seen immediately
            level = int((now - self._alarm_start) * 2 * self.toggle_hz) % 2 == 0
        if level != self.level and self.gpio is not None:
            for p in self.pins:
                self.gpio.output(p, self._electrical(level))
        self.level = level
        return level

    def update(self, decision, now=None):
        """Set the output for one SG5 decision. Returns the output level (True = on)."""
        active = self._active(decision or {})
        with self._lock:
            now = self.clock() if now is None else now
            if active and not self.state:
                self._alarm_start = now
            self.state = active
            return self._write(now)

    def _tick(self):
        period = min(0.02, 1.0 / (20 * self.toggle_hz))   # 20 checks per cycle, at least every 20 ms
        while not self._stop.wait(period):
            with self._lock:
                if self.gpio is None:
                    return
                self._write(self.clock())

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        with self._lock:
            self.state = False
            if self.gpio is not None:
                try:
                    for p in self.pins:
                        self.gpio.output(p, self._electrical(False))
                finally:
                    if self.pins:
                        self.gpio.cleanup(self.pins)
                    self.gpio = None
            self.level = False
