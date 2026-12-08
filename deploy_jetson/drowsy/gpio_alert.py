"""Optional active-high transistor-driven LED and active buzzer (physical BOARD pins)."""


class GPIOAlert:
    def __init__(self, enabled=False, led_pin=29, buzzer_pin=31, gpio=None):
        self.gpio = None
        self.pins = []
        self.state = None
        if not enabled:
            return
        if led_pin == buzzer_pin or any(p not in (7, 15, 29, 31, 32, 33) for p in (led_pin, buzzer_pin)):
            raise ValueError("Use distinct supported GPIO BOARD pins (7, 15, 29, 31, 32, 33)")
        if gpio is None:
            import Jetson.GPIO as gpio
        self.gpio = gpio
        try:
            gpio.setmode(gpio.BOARD)
            for pin in (led_pin, buzzer_pin):
                self.pins.append(pin)
                gpio.setup(pin, gpio.OUT, initial=gpio.LOW)
        except Exception:
            self.close()
            raise

    def update(self, decision):
        active = bool(decision.get("decision_valid") and decision.get("alarm_flag"))
        if self.gpio is not None and active != self.state:
            for pin in self.pins:
                self.gpio.output(pin, self.gpio.HIGH if active else self.gpio.LOW)
        self.state = active

    def close(self):
        if self.gpio is not None:
            try:
                for pin in self.pins:
                    self.gpio.output(pin, self.gpio.LOW)
            finally:
                if self.pins:
                    self.gpio.cleanup(self.pins)
                self.gpio = None
