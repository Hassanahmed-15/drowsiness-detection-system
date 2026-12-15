#!/usr/bin/env python3
"""Explicit hardware test of the alarm output (LED + buzzer on one MOSFET).

  python scripts/test_gpio.py                     # pin 29, steady on for 1 s
  python scripts/test_gpio.py --mode toggle --seconds 3   # beeps/flashes at 2 Hz
  python scripts/test_gpio.py --pin 32            # another header pin

The output is driven LOW and the pin released at the end, also on Ctrl-C.
"""
import argparse
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drowsy.gpio_alert import GPIOAlert, SUPPORTED_PINS


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seconds', type=float, default=1)
    ap.add_argument('--pin', type=int, default=29, choices=SUPPORTED_PINS, help='physical BOARD pin')
    ap.add_argument('--mode', choices=('steady', 'toggle'), default='steady')
    ap.add_argument('--toggle-hz', type=float, default=2.0)
    args = ap.parse_args()
    if not 0 < args.seconds <= 5:
        ap.error('--seconds must be between 0 and 5')
    gpio = GPIOAlert(enabled=True, pin=args.pin, mode=args.mode, toggle_hz=args.toggle_hz)
    try:
        print(f'pin {args.pin} {args.mode} for {args.seconds:g} s')
        gpio.update({'decision_valid': True, 'alarm_flag': True})
        time.sleep(args.seconds)
    finally:
        gpio.close()
        print('pin LOW, released')


if __name__ == '__main__':
    main()
