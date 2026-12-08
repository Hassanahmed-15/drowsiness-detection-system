#!/usr/bin/env python3
"""Explicit hardware test: turn both outputs on briefly, then off and clean up."""
import argparse
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drowsy.gpio_alert import GPIOAlert


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seconds', type=float, default=1)
    args = ap.parse_args()
    if not 0 < args.seconds <= 5:
        ap.error('--seconds must be between 0 and 5')
    gpio = GPIOAlert(enabled=True)
    try:
        gpio.update({'decision_valid': True, 'alarm_flag': True})
        time.sleep(args.seconds)
    finally:
        gpio.close()


if __name__ == '__main__':
    main()
