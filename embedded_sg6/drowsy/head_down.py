"""Sustained downward pitch, independent of eye/mouth visibility and SG4 warm-up."""
import math


class HeadDownMonitor:
    def __init__(self, enabled=True, pitch_down_sign=-1.0, neutral_pitch_deg=0.0,
                 enter_deg=20.0, exit_deg=15.0, hold_ms=1000, max_gap_ms=500):
        if not (0 <= exit_deg < enter_deg and hold_ms > 0 and max_gap_ms > 0
                and pitch_down_sign in (-1, 1) and math.isfinite(neutral_pitch_deg)):
            raise ValueError("invalid head_down thresholds, sign, or timing")
        self.enabled, self.sign, self.neutral = enabled, pitch_down_sign, neutral_pitch_deg
        self.enter, self.exit, self.hold, self.gap = enter_deg, exit_deg, hold_ms, max_gap_ms
        self.reset()

    def reset(self):
        self.start = self.last = None

    def update(self, pose, timestamp_ms):
        pitch = pose.get("pitch_deg") if pose else None
        valid = self.enabled and isinstance(pitch, (int, float)) and math.isfinite(pitch)
        if not valid:
            self.reset()
            return dict(valid=False, down_deg=None, duration_ms=0, active=False, alarm=False)
        if self.last is not None and not 0 < timestamp_ms - self.last <= self.gap:
            self.reset()
        self.last = timestamp_ms
        down = self.sign * (pitch - self.neutral)
        if down >= self.enter and self.start is None:
            self.start = timestamp_ms
        elif down < self.exit:
            self.start = None
        duration = timestamp_ms - self.start if self.start is not None else 0
        return dict(valid=True, down_deg=round(down, 2), duration_ms=duration,
                    active=self.start is not None, alarm=self.start is not None and duration >= self.hold)


def apply_head_down(decision, cue):
    """Preserve SG5 outputs unless sustained head-down provides an independent alarm."""
    if not cue["alarm"]:
        return decision
    return dict(decision, decision_valid=True, state="DROWSY", alarm_flag=True,
                alarm_type="HEAD_DOWN", drowsiness_score=max(decision.get("drowsiness_score") or 0, 0.8))
