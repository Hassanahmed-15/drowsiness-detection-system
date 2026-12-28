"""Sustained sideways head tilt (roll), the head "dropping" towards a shoulder.

A dozing driver's head often falls to one side rather than straight forward, and
the head-down monitor (pitch) does not see that. Roll is measured directly in
the image as the angle of the line through the two outer eye corners
(MediaPipe landmarks 33 and 263, the first point of SG1's right/left eye
points). This is the visible tilt itself, so it does not depend on the
approximate camera model behind SG1's solvePnP angles, and turning the head
(yaw) or nodding (pitch) hardly changes it.

Sign: 0 = eyes level. With an unmirrored camera, positive = head tilted towards
the driver's left shoulder, negative = towards the right shoulder. Both
directions alarm; ``neutral_roll_deg`` removes a constant camera/driver offset.
"""
import math


def eye_line_roll(right_outer, left_outer):
    """Roll in degrees from the driver's right (lm 33) and left (lm 263) outer eye corners, in pixels."""
    if right_outer is None or left_outer is None:
        return None
    dx = float(left_outer[0]) - float(right_outer[0])
    dy = float(left_outer[1]) - float(right_outer[1])
    if dx == 0 and dy == 0:
        return None
    return math.degrees(math.atan2(dy, dx))


def roll_from_face_block(face):
    """Roll from a valid SG1 face block (used for recorded/replayed landmarks)."""
    if not face or not face.get("face_valid"):
        return None
    left, right = face.get("left_eye_pts"), face.get("right_eye_pts")
    if not left or not right:
        return None
    return eye_line_roll(right[0], left[0])     # SG1 lists the outer corners (263, 33) first


class HeadTiltMonitor:
    def __init__(self, enabled=True, neutral_roll_deg=0.0, enter_deg=25.0, exit_deg=18.0,
                 hold_ms=1500, max_gap_ms=500):
        if not (0 <= exit_deg < enter_deg < 90 and hold_ms > 0 and max_gap_ms > 0
                and math.isfinite(neutral_roll_deg)):
            raise ValueError("invalid head_tilt thresholds or timing")
        self.enabled, self.neutral = enabled, neutral_roll_deg
        self.enter, self.exit, self.hold, self.gap = enter_deg, exit_deg, hold_ms, max_gap_ms
        self.reset()

    def reset(self):
        self.start = self.last = None

    def update(self, roll_deg, timestamp_ms):
        valid = self.enabled and isinstance(roll_deg, (int, float)) and math.isfinite(roll_deg)
        if not valid:
            self.reset()
            return dict(valid=False, tilt_deg=None, side=None, duration_ms=0, active=False, alarm=False)
        if self.last is not None and not 0 < timestamp_ms - self.last <= self.gap:
            self.reset()
        self.last = timestamp_ms
        tilt = roll_deg - self.neutral
        if tilt > 180:
            tilt -= 360
        elif tilt < -180:
            tilt += 360
        size = abs(tilt)
        if size >= self.enter and self.start is None:
            self.start = timestamp_ms
        elif size < self.exit:
            self.start = None
        duration = timestamp_ms - self.start if self.start is not None else 0
        side = None if size < self.exit else ("left" if tilt > 0 else "right")
        return dict(valid=True, tilt_deg=round(tilt, 2), side=side, duration_ms=duration,
                    active=self.start is not None, alarm=self.start is not None and duration >= self.hold)


def apply_head_tilt(decision, cue):
    """Keep SG5's decision unless a sustained head tilt gives an independent alarm."""
    if not cue["alarm"]:
        return decision
    alarm_type = decision.get("alarm_type") if decision.get("alarm_flag") else None
    return dict(decision, decision_valid=True, state="DROWSY", alarm_flag=True,
                alarm_type=alarm_type or "HEAD_TILT",
                drowsiness_score=max(decision.get("drowsiness_score") or 0, 0.8))
