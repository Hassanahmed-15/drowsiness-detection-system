"""Countdown to NORMAL: "if the driver stays alert from now on, when does the state clear?"

SG5's decision depends only on SG4's sliding-window numbers (PERCLOS, longest
closure, current closure, yawns in the last 30 s). Past closures and yawns keep
the state DROWSY/WARNING until they slide out of that window. To show how long
that takes, a copy of SG4's current state is fed simulated alert frames (eyes
open, no yawn) and SG5 is run on each, until it says NORMAL. This uses exactly
the same rules as the live pipeline; nothing is estimated by hand. If the driver
closes their eyes or yawns again, the countdown simply goes back up.

The simulation runs at most every ``refresh_ms`` of stream time; in between, the
last result counts down, so the cost stays small on the Jetson.
"""
import copy

ALERT_FRAME = {"face_detected": True, "eyes_valid": True, "eyes_closed": False,
               "left_open_prob": None, "right_open_prob": None, "ear_left": None, "ear_right": None,
               "mouth_valid": True, "yawn_prob": 0.0, "cue_flags": []}


def seconds_to_normal(analyzer, decide, now_ms, step_ms=200, extra_ms=5000):
    """Simulated seconds until ``decide`` (SG5) returns NORMAL, or None if not within the window."""
    sim = copy.deepcopy(analyzer)
    horizon = sim.config.window_ms + extra_ms
    t = now_ms
    while t - now_ms <= horizon:
        t += step_ms
        out = sim.update(dict(ALERT_FRAME, frame_id=None, timestamp_ms=t))
        d = decide(dict(out, frame_id=out["frame_id"], timestamp_ms=t))
        if d["decision_valid"] and d["state"] == "NORMAL":
            return (t - now_ms) / 1000.0
    return None


class AlertRelease:
    """Return to NORMAL after ``release_after_s`` of alert behaviour, instead of waiting up to
    SG4's full 30 s window.

    "Alert behaviour" = no eye closure longer than a blink (``blink_max_ms``) and no yawn
    (SG3 yawn_prob >= ``yawn_on``). Detection is unchanged: SG4 keeps its 30 s window, and
    any new long closure or yawn makes SG5's raised state count again immediately.
    release_after_s = 0 switches this off.
    """

    def __init__(self, release_after_s=12.0, blink_max_ms=500, yawn_on=0.6):
        self.release_ms = float(release_after_s) * 1000
        self.blink_max_ms, self.yawn_on = blink_max_ms, yawn_on
        self.reset()

    def reset(self):
        self._closed_since = None
        self._last_sign = None      # stream time of the last drowsiness sign

    def update(self, sg4_input, sg5_raw, t):
        """Returns (decision, seconds_until_release or None)."""
        closed = sg4_input.get("eyes_valid") and sg4_input.get("eyes_closed")
        if closed:
            self._closed_since = t if self._closed_since is None else self._closed_since
            if t - self._closed_since >= self.blink_max_ms:
                self._last_sign = t
        else:
            self._closed_since = None
        if (sg4_input.get("yawn_prob") or 0) >= self.yawn_on:
            self._last_sign = t
        raised = sg5_raw.get("decision_valid") and sg5_raw.get("state") in ("WARNING", "DROWSY")
        if not raised or self.release_ms <= 0:
            if not raised:
                self._last_sign = None if sg5_raw.get("decision_valid") else self._last_sign
            return sg5_raw, None
        if self._last_sign is None:
            self._last_sign = t          # raised without a tracked sign (e.g. PERCLOS): start now
        quiet = t - self._last_sign
        if quiet >= self.release_ms:
            return dict(sg5_raw, state="NORMAL", alarm_flag=False, alarm_type=None,
                        released=True), None
        return sg5_raw, (self.release_ms - quiet) / 1000.0


class RecoveryTimer:
    def __init__(self, decide, refresh_ms=500, step_ms=200):
        self.decide, self.refresh_ms, self.step_ms = decide, refresh_ms, step_ms
        self.reset()

    def reset(self):
        self._at = None          # stream time of the last simulation
        self._seconds = None     # its result

    def update(self, analyzer, sg5_decision, timestamp_ms):
        """Seconds until NORMAL for the current SG5 decision (None when NORMAL or not valid)."""
        if not sg5_decision.get("decision_valid") or sg5_decision.get("state") in (None, "NORMAL"):
            self.reset()
            return None
        if self._at is None or timestamp_ms - self._at >= self.refresh_ms or timestamp_ms < self._at:
            self._seconds = seconds_to_normal(analyzer, self.decide, timestamp_ms, self.step_ms)
            self._at = timestamp_ms
        if self._seconds is None:
            return None
        return max(0.0, self._seconds - (timestamp_ms - self._at) / 1000.0)
