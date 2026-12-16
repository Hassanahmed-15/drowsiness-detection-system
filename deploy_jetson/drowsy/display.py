"""On-screen view and alert. Hardware alerts are managed by the runner.

The banner shows SG5's decision exactly as SG5 makes it (no smoothing added):
    DROWSY  -> red banner + flashing red border ("DROWSINESS ALERT")
    WARNING -> amber banner
    NORMAL  -> green banner
    SG5 decision_valid false -> grey banner: still calibrating (SG4 warm-up)
                                or too little valid face data in the window
"""
import time

import cv2
import numpy as np

RED, AMBER, GREEN, GREY, WHITE, BLACK = (40, 40, 230), (0, 170, 255), (60, 180, 60), (130, 130, 130), \
    (255, 255, 255), (0, 0, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def status(result, warmup_ms, elapsed_ms):
    """(banner text, colour, alarm) for one pipeline result."""
    d, t, face = result["sg5"], result["sg4"], result["sg1"]["face"]
    if result.get("head_down", {}).get("alarm"):
        return "HEAD DOWN ALERT", RED, True
    if result.get("head_tilt", {}).get("alarm"):
        return "HEAD TILT ALERT", RED, True
    if d["decision_valid"]:
        if d["state"] == "DROWSY":
            return "DROWSINESS ALERT", RED, True
        if d["state"] == "WARNING":
            return "WARNING: SIGNS OF FATIGUE", AMBER, False
        return "NORMAL", GREEN, False
    if not face["face_detected"]:
        return "NO FACE DETECTED", GREY, False
    if not t["valid"] and elapsed_ms < warmup_ms + 1000:
        return "CALIBRATING...", GREY, False
    return "LOW FACE VISIBILITY", GREY, False


def _text(img, s, org, scale=0.55, colour=WHITE, thick=1):
    cv2.putText(img, s, org, FONT, scale, BLACK, thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, colour, thick, cv2.LINE_AA)


def _fmt(v, nd=2, unit=""):
    return "-" if v is None else f"{v:.{nd}f}{unit}"


def recovery_text(rec):
    """(line 1, line 2, colour) for the top-right countdown, or None when the state is NORMAL."""
    if not rec:
        return None
    if rec.get("head_down"):
        return "RAISE YOUR HEAD", "alert clears when upright", RED
    if rec.get("head_tilt"):
        return "STRAIGHTEN YOUR HEAD", "alert clears when upright", RED
    state = rec.get("sg5_state")
    if state not in ("DROWSY", "WARNING"):
        return None
    colour = RED if state == "DROWSY" else AMBER
    secs = rec.get("seconds_to_normal")
    big = f"NORMAL IN {int(secs + 0.999)} s" if secs is not None else "NORMAL IN >35 s"
    return big, "if eyes stay open", colour


def _recovery_box(img, rec, top):
    txt = recovery_text(rec)
    if txt is None:
        return
    big, small, colour = txt
    h, w = img.shape[:2]
    scale = 0.75 if w >= 600 else 0.55
    (bw, bh_), _ = cv2.getTextSize(big, cv2.FONT_HERSHEY_DUPLEX, scale, 2)
    (sw, _), _ = cv2.getTextSize(small, FONT, 0.45, 1)
    box_w, box_h = max(bw, sw) + 24, bh_ + 40
    x1, y1 = w - box_w - 20, top + 12
    roi = img[y1:y1 + box_h, x1:x1 + box_w]
    img[y1:y1 + box_h, x1:x1 + box_w] = cv2.convertScaleAbs(roi, alpha=0.3)
    cv2.rectangle(img, (x1, y1), (x1 + box_w, y1 + box_h), colour, 2)
    cv2.putText(img, big, (x1 + 12, y1 + 10 + bh_), cv2.FONT_HERSHEY_DUPLEX, scale, WHITE, 2, cv2.LINE_AA)
    cv2.putText(img, small, (x1 + 12, y1 + box_h - 9), FONT, 0.45, (220, 220, 220), 1, cv2.LINE_AA)


def render(frame, result, fps, warmup_ms, elapsed_ms, show_landmarks=True, extra=None, copy=True,
           gpio_on=None):
    """Draw the overlay and return the image (on a copy of the frame unless copy=False).

    ``fps`` is a number, or a dict like {"cam": 30.0, "proc": 29.5, "show": 30.0}.
    ``gpio_on`` is the alarm output level (None = GPIO disabled).
    """
    img = frame.copy() if copy else frame
    h, w = img.shape[:2]
    face, sg2, sg3, sg4 = result["sg1"]["face"], result["sg2"], result["sg3"], result["sg4"]
    text, colour, alarm = status(result, warmup_ms, elapsed_ms)

    if show_landmarks and face["face_valid"]:
        eye_c = RED if sg2["eye_state"] == "closed" else GREEN
        for key in ("left_eye_pts", "right_eye_pts"):
            pts = np.array(face[key], np.int32)
            cv2.polylines(img, [pts], True, eye_c, 1, cv2.LINE_AA)
        if face.get("mouth_inner_pts"):
            pts = np.array(face["mouth_inner_pts"], np.int32)
            yawn = (sg3["yawn_prob"] or 0) >= 0.5
            cv2.polylines(img, [pts], True, AMBER if yawn else (200, 200, 0), 1, cv2.LINE_AA)
        fb = face["face_box"]
        cv2.rectangle(img, (fb["x"], fb["y"]), (fb["x"] + fb["width"], fb["y"] + fb["height"]), colour, 1)

    # banner
    bh = 54
    cv2.rectangle(img, (0, 0), (w, bh), colour, -1)
    scale = 1.0 if w >= 600 else 0.7
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, 2)
    cv2.putText(img, text, ((w - tw) // 2, (bh + th) // 2), cv2.FONT_HERSHEY_DUPLEX, scale, WHITE, 2, cv2.LINE_AA)
    if alarm and int(time.monotonic() * 3) % 2 == 0:  # flashing border, 1.5 Hz
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), RED, 14)
    _recovery_box(img, result.get("recovery"), bh)

    # measurements
    head = result.get("head_down", {})
    tilt = result.get("head_tilt", {})
    if isinstance(fps, dict):
        rate = "  ".join(f"{k} {v:4.1f}" for k, v in fps.items() if v) + " fps"
    else:
        rate = f"{fps:4.1f} fps"
    gpio = "" if gpio_on is None else ("  GPIO ON" if gpio_on else "  GPIO off")
    lines = [
        f"Head down {_fmt(head.get('down_deg'), 1, ' deg')} | {head.get('duration_ms', 0):.0f} ms"
        + ("  HEAD DOWN" if head.get("active") else "") + gpio,
        f"Head tilt {_fmt(tilt.get('tilt_deg'), 1, ' deg')}" + (f" ({tilt['side']})" if tilt.get("side") else "")
        + f" | {tilt.get('duration_ms', 0):.0f} ms" + ("  HEAD TILT" if tilt.get("active") else ""),
        f"eyes {sg2['eye_state']}  EAR {_fmt(sg2['ear'], 3)} (thr {_fmt(sg2['threshold'], 3)})  "
        f"closed {sg2['closed_duration_ms']:.0f} ms",
        f"yawn p {_fmt(sg3['yawn_prob'])}  cues {','.join(sg3['cue_flags'] or []) or '-'}",
        f"PERCLOS {_fmt(sg4['perclos'])}  longest {_fmt(sg4['longest_closure_ms'], 0, ' ms')}  "
        f"yawns {sg4['yawn_count'] if sg4['yawn_count'] is not None else '-'}  "
        f"score {_fmt(result['sg5']['drowsiness_score'])}",
        f"{rate} | landmarks {result['ms']['sg1']:.1f} ms | rest "
        f"{result['ms']['total'] - result['ms']['sg1']:.2f} ms" + (f" | {extra}" if extra else ""),
    ]
    y = h - 12 - 22 * (len(lines) - 1)
    top = y - 20
    # darken behind the text for legibility (one C call, no float copy of the strip)
    img[top:h] = cv2.convertScaleAbs(img[top:h], alpha=0.35)
    for line in lines:
        _text(img, line, (10, y))
        y += 22
    return img


class Window:
    def __init__(self, name, fullscreen=False):
        self.name = name
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        if fullscreen:
            cv2.setWindowProperty(name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    def show(self, img):
        """Show a frame; returns the key pressed (or -1)."""
        cv2.imshow(self.name, img)
        return cv2.waitKey(1) & 0xFF

    def poll(self):
        """Handle window events without a new image; returns the key pressed (or -1)."""
        return cv2.waitKey(1) & 0xFF

    def close(self):
        cv2.destroyWindow(self.name)
