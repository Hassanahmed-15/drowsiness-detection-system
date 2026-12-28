"""Replay recorded landmark streams through the pipeline (no camera, no MediaPipe needed).

Accepts SG1 V1 records ({frame_id, timestamp_ms, face: {...}}) and the flat
layout written by SG2's SG1-compatible tool (module_sg2/tools/sg1_landmarks.py,
used for interfaces/sg2/examples and interfaces/sg2/mock), whose boxes are
[x1, y1, x2, y2] lists.
"""
import json

from Sg1_Pipeline import INTERFACE_VERSION

FACE_KEYS = ("face_detected", "face_valid", "face_confidence", "face_box", "left_eye_pts", "right_eye_pts",
             "mouth_pts", "left_eye_roi_box", "right_eye_roi_box", "mouth_roi_box", "head_pose")


def _box(b):
    if b is None or isinstance(b, dict):
        return b
    x1, y1, x2, y2 = b
    return {"x": int(round(x1)), "y": int(round(y1)), "width": int(round(x2 - x1)), "height": int(round(y2 - y1))}


def to_sg1_v1(rec):
    """Any supported record -> SG1 V1 record (with ``mouth_inner_pts``, None if absent)."""
    if isinstance(rec.get("face"), dict):
        out = {k: rec[k] for k in ("interface_version", "frame_id", "timestamp_ms") if k in rec}
        out["face"] = dict(rec["face"])
        out["face"].setdefault("mouth_inner_pts", None)
        out.setdefault("interface_version", INTERFACE_VERSION)
        out["timestamp_ms"] = int(round(out["timestamp_ms"]))
        return out
    face = {k: rec.get(k) for k in FACE_KEYS}
    for k in ("face_box", "left_eye_roi_box", "right_eye_roi_box", "mouth_roi_box"):
        face[k] = _box(face[k])
    face["mouth_inner_pts"] = rec.get("mouth_inner_pts")
    return {"interface_version": INTERFACE_VERSION, "frame_id": int(rec["frame_id"]),
            "timestamp_ms": int(round(rec["timestamp_ms"])), "face": face}


def read_sg1_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield to_sg1_v1(json.loads(line))


class ReplaySource:
    """Frame source for ``run.py --replay``: recorded landmark records drawn as a schematic face.

    Yields (frame_id, timestamp_ms, canvas) like FrameSource; the record for the
    current frame is in ``self.record`` (fed to DrowsinessPipeline.process_sg1_record).
    """

    live = False
    dropped = 0

    def __init__(self, path, size=(640, 480), realtime=True):
        import numpy as np

        self._np = np
        self.path = path
        self.records = list(read_sg1_jsonl(path))
        self.size = size
        self.realtime = realtime
        ts = [r["timestamp_ms"] for r in self.records[:31]]
        self.nominal_fps = 1000.0 * (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 and ts[-1] > ts[0] else 30.0
        self.record = None

    def describe(self):
        return f"replay {self.path.name if hasattr(self.path, 'name') else self.path} ({len(self.records)} records)"

    def _canvas(self, rec):
        import cv2

        np = self._np
        img = np.full((self.size[1], self.size[0], 3), 48, np.uint8)
        face = rec["face"]
        fb = face.get("face_box")
        if face.get("face_detected") and fb:
            c = (fb["x"] + fb["width"] // 2, fb["y"] + fb["height"] // 2)
            cv2.ellipse(img, c, (fb["width"] // 2, fb["height"] // 2), 0, 0, 360, (95, 95, 95), -1, cv2.LINE_AA)
        cv2.putText(img, "replay of recorded landmarks - no camera image", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
        return img

    def __iter__(self):
        import time

        t_start, ts0 = time.monotonic(), None
        for rec in self.records:
            ts = rec["timestamp_ms"]
            ts0 = ts if ts0 is None else ts0
            if self.realtime:
                wait = (ts - ts0) / 1000.0 - (time.monotonic() - t_start)
                if wait > 0:
                    time.sleep(wait)
            self.record = rec
            yield rec["frame_id"], ts, self._canvas(rec)

    def close(self):
        pass
