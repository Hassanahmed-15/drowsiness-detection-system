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
