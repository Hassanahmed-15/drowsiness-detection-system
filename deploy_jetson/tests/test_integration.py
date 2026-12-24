"""Integration tests for the deployed pipeline (run: python3 -m pytest tests -q).

Data: SG2's committed real sample (20 s of Eyeblink8 test video 9, hand labels)
and SG2's scripted mock streams. No camera or video needed; the tests that need
MediaPipe or the model files skip themselves when those are missing.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

DEPLOY = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DEPLOY))

from drowsy import adapters, config  # noqa: E402
from drowsy.paths import resolve  # noqa: E402
from drowsy.pipeline import DrowsinessPipeline  # noqa: E402
from drowsy.replay import read_sg1_jsonl  # noqa: E402

DATA = DEPLOY / "tests" / "data"
REAL = DATA / "eb8_09_real_sg1.jsonl"
HAVE_CNN = resolve("models/eye_state_cnn_v2.onnx").exists()


def make_pipe(**over):
    return DrowsinessPipeline(config.load(DEPLOY / "configs" / "jetson.yaml", over), with_landmarks=False)


def run(pipe, records):
    return [pipe.process_sg1_record(r) for r in records]


# ------------------------------------------------------------------ SG1 -> SG2
def test_nested_sg1_record_is_unknown_without_adapter():
    """Documents the bug the adapter fixes: SG2 silently says 'unknown' on SG1's nested record."""
    from sg2_eye import EyeStateModule

    rec = next(read_sg1_jsonl(REAL))
    sg2 = EyeStateModule(str(resolve("vendor/sg2/configs/backup.yaml")))
    nested = dict(rec["face"], frame_id=rec["frame_id"], timestamp_ms=rec["timestamp_ms"])
    assert sg2.process({"frame_id": 0, "timestamp_ms": 0, "face": rec["face"]})["eye_state"] == "unknown"
    assert sg2.process(adapters.sg2_input(rec))["eye_state"] in ("open", "closed")
    assert adapters.sg2_input(rec) == nested


@pytest.mark.parametrize("sg2_config", ["vendor/sg2/configs/primary.yaml", "vendor/sg2/configs/backup.yaml"])
def test_sg2_in_pipeline_matches_standalone_sg2(sg2_config):
    """The integrated SG2 output is identical to running SG2 on its own."""
    from sg2_eye import EyeStateModule, load_config
    from sg2_eye.module import to_jsonable

    records = list(read_sg1_jsonl(REAL))
    pipe = make_pipe(sg2={"config": sg2_config})
    integrated = [r["sg2"] for r in run(pipe, records)]
    cfg = load_config(resolve(sg2_config))
    if "model_path" in cfg["classifier"]:
        cfg["classifier"]["model_path"] = str(resolve("models/eye_state_cnn_v2.onnx"))
    alone = EyeStateModule(cfg)
    standalone = [to_jsonable(alone.process(adapters.sg2_input(r))) for r in records]
    assert integrated == standalone
    labels = json.loads((DATA / "eb8_09_real_sg1.labels.json").read_text())
    assert integrated[-1]["blink_count"] == len(labels["blinks"]) == 8  # SG2's documented result


# ----------------------------------------------------------- SG2 -> SG4 -> SG5
def states(results):
    return [r["sg5"]["state"] for r in results]


def test_drowsy_stream_raises_alarm_after_long_closure():
    """Mock 'drowsy' driver: long closures of 1.2 s, 2.0 s (at 31 s) and 2.8 s (at 47 s)."""
    res = run(make_pipe(), read_sg1_jsonl(DATA / "mock_sg1_drowsy.jsonl"))
    s = states(res)
    assert "DROWSY" in s
    first = next(r for r in res if r["sg5"]["state"] == "DROWSY")
    # SG5 strong cue: longest_closure_ms >= 1500 -> 1.5 s into the 2.0 s closure that starts at 31.0 s
    assert 32_000 <= first["sg5"]["timestamp_ms"] <= 33_000, first["sg5"]
    assert first["sg5"]["alarm_flag"] is True
    assert all(x is None for x in s[:100])  # SG4 warm-up (5 s): no decision yet


def test_alert_stream_never_alarms():
    res = run(make_pipe(), read_sg1_jsonl(DATA / "mock_sg1_alert.jsonl"))
    s = states(res)
    assert "DROWSY" not in s and "NORMAL" in s
    assert not any(r["sg5"]["alarm_flag"] for r in res)


def test_rules_backup_method_runs():
    res = run(make_pipe(sg5={"method": "rules"}), read_sg1_jsonl(DATA / "mock_sg1_drowsy.jsonl"))
    assert "DROWSY" in states(res)


# ------------------------------------------------------------- SG3 yawns
def mouth(mar, cx=330.0, cy=320.0, width=60.0):
    """8 inner-lip points (SG3 order) with the given MAR."""
    v = mar * 2 * width / 3  # each of the 3 vertical gaps
    xs = [cx - width / 2, cx - width / 4, cx, cx + width / 4, cx + width / 2, cx + width / 4, cx, cx - width / 4]
    ys = [cy, cy - v / 2, cy - v / 2, cy - v / 2, cy, cy + v / 2, cy + v / 2, cy + v / 2]
    return [[x, y] for x, y in zip(xs, ys)]


def test_mouth_helper_mar():
    from sg3.yawn import mouth_aspect_ratio

    assert math.isclose(mouth_aspect_ratio(mouth(0.9)), 0.9, rel_tol=1e-6)


def test_three_yawns_are_counted_and_raise_alarm():
    """Alert eyes + three 2.5 s yawns (MAR 0.9) -> SG4 yawn_count 3 -> SG5 DROWSY (yawns >= 3)."""
    recs = list(read_sg1_jsonl(DATA / "mock_sg1_alert.jsonl"))
    yawns = [(8_000, 10_500), (15_000, 17_500), (22_000, 24_500)]
    for r in recs:
        t = r["timestamp_ms"]
        r["face"]["mouth_inner_pts"] = mouth(0.9 if any(a <= t < b for a, b in yawns) else 0.05)
    res = run(make_pipe(), recs)
    counts = [r["sg4"]["yawn_count"] for r in res if r["sg4"]["valid"]]
    assert max(counts) == 3
    assert all(r["sg3"]["mouth_valid"] for r in res)
    after = [r for r in res if r["sg4"]["timestamp_ms"] > 24_500 and r["sg4"]["yawn_count"] == 3]
    assert after and after[0]["sg5"]["state"] == "DROWSY"


def test_sg1_v1_four_point_mouth_gives_no_yawn():
    """Documents why mouth_inner_pts is needed: SG3 rejects SG1's 4-point mouth_pts."""
    from sg3 import SG3

    four = [[300, 320], [330, 300], [360, 320], [330, 340]]
    assert SG3().process(0, 0, True, mouth_pts=four).mouth_valid is False


# --------------------------------------------------------------- head pose
def _fake_landmarks(rot_x_deg, w=640, h=480):
    """478 fake MediaPipe landmarks whose 6 head-pose points come from SG1's own 3D model."""
    model = np.array([(0.0, 0.0, 0.0), (0.0, -63.6, -12.5), (-43.3, 32.7, -26.0),
                      (43.3, 32.7, -26.0), (-28.9, -28.9, -24.1), (28.9, -28.9, -24.1)])
    ax = np.radians(rot_x_deg)
    rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    cam = (model @ rx.T) * np.array([1, -1, -1]) + np.array([0, 0, 600.0])  # y down, z forward
    img = np.stack([w * cam[:, 0] / cam[:, 2] + w / 2, w * cam[:, 1] / cam[:, 2] + h / 2], axis=1)

    class P:
        def __init__(self, x, y):
            self.x, self.y = x / w, y / h

    lm = [P(w / 2, h / 2) for _ in range(478)]
    for idx, (x, y) in zip((1, 152, 33, 263, 61, 291), img):
        lm[idx] = P(x, y)
    nose_minus_eyes = img[0, 1] - (img[2, 1] + img[3, 1]) / 2
    return lm, nose_minus_eyes


def test_head_down_gives_head_nod_with_configured_sign():
    cv2 = pytest.importorskip("cv2")  # noqa: F841
    pytest.importorskip("mediapipe")
    import Sg1_Pipeline as sg1
    from sg3 import SG3, SG3Config
    from sg3.types import CueFlag

    base, base_gap = _fake_landmarks(0.0)
    # pick the rotation that moves the nose DOWN relative to the eyes (= head pitched down)
    down = next(d for d in (25.0, -25.0) if _fake_landmarks(d)[1] > base_gap)
    lm, _ = _fake_landmarks(down)
    pose = sg1.estimate_head_pose(lm, 640, 480)
    hp = adapters.sg3_head_pose(pose)
    deployed = SG3(SG3Config(pitch_down_sign=config.DEFAULTS["sg3"]["pitch_down_sign"]))
    assert CueFlag.HEAD_NOD in deployed.process(0, 0, True, head_pose=hp, mouth_pts=mouth(0.1)).cue_flags
    # SG3's default sign (+1) would miss the nod with SG1's head pose:
    assert CueFlag.HEAD_NOD not in SG3().process(0, 0, True, head_pose=hp, mouth_pts=mouth(0.1)).cue_flags
    up = -down
    lm_up, _ = _fake_landmarks(up)
    hp_up = adapters.sg3_head_pose(sg1.estimate_head_pose(lm_up, 640, 480))
    assert CueFlag.HEAD_NOD not in deployed.process(0, 0, True, head_pose=hp_up, mouth_pts=mouth(0.1)).cue_flags


# ---------------------------------------------------------- live-path smoke
def test_full_pipeline_on_blank_frames_reports_no_face():
    pytest.importorskip("mediapipe")
    if not resolve("models/face_landmarker.task").exists():
        pytest.skip("models not downloaded (scripts/download_models.sh)")
    # jetson.yaml asks for the GPU delegate (board only); this test checks the wiring on any PC
    pipe = DrowsinessPipeline(config.load(DEPLOY / "configs" / "jetson.yaml",
                                          overrides={"landmarks": {"delegate": "cpu"}}))
    try:
        frame = np.full((480, 640, 3), 90, np.uint8)
        for i in range(5):
            r = pipe.process(frame, i, i * 33)
        assert r["sg1"]["face"]["face_detected"] is False
        assert r["sg2"]["eye_state"] == "unknown" and r["sg5"]["decision_valid"] is False
        for k in ("sg1", "sg2", "sg3", "sg4", "sg5", "total"):
            assert r["ms"][k] >= 0
    finally:
        pipe.close()


def test_config_rejects_unknown_section(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("camra: {source: 0}\n")
    with pytest.raises(ValueError):
        config.load(p)


def test_vendor_modules_are_unchanged_copies():
    """Guard: the vendored module code must match the hashes recorded in vendor/VENDORED.md."""
    import hashlib

    listing = (DEPLOY / "vendor" / "VENDORED.md").read_text()
    rows = [l.split("|") for l in listing.splitlines() if l.startswith("| `")]
    assert rows
    for row in rows:
        rel, sha = row[1].strip().strip("`"), row[3].strip().strip("`")
        if Path(rel).suffix == ".pyc":  # generated interpreter-specific cache, not vendored source
            continue
        assert hashlib.sha256((DEPLOY / "vendor" / rel).read_bytes()).hexdigest()[:16] == sha, rel
