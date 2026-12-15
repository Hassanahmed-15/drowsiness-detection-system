"""End-to-end per-frame pipeline: SG1 -> SG2 + SG3 -> SG4 -> SG5."""
import time

from sg2_eye import EyeStateModule, load_config as load_sg2_config
from sg2_eye.module import to_jsonable
from sg3 import SG3, SG3Config
from sg4 import SG4Config, TemporalAnalyzer
from decision_rules import make_decision
from hybrid_fusion import hybrid_decision

from .head_down import HeadDownMonitor, apply_head_down
from .head_tilt import HeadTiltMonitor, apply_head_tilt, roll_from_face_block
from . import adapters
from .paths import resolve

SG5_METHODS = {"hybrid": hybrid_decision, "rules": make_decision}
STAGES = ("sg1", "sg2", "sg3", "sg4", "sg5")


class DrowsinessPipeline:
    """Stateful pipeline for one driver session. Call reset() when the driver changes."""

    def __init__(self, cfg, with_landmarks=True):
        self.cfg = cfg
        self.head_down = HeadDownMonitor(**cfg["head_down"])
        self.head_tilt = HeadTiltMonitor(**cfg["head_tilt"])
        self.landmarks = None
        if with_landmarks:
            from .landmarks import LandmarkStage  # needs mediapipe

            lm = cfg["landmarks"]
            model = resolve(lm["model"])
            if not model.exists():
                raise FileNotFoundError(f"face landmarker model not found: {model} "
                                        f"(run scripts/download_models.sh)")
            self.landmarks = LandmarkStage(model, lm["face_conf_min"], lm["tracking_confidence"],
                                           lm["max_faces"], lm["driver_region"], lm["delegate"],
                                           lm["input_format"], lm["input_scale"])

        sg2_cfg = load_sg2_config(resolve(cfg["sg2"]["config"]))
        if "model_path" in sg2_cfg["classifier"] and cfg["sg2"].get("cnn_model"):
            sg2_cfg["classifier"]["model_path"] = str(resolve(cfg["sg2"]["cnn_model"]))
        self.sg2 = EyeStateModule(sg2_cfg)
        self.sg3 = SG3(SG3Config(**cfg.get("sg3", {})))
        self.sg4 = TemporalAnalyzer(SG4Config.load(resolve(cfg["sg4"]["config"])))
        method = cfg["sg5"]["method"]
        if method not in SG5_METHODS:
            raise ValueError(f"sg5.method must be one of {sorted(SG5_METHODS)}, got {method!r}")
        self.sg5 = SG5_METHODS[method]
        self.sg2_uses_cnn = bool(getattr(self.sg2.classifier, "cnn_available", False)
                                 or self.sg2.classifier.name == "cnn")

    def reset(self):
        self.head_down.reset()
        self.head_tilt.reset()
        self.sg2.reset()
        self.sg4.reset()

    def process(self, frame_bgr, frame_id, timestamp_ms):
        """Camera frame -> full result. Runs the shared landmark stage first."""
        t0 = time.perf_counter()
        sg1_record, _rois = self.landmarks.process(frame_bgr, frame_id, timestamp_ms)
        ms = {"sg1": 1000 * (time.perf_counter() - t0)}
        ms.update(self.landmarks.last_ms)
        return self._downstream(sg1_record, frame_bgr, ms)

    def process_sg1_record(self, sg1_record, frame_bgr=None):
        """Recorded SG1 V1 record (+ optional frame for the SG2 CNN) -> full result."""
        return self._downstream(sg1_record, frame_bgr, {"sg1": 0.0})

    def _downstream(self, sg1_record, frame_bgr, ms):
        face = sg1_record["face"]
        t = time.perf_counter()
        sg2_rec = self.sg2.process(adapters.sg2_input(sg1_record), frame_bgr)
        ms["sg2"] = 1000 * (time.perf_counter() - t)

        t = time.perf_counter()
        sg3_block = self.sg3.process(
            frame_id=sg1_record["frame_id"], timestamp_ms=sg1_record["timestamp_ms"],
            face_valid=face["face_valid"], head_pose=adapters.sg3_head_pose(face["head_pose"]),
            mouth_pts=face.get("mouth_inner_pts")).to_dict()
        ms["sg3"] = 1000 * (time.perf_counter() - t)

        t = time.perf_counter()
        sg4_out = self.sg4.update(adapters.sg4_input(sg1_record, sg2_rec, sg3_block))
        ms["sg4"] = 1000 * (time.perf_counter() - t)

        t = time.perf_counter()
        pose = sg1_record.get("head_pose_observation")
        if pose is None and face["face_valid"]:
            pose = face["head_pose"]
        head_down = self.head_down.update(pose, sg1_record["timestamp_ms"])
        # Live frames carry the roll measured on the landmarks (also when SG1 marks the face
        # invalid); recorded/replayed records fall back to SG1's eye points.
        roll = sg1_record.get("head_roll_observation")
        if roll is None:
            roll = roll_from_face_block(face)
        head_tilt = self.head_tilt.update(roll, sg1_record["timestamp_ms"])
        sg5_out = apply_head_tilt(apply_head_down(self.sg5(sg4_out), head_down), head_tilt)
        ms["sg5"] = 1000 * (time.perf_counter() - t)
        ms["total"] = sum(ms[s] for s in STAGES)
        return {"sg1": sg1_record, "sg2": to_jsonable(sg2_rec), "sg3": sg3_block,
                "sg4": sg4_out, "sg5": sg5_out, "head_down": head_down, "head_tilt": head_tilt,
                "ms": ms}

    def close(self):
        if self.landmarks is not None:
            self.landmarks.close()
