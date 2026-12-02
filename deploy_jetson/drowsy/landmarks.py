"""One shared MediaPipe Face Landmarker for the whole system (SG1 stage).

The SG1 face block is built by SG1's own functions (vendor/sg1/Sg1_Pipeline.py),
unchanged. The model runs once per frame and its result is shared by SG2 and SG3,
instead of each module creating its own landmarker.

One field is added for SG3: ``face["mouth_inner_pts"]``, the 8 inner-lip points
in the order SG3's MAR expects. SG1's V1 ``mouth_pts`` (4 outer points) cannot
give an 8-point MAR. The indices are the ones SG3's own front end uses
(vendor/sg3/sg3/upstream_mediapipe.py, ``_MOUTH_PTS_IDX``). All V1 fields stay
exactly as SG1 produces them.
"""
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

import Sg1_Pipeline as sg1

# SG3 8-point inner-lip order: p1 left corner, p2-p4 upper lip, p5 right corner, p6-p8 lower lip
SG3_MOUTH_INNER_IDX = (78, 82, 13, 312, 308, 317, 14, 87)


class LandmarkStage:
    def __init__(self, model_path, face_conf_min=0.5, tracking_confidence=0.5, max_faces=1,
                 driver_region=(0.0, 0.0, 1.0, 1.0), delegate="cpu"):
        delegate = mp_python.BaseOptions.Delegate.GPU if str(delegate).lower() == "gpu" \
            else mp_python.BaseOptions.Delegate.CPU
        # Same options as SG1's create_detector(), with a configurable model path and delegate.
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path), delegate=delegate),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=int(max_faces),
            min_face_detection_confidence=face_conf_min,
            min_face_presence_confidence=face_conf_min,
            min_tracking_confidence=tracking_confidence,
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)
        self.region = tuple(driver_region)
        self._last_ts = None

    def process(self, frame_bgr, frame_id, timestamp_ms):
        """Returns (sg1_record, rois). ``sg1_record`` is SG1's V1 record (+ mouth_inner_pts)."""
        ts = int(timestamp_ms)
        if self._last_ts is not None and ts <= self._last_ts:  # VIDEO mode needs increasing timestamps
            ts = self._last_ts + 1
        self._last_ts = ts
        result = self.detector.detect_for_video(sg1.to_mp_image(frame_bgr), ts)
        record, rois = sg1.build_sg1_packet(result, frame_bgr, frame_id, int(timestamp_ms), self.region)
        face = record["face"]
        face["mouth_inner_pts"] = None
        if face["face_valid"]:
            h, w = frame_bgr.shape[:2]
            idx = sg1.select_driver_face(result, w, h, self.region)  # same face SG1 picked
            lm = result.face_landmarks[idx]
            face["mouth_inner_pts"] = [[round(lm[i].x * w, 2), round(lm[i].y * h, 2)]
                                       for i in SG3_MOUTH_INNER_IDX]
        return record, rois

    def close(self):
        self.detector.close()
