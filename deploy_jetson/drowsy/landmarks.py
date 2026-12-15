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
import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

import Sg1_Pipeline as sg1

from .head_tilt import eye_line_roll

# SG3 8-point inner-lip order: p1 left corner, p2-p4 upper lip, p5 right corner, p6-p8 lower lip
SG3_MOUTH_INNER_IDX = (78, 82, 13, 312, 308, 317, 14, 87)


class LandmarkStage:
    def __init__(self, model_path, face_conf_min=0.5, tracking_confidence=0.5, max_faces=1,
                 driver_region=(0.0, 0.0, 1.0, 1.0), delegate="cpu", input_format="auto", input_scale=1.0):
        self.delegate = str(delegate).lower()
        if self.delegate not in ("cpu", "gpu"):
            raise ValueError("landmarks.delegate must be cpu or gpu")
        # MediaPipe's GPU path uploads 4-channel images: giving it RGBA directly saves a CPU
        # conversion pass per frame. The landmarks are identical (same pixels).
        fmt = str(input_format).lower()
        if fmt not in ("auto", "rgb", "rgba"):
            raise ValueError("landmarks.input_format must be auto, rgb or rgba")
        self.rgba = fmt == "rgba" or (fmt == "auto" and self.delegate == "gpu")
        # < 1 shrinks only the image given to MediaPipe (less to convert and upload). Landmarks are
        # normalized, so SG1 still converts them with the full frame size and crops the eye/mouth
        # ROIs from the full-resolution frame.
        self.input_scale = float(input_scale)
        if not 0.25 <= self.input_scale <= 1.0:
            raise ValueError("landmarks.input_scale must be between 0.25 and 1.0")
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
        try:
            self.detector = vision.FaceLandmarker.create_from_options(options)
        except Exception as exc:
            raise RuntimeError(f"MediaPipe {self.delegate} initialization failed. "
                               "Run scripts/check_gpu.py; GPU needs a compatible GPU-enabled "
                               "MediaPipe wheel and NVIDIA EGL/GLES. No CPU fallback was used.") from exc
        self.region = tuple(driver_region)
        self._last_ts = None

    def process(self, frame_bgr, frame_id, timestamp_ms):
        """Returns (sg1_record, rois). ``sg1_record`` is SG1's V1 record (+ mouth_inner_pts)."""
        ts = int(timestamp_ms)
        if self._last_ts is not None and ts <= self._last_ts:  # VIDEO mode needs increasing timestamps
            ts = self._last_ts + 1
        self._last_ts = ts
        t0 = time.perf_counter()
        image = self._mp_image(frame_bgr)
        t1 = time.perf_counter()
        result = self.detector.detect_for_video(image, ts)
        t2 = time.perf_counter()
        record, rois = sg1.build_sg1_packet(result, frame_bgr, frame_id, int(timestamp_ms), self.region)
        face = record["face"]
        face["mouth_inner_pts"] = None
        # Keep pose and roll separately: SG1 clears its head_pose when eye/mouth ROI validation fails.
        record["head_pose_observation"] = None
        record["head_roll_observation"] = None
        if result.face_landmarks:
            h, w = frame_bgr.shape[:2]
            idx = sg1.select_driver_face(result, w, h, self.region)  # the face SG1 picked
            if idx is not None:
                lm = result.face_landmarks[idx]
                # SG1 already ran solvePnP on these landmarks for a valid face; reuse it.
                record["head_pose_observation"] = (face["head_pose"] if face["face_valid"]
                                                   else sg1.estimate_head_pose(lm, w, h))
                record["head_roll_observation"] = eye_line_roll(
                    (lm[33].x * w, lm[33].y * h), (lm[263].x * w, lm[263].y * h))
                if face["face_valid"]:
                    face["mouth_inner_pts"] = [[round(lm[i].x * w, 2), round(lm[i].y * h, 2)]
                                               for i in SG3_MOUTH_INNER_IDX]
        self.last_ms = {"sg1_preprocess": (t1 - t0) * 1000,
                        "sg1_inference": (t2 - t1) * 1000,
                        "sg1_postprocess": (time.perf_counter() - t2) * 1000}
        return record, rois

    def _mp_image(self, frame_bgr):
        if not self.rgba and self.input_scale == 1.0:
            return sg1.to_mp_image(frame_bgr)        # SG1's own conversion (BGR -> SRGB)
        img = frame_bgr
        if self.input_scale != 1.0:
            img = cv2.resize(img, None, fx=self.input_scale, fy=self.input_scale,
                             interpolation=cv2.INTER_AREA)
        if self.rgba:
            return mp.Image(image_format=mp.ImageFormat.SRGBA, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGBA))
        return mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    def close(self):
        self.detector.close()
