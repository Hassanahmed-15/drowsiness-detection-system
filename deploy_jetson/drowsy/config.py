"""Deployment configuration (YAML). Every key has a default, so a partial file works."""
import copy

import yaml

from .paths import resolve

DEFAULTS = {
    "camera": {
        "source": "0",          # "0" = /dev/video0 (USB), "csi" / "csi:1", a GStreamer pipeline, or a video file
        "width": 640,
        "height": 480,
        "fps": 30,
        "fourcc": "MJPG",       # USB webcams deliver 640x480@30 reliably only as MJPG
        "threaded": True,       # live sources: always process the newest frame, drop stale ones
        # USB (V4L2) cameras halve their frame rate in dim light by lengthening exposure
        # ("exposure dynamic framerate"). true = switch that off so the camera keeps its fps.
        "fixed_framerate": True,
    },
    "landmarks": {
        "model": "models/face_landmarker.task",
        "face_conf_min": 0.5,   # SG1 default (Config A)
        "tracking_confidence": 0.5,
        "max_faces": 1,         # SG1 default is 3; see JETSON_DEPLOYMENT.md "max_faces"
        "driver_region": [0.0, 0.0, 1.0, 1.0],
        "delegate": "cpu",      # "gpu" requires a GPU-enabled build; run scripts/check_gpu.py
        "input_format": "auto", # auto = RGBA for the GPU (no extra conversion), RGB for the CPU
        "input_scale": 1.0,     # < 1 = smaller image for MediaPipe only (HARDWARE_AND_GPU.md section 5)
    },
    "head_down": {"enabled": True, "pitch_down_sign": -1.0, "neutral_pitch_deg": 0.0,
                  "enter_deg": 20.0, "exit_deg": 15.0, "hold_ms": 1000, "max_gap_ms": 500},
    "head_tilt": {"enabled": True, "neutral_roll_deg": 0.0, "enter_deg": 25.0, "exit_deg": 18.0,
                  "hold_ms": 1500, "max_gap_ms": 500},
    # One GPIO pin drives one MOSFET; the LED and buzzer are both its load (HARDWARE_AND_GPU.md).
    # an alert returns to NORMAL after this many seconds of alert behaviour (0 = wait for SG4's window)
    "recovery": {"release_after_s": 12.0},
    "gpio": {"enabled": False, "pin": 29, "extra_pins": [], "mode": "toggle", "toggle_hz": 4.0,
             "trigger": "alarm", "active_high": True},
    "sg2": {
        "config": "vendor/sg2/configs/primary.yaml",
        "cnn_model": "models/eye_state_cnn_v2.onnx",
    },
    "sg3": {
        # SG1's solvePnP reports pitch < 0 for head DOWN; SG3 expects pitch > 0 for down.
        "pitch_down_sign": -1.0,
    },
    "sg4": {"config": "vendor/sg4/config/sg4_default.json"},
    "sg5": {"method": "hybrid"},    # "hybrid" (SG5 primary) or "rules" (SG5 backup)
    "display": {
        "enabled": "auto",          # auto = on if a desktop session is available
        "window_name": "Driver drowsiness monitor",
        "fullscreen": False,
        "show_landmarks": True,
    },
    "performance": {
        # OpenCV's own thread pool competes with MediaPipe, the camera thread and the display
        # thread for the Orin Nano's 6 cores; 2 is plenty for this pipeline's small images.
        "opencv_threads": 2,
    },
    "logging": {
        "state_csv": None,          # CSV of state changes (no images are ever saved)
        "records_jsonl": None,      # every stage's per-frame output (large)
    },
}


def _merge(base, override):
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load(path=None, overrides=None):
    data = {}
    if path:
        with open(resolve(path), encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    unknown = set(data) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown config sections: {sorted(unknown)}")
    return _merge(_merge(DEFAULTS, data), overrides or {})
