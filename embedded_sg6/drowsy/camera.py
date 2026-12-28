"""Frame sources for the Jetson: USB (V4L2), CSI (Argus/GStreamer), GStreamer string, or a video file.

Live sources are read on a background thread that keeps only the newest frame,
so a slow frame never builds a backlog (latency stays one frame, not seconds).
Timestamps come from a monotonic clock at capture time; video files use
frame_index / fps so replays are deterministic.
"""
import os
import platform
import re
import subprocess
import threading
import time

import cv2

# UVC control that lets the camera lengthen exposure past one frame period in dim light,
# which silently drops a 30 fps webcam to 15 fps. Kernel 5.x+ name first, then the old name.
_DYNAMIC_FPS_CTRLS = ("exposure_dynamic_framerate", "exposure_auto_priority")


def fix_v4l2_framerate(device):
    """Switch off the camera's dynamic frame rate (Linux USB/V4L2 only). Returns a status note."""
    if platform.system() != "Linux":
        return "fixed_framerate: not Linux, skipped"
    path = device if str(device).startswith("/dev/") else f"/dev/video{device}"
    try:
        ctrls = subprocess.run(["v4l2-ctl", "-d", path, "--list-ctrls"], capture_output=True,
                               text=True, timeout=3).stdout
    except FileNotFoundError:
        return "fixed_framerate: v4l2-ctl not found (sudo apt install v4l-utils)"
    except subprocess.TimeoutExpired:
        return "fixed_framerate: v4l2-ctl timed out"
    for name in _DYNAMIC_FPS_CTRLS:
        if re.search(rf"^\s*{name}\b", ctrls, re.M):
            r = subprocess.run(["v4l2-ctl", "-d", path, "-c", f"{name}=0"], capture_output=True,
                               text=True, timeout=3)
            return f"{name}=0" if r.returncode == 0 else f"{name} not set: {r.stderr.strip()}"
    return "fixed_framerate: camera has no dynamic-framerate control"


def csi_pipeline(sensor_id=0, width=1280, height=720, fps=30):
    return (f"nvarguscamerasrc sensor-id={sensor_id} ! "
            f"video/x-raw(memory:NVMM),width={width},height={height},framerate={fps}/1 ! "
            f"nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! "
            f"appsink drop=1 max-buffers=1")


def _open(source, width, height, fps, fourcc):
    s = str(source)
    if s.startswith("csi"):
        sensor = int(s.split(":")[1]) if ":" in s else 0
        return cv2.VideoCapture(csi_pipeline(sensor, width, height, fps), cv2.CAP_GSTREAMER), "csi"
    if "!" in s:  # a full GStreamer pipeline ending in appsink
        return cv2.VideoCapture(s, cv2.CAP_GSTREAMER), "gstreamer"
    if s.isdigit() or s.startswith("/dev/video"):
        dev = int(s) if s.isdigit() else s
        # V4L2 only exists on Linux; macOS uses AVFoundation, Windows MSMF/DirectShow (CAP_ANY picks them)
        backend = cv2.CAP_V4L2 if platform.system() == "Linux" else cv2.CAP_ANY
        cap = cv2.VideoCapture(dev, backend)
        if fourcc:  # must be set before the size on most UVC cameras
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap, "usb"
    if not os.path.exists(s):
        raise FileNotFoundError(f"video source not found: {s}")
    return cv2.VideoCapture(s), "file"


class FrameSource:
    """Iterate (frame_id, timestamp_ms, frame). ``kind`` is usb | csi | gstreamer | file."""

    def __init__(self, source, width=640, height=480, fps=30, fourcc="MJPG", threaded=True,
                 fixed_framerate=True):
        self.cap, self.kind = _open(source, width, height, fps, fourcc)
        if not self.cap.isOpened():
            hint = " (check `ls /dev/video*`, permissions (video group), or try --source 1)" \
                if self.kind == "usb" else ""
            raise RuntimeError(f"could not open video source {source!r}{hint}")
        self.note = fix_v4l2_framerate(source) if self.kind == "usb" and fixed_framerate else None
        self.capture_fps = 0.0          # frames per second the camera actually delivers
        self._last_capture = None
        self.live = self.kind != "file"
        self.file_fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.nominal_fps = self.file_fps if not self.live else float(fps)
        self.frame_id = 0
        self.dropped = 0
        self._t0 = time.monotonic()
        self.last_capture_monotonic = None
        self._stop = False
        self._thread = None
        if self.live and threaded:
            self._lock = threading.Condition()
            self._latest = None  # (timestamp_ms, frame)
            self._ended = False
            self._thread = threading.Thread(target=self._reader, daemon=True)
            self._thread.start()

    def describe(self):
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        f = self.cap.get(cv2.CAP_PROP_FPS)
        cc = int(self.cap.get(cv2.CAP_PROP_FOURCC))
        fourcc = "".join(chr((cc >> 8 * i) & 0xFF) for i in range(4)) if cc > 0 else "?"
        note = f", {self.note}" if self.note else ""
        return f"{self.kind} {w}x{h} @ {f:.1f} fps, fourcc {fourcc}{note}"

    def _now_ms(self):
        return int((time.monotonic() - self._t0) * 1000)

    def _measure(self, captured):
        if self._last_capture is not None:
            rate = 1.0 / max(captured - self._last_capture, 1e-6)
            self.capture_fps = rate if self.capture_fps == 0 else 0.9 * self.capture_fps + 0.1 * rate
        self._last_capture = captured

    def _reader(self):
        while not self._stop:
            ok, frame = self.cap.read()
            captured = time.monotonic()
            self._measure(captured)
            ts = int((captured - self._t0) * 1000)
            with self._lock:
                if not ok:
                    self._ended = True
                    self._lock.notify_all()
                    return
                if self._latest is not None:
                    self.dropped += 1
                self._latest = (ts, frame, captured)
                self._lock.notify_all()

    def read(self, timeout_s=5.0):
        """Next frame as (frame_id, timestamp_ms, frame), or None when the source ends."""
        if self._thread is not None:
            with self._lock:
                if self._latest is None and not self._ended:
                    self._lock.wait(timeout_s)
                if self._latest is None:
                    return None
                ts, frame, self.last_capture_monotonic = self._latest
                self._latest = None
        else:
            ok, frame = self.cap.read()
            if not ok:
                return None
            self.last_capture_monotonic = time.monotonic()
            self._measure(self.last_capture_monotonic)
            ts = round(self.frame_id * 1000.0 / self.file_fps) if not self.live else self._now_ms()
        fid = self.frame_id
        self.frame_id += 1
        return fid, ts, frame

    def __iter__(self):
        while True:
            item = self.read()
            if item is None:
                return
            yield item

    def close(self):
        self._stop = True
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.cap.release()
