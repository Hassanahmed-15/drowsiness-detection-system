#!/usr/bin/env python3
"""Pre-flight check on the Jetson: board, software stack, models and cameras. Changes nothing.

    python3 scripts/check_jetson.py              # prints a report, exit 1 if something critical is missing
    python3 scripts/check_jetson.py --camera 0   # also grab 60 frames and measure the camera's real FPS
"""
import argparse
import hashlib
import glob
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

DEPLOY = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DEPLOY))
MODELS = {"face_landmarker.task": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
          "eye_state_cnn_v2.onnx": "e819f4757ed8dd671f2284f394b6429b2fd1f484061ddbf641a9152d361ee955"}
fails = []


def row(status, name, detail):
    print(f"[{status:4}] {name:22} {detail}")
    if status == "FAIL":
        fails.append(name)


def sh(cmd):
    exe = shutil.which(cmd[0])
    if not exe:
        return None
    try:
        return subprocess.run([exe, *cmd[1:]], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def read(p):
    try:
        return Path(p).read_text(errors="ignore").replace("\x00", "").strip()
    except OSError:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", help="camera source to test (e.g. 0, /dev/video0, csi)")
    args = ap.parse_args()

    model = read("/proc/device-tree/model")
    row("OK" if model and "Jetson" in model else "WARN", "Board", model or "not a Jetson")
    l4t = read("/etc/nv_tegra_release")
    row("OK" if l4t else "WARN", "L4T", (l4t or "unknown").splitlines()[0])
    jp = sh(["dpkg-query", "-W", "-f=${Version}", "nvidia-jetpack"])
    row("INFO", "JetPack meta-package", jp or "not installed (not needed: the pipeline runs on the CPU)")
    row("INFO", "Power mode", (sh(["nvpmodel", "-q"]) or "unknown").replace("\n", " | "))
    row("OK" if sys.version_info[:2] >= (3, 9) else "FAIL", "Python", f"{sys.version.split()[0]} ({sys.executable})")

    try:
        import cv2
        gst = next((l.split(":", 1)[1].strip() for l in cv2.getBuildInformation().splitlines() if "GStreamer:" in l), "?")
        venv_cv2 = ".venv" in cv2.__file__
        row("FAIL" if venv_cv2 else "OK", "OpenCV", f"{cv2.__version__} GStreamer {gst} ({cv2.__file__})")
        if venv_cv2:
            print("        pip OpenCV inside the venv hides the system build: pip uninstall opencv-python opencv-contrib-python")
    except Exception as exc:  # noqa: BLE001
        row("FAIL", "OpenCV", f"import failed: {exc}")
    for mod, attr in (("numpy", "__version__"), ("mediapipe", "__version__"), ("onnxruntime", "__version__"),
                      ("yaml", "__version__"), ("pandas", "__version__")):
        try:
            m = __import__(mod)
            extra = f" providers {m.get_available_providers()}" if mod == "onnxruntime" else ""
            row("OK", mod, f"{getattr(m, attr, '?')}{extra}")
        except Exception as exc:  # noqa: BLE001
            row("FAIL", mod, f"import failed: {exc.__class__.__name__}: {exc}")

    for name, sha in MODELS.items():
        p = DEPLOY / "models" / name
        if not p.exists():
            row("FAIL", name, "missing: run scripts/download_models.sh")
        else:
            ok = hashlib.sha256(p.read_bytes()).hexdigest() == sha
            row("OK" if ok else "FAIL", name, "SHA-256 ok" if ok else "SHA-256 mismatch: re-run download_models.sh")

    nodes = sorted(glob.glob("/dev/video[0-9]*"))
    for n in nodes:
        name = read(f"/sys/class/video4linux/{Path(n).name}/name")
        row("OK" if os.access(n, os.R_OK | os.W_OK) else "WARN", n, f"{name} (read/write {os.access(n, os.R_OK | os.W_OK)})")
    if not nodes:
        row("WARN", "Cameras", "no /dev/video* (USB camera not connected?)")
    fmts = sh(["v4l2-ctl", "-d", "/dev/video0", "--list-formats-ext"])
    if fmts:
        has = [f for f in ("MJPG", "YUYV") if f in fmts]
        row("INFO", "/dev/video0 formats", ", ".join(has) or "see v4l2-ctl --list-formats-ext")
    row("INFO", "Display", os.environ.get("DISPLAY") or "none (use --no-display, or run on the Jetson desktop)")

    if args.camera is not None:
        from drowsy.camera import FrameSource

        try:
            src = FrameSource(args.camera, threaded=False)
            desc = src.describe()
            n, t0 = 0, time.monotonic()
            for _ in range(60):
                if src.read() is None:
                    break
                n += 1
            dt = time.monotonic() - t0
            src.close()
            row("OK" if n == 60 else "FAIL", "Camera capture", f"{desc}: {n} frames, {n / dt:.1f} fps measured")
        except Exception as exc:  # noqa: BLE001
            row("FAIL", "Camera capture", str(exc))

    print("\nRESULT:", "ready" if not fails else f"{len(fails)} problem(s): {', '.join(fails)}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
