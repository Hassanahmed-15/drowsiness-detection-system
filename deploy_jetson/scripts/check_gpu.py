#!/usr/bin/env python3
"""Exercise the requested delegate with real synchronous inference; never fall back."""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--delegate', choices=('gpu', 'cpu'), default='gpu')
    ap.add_argument('--image', help='Optional face image; blank images exercise detection only')
    ap.add_argument('--frames', type=int, default=60)
    ap.add_argument('--report')
    args = ap.parse_args()
    if args.frames < 1:
        ap.error('--frames must be positive')
    report = {'requested_delegate': args.delegate, 'python': sys.version, 'platform': platform.platform()}
    for name, path in [('board', '/proc/device-tree/model'), ('l4t', '/etc/nv_tegra_release')]:
        report[name] = Path(path).read_text().strip('\0\n') if Path(path).exists() else None
    stage = None
    try:
        import cv2
        import numpy as np
        import mediapipe as mp
        from drowsy.landmarks import LandmarkStage
        from drowsy.paths import resolve
        report['mediapipe'] = mp.__version__
        frame = cv2.imread(args.image) if args.image else np.zeros((480, 640, 3), np.uint8)
        if frame is None:
            raise ValueError('Could not read --image')
        t = time.perf_counter()
        stage = LandmarkStage(resolve('models/face_landmarker.task'), delegate=args.delegate)
        report['initialization_ms'] = (time.perf_counter() - t) * 1000
        samples, faces = [], 0
        for i in range(args.frames + 10):
            t = time.perf_counter()
            record, _ = stage.process(frame, i, i * 33)
            elapsed = (time.perf_counter() - t) * 1000
            if i >= 10:
                samples.append(elapsed)
                faces += int(record['face']['face_detected'])
        report.update(status='passed', frames=args.frames, frames_with_face=faces,
                      mean_ms=float(np.mean(samples)), p50_ms=float(np.percentile(samples, 50)),
                      p95_ms=float(np.percentile(samples, 95)), p99_ms=float(np.percentile(samples, 99)))
        report['scope'] = ('Requested delegate initialized and inference completed; inspect runtime logs '
                           'and tegrastats for hardware execution. Some graph operations remain on CPU. '
                           'A blank input does not benchmark the face landmark network.')
    except Exception as exc:
        report.update(status='failed', error=str(exc), cause=str(exc.__cause__) if exc.__cause__ else None)
    finally:
        if stage is not None:
            stage.close()
    text = json.dumps(report, indent=2)
    print(text)
    if args.report:
        Path(args.report).write_text(text + '\n')
    return 0 if report['status'] == 'passed' else 1


if __name__ == '__main__':
    sys.exit(main())
