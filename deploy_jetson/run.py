#!/usr/bin/env python3
"""Driver drowsiness monitor: camera -> SG1 -> SG2 + SG3 -> SG4 -> SG5 -> on-screen alert.

  python3 run.py                                   # Jetson USB camera, configs/jetson.yaml
  python3 run.py --source 1                        # another /dev/video index
  python3 run.py --source csi                      # CSI camera (nvarguscamerasrc)
  python3 run.py --source clip.mp4 --no-display    # video file, headless
  python3 run.py --benchmark 600                   # 600 frames, then per-stage latency report
  python3 run.py --replay tests/data/mock_sg1_drowsy.jsonl   # no camera: replay recorded landmarks
  python3 run.py --source 0 --save demo.mp4        # also record what the window shows

Keys in the window: q / Esc = quit, r = reset the session (new driver), f = toggle fullscreen.
"""
import argparse
import csv
import json
import os
import platform
import signal
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from drowsy import config as cfgmod  # noqa: E402
from drowsy.paths import resolve  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE / "configs" / "jetson.yaml"))
    ap.add_argument("--delegate", choices=["cpu", "gpu"], help="MediaPipe delegate; no silent fallback")
    ap.add_argument("--gpio", action="store_true", help="enable physical LED/buzzer (also during replay)")
    ap.add_argument("--source", help="override camera.source (0, /dev/video0, csi, csi:1, GStreamer string, file)")
    ap.add_argument("--width", type=int)
    ap.add_argument("--height", type=int)
    ap.add_argument("--sg2-config", help="override sg2.config, e.g. vendor/sg2/configs/backup.yaml")
    ap.add_argument("--sg5-method", choices=["hybrid", "rules"])
    ap.add_argument("--no-display", action="store_true", help="headless (no window); prints status lines")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--benchmark", type=int, metavar="N", default=0,
                    help="process N frames (after 30 warm-up frames), then print a per-stage latency report")
    ap.add_argument("--report", help="write the benchmark report (JSON) to this file")
    ap.add_argument("--state-csv", help="log SG5 state changes to CSV (no images are saved)")
    ap.add_argument("--records", help="log every stage's per-frame output to JSONL")
    ap.add_argument("--replay", help="replay recorded SG1 landmark records (JSONL) instead of a camera; "
                                     "drawn as a schematic face (no images in the records)")
    ap.add_argument("--save", help="save the displayed overlay to a video file (mp4)")
    return ap.parse_args()


def display_available():
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")) or platform.system() != "Linux"


def percentile(values, q):
    v = sorted(values)
    if not v:
        return 0.0
    k = (len(v) - 1) * q / 100.0
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def benchmark_report(samples, wall_s, n_frames, src_desc, dropped, cfg):
    rep = {"device": (Path("/proc/device-tree/model").read_text(errors="ignore").strip("\x00\n")
                      if Path("/proc/device-tree/model").exists() else platform.platform()),
           "python": platform.python_version(), "source": src_desc, "frames_measured": n_frames,
           "camera_frames_dropped": dropped, "end_to_end_fps": round(n_frames / wall_s, 2) if wall_s else 0,
           "max_faces": cfg["landmarks"]["max_faces"], "delegate": cfg["landmarks"]["delegate"],
           "gpio_enabled": cfg["gpio"]["enabled"],
           "sg2_config": cfg["sg2"]["config"], "sg5_method": cfg["sg5"]["method"], "stages_ms": {}}
    try:
        import cv2, mediapipe, numpy, onnxruntime  # noqa: E401
        rep["versions"] = {"opencv": cv2.__version__, "mediapipe": getattr(mediapipe, "__version__", "?"),
                           "numpy": numpy.__version__, "onnxruntime": onnxruntime.__version__}
    except Exception:  # noqa: BLE001
        pass
    for s in sorted(set().union(*(m.keys() for m in samples))):
        vals = [m[s] for m in samples if s in m]
        rep["stages_ms"][s] = {"mean": round(sum(vals) / len(vals), 3), "p50": round(percentile(vals, 50), 3),
                               "p95": round(percentile(vals, 95), 3), "p99": round(percentile(vals, 99), 3), "max": round(max(vals), 3)}
    rep["timing_scope"] = "Host wall-clock timings. capture_to_gpio starts after OpenCV read; excludes sensor/USB buffering and physical buzzer response. Replay excludes camera and MediaPipe."
    return rep


def main():
    args = parse_args()
    over = {"camera": {}, "sg2": {}, "sg5": {}, "display": {}}
    if args.delegate:
        over["landmarks"] = {"delegate": args.delegate}
    if args.gpio:
        over["gpio"] = {"enabled": True}
    if args.source is not None:
        over["camera"]["source"] = args.source
    if args.width:
        over["camera"]["width"] = args.width
    if args.height:
        over["camera"]["height"] = args.height
    if args.sg2_config:
        over["sg2"]["config"] = args.sg2_config
    if args.sg5_method:
        over["sg5"]["method"] = args.sg5_method
    if args.fullscreen:
        over["display"]["fullscreen"] = True
    cfg = cfgmod.load(args.config, over)

    from drowsy.camera import FrameSource
    from drowsy.pipeline import DrowsinessPipeline
    from drowsy import display

    show = not args.no_display and (cfg["display"]["enabled"] is True or
                                    (cfg["display"]["enabled"] == "auto" and display_available()))
    if not args.no_display and not show:
        print("[run] no desktop display found: running headless (use the Jetson desktop or `export DISPLAY=:0`)",
              file=sys.stderr)

    pipe = DrowsinessPipeline(cfg, with_landmarks=not args.replay)
    cam = cfg["camera"]
    if args.replay:
        from drowsy.replay import ReplaySource

        src = ReplaySource(resolve(args.replay), realtime=show)
    else:
        src = FrameSource(cam["source"], cam["width"], cam["height"], cam["fps"], cam["fourcc"], cam["threaded"])
    warmup_ms = pipe.sg4.config.warmup_ms
    src_desc = src.describe()
    print(f"[run] source {src_desc} | SG2 {pipe.sg2.config_name} (CNN {'on' if pipe.sg2_uses_cnn else 'off'}) | "
          f"SG5 {cfg['sg5']['method']} | display {'on' if show else 'off'}", file=sys.stderr)

    win = display.Window(cfg["display"]["window_name"], cfg["display"]["fullscreen"]) if show else None
    state_csv_path = args.state_csv or cfg["logging"]["state_csv"]
    records_path = args.records or cfg["logging"]["records_jsonl"]
    state_csv = open(resolve(state_csv_path), "w", newline="") if state_csv_path else None
    state_writer = csv.writer(state_csv) if state_csv else None
    if state_writer:
        state_writer.writerow(["frame_id", "timestamp_ms", "state", "drowsiness_score", "alarm_flag",
                               "perclos", "longest_closure_ms", "yawn_count"])
    records = open(resolve(records_path), "w") if records_path else None
    writer = None
    show_or_save = show or bool(args.save)

    stop = {"flag": False}
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))

    warm, bench = 30, args.benchmark
    limit = args.max_frames or (warm + bench if bench else 0)
    samples, fps, last_t, last_state, n, t_bench0, t_first = [], 0.0, time.perf_counter(), "unset", 0, None, None
    fullscreen = cfg["display"]["fullscreen"]
    from drowsy.gpio_alert import GPIOAlert
    gpio = None
    t_loop_end = time.perf_counter()
    dropped_start = src.dropped
    t_bench_end = None
    try:
        gpio = GPIOAlert(**cfg["gpio"])
        for fid, ts, frame in src:
            if stop["flag"]:
                break
            t_frame = time.perf_counter()
            capture_wait_ms = (t_frame - t_loop_end) * 1000
            t_first = ts if t_first is None else t_first
            res = pipe.process_sg1_record(src.record) if args.replay else pipe.process(frame, fid, ts)
            now = time.perf_counter()
            fps = 1.0 / max(now - last_t, 1e-6) if n == 0 else 0.9 * fps + 0.1 / max(now - last_t, 1e-6)
            last_t = now
            n += 1
            if bench and n == warm + 1:
                t_bench0 = t_loop_end
                dropped_start = src.dropped

            d = res["sg5"]
            t_gpio = time.perf_counter()
            gpio.update(d)
            res["ms"]["gpio"] = (time.perf_counter() - t_gpio) * 1000
            if not args.replay and src.live and src.last_capture_monotonic is not None:
                res["ms"]["capture_to_gpio"] = (time.monotonic() - src.last_capture_monotonic) * 1000
            state = d["state"] if d["decision_valid"] else None
            if state != last_state:
                if state_writer:
                    s4 = res["sg4"]
                    state_writer.writerow([fid, ts, state, d["drowsiness_score"], d["alarm_flag"],
                                           s4["perclos"], s4["longest_closure_ms"], s4["yawn_count"]])
                    state_csv.flush()
                if not show:
                    print(f"[run] t={ts / 1000:7.1f}s frame {fid}: state -> {state}"
                          f"{'  *** DROWSINESS ALERT ***' if d['alarm_flag'] else ''}", file=sys.stderr)
                last_state = state
            t_output = time.perf_counter()

            if show_or_save:
                extra = "replay (recorded landmarks)" if args.replay else (f"dropped {src.dropped}" if src.live else None)
                shown_fps = src.nominal_fps if args.replay and not show else fps
                img = display.render(frame, res, shown_fps, warmup_ms, ts - t_first, cfg["display"]["show_landmarks"],
                                     extra=extra)
                if args.save:
                    import cv2

                    if writer is None:
                        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"),
                                                 src.nominal_fps, (img.shape[1], img.shape[0]))
                    writer.write(img)
                key = win.show(img) if win else -1
                if key in (ord("q"), 27):
                    stop["flag"] = True
                if key == ord("r"):
                    pipe.reset()
                    gpio.update({})
                    last_state = "unset"
                if key == ord("f"):
                    fullscreen = not fullscreen
                    import cv2

                    cv2.setWindowProperty(win.name, cv2.WND_PROP_FULLSCREEN,
                                          cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
            if not win and not bench and n % 150 == 0:

                print(f"[run] {n} frames, {fps:.1f} fps, landmarks {res['ms']['sg1']:.1f} ms", file=sys.stderr)
            res["ms"]["display_and_save"] = (time.perf_counter() - t_output) * 1000
            res["ms"]["capture_wait"] = capture_wait_ms
            t_log = time.perf_counter()
            if records:
                records.write(json.dumps(res) + "\n")
            res["ms"]["logging"] = (time.perf_counter() - t_log) * 1000
            t_loop_end = time.perf_counter()
            res["ms"]["loop"] = (t_loop_end - t_frame) * 1000 + capture_wait_ms
            if bench and n > warm:
                samples.append(dict(res["ms"]))
                t_bench_end = t_loop_end
            if stop["flag"] or (limit and n >= limit):
                break
    finally:
        if gpio is not None:
            gpio.close()
        src.close()
        pipe.close()
        if win:
            win.close()
        if writer is not None:
            writer.release()
        if state_csv:
            state_csv.close()
        if records:
            records.close()

    if bench:
        if not samples:
            sys.exit("[run] benchmark: no frames measured (source too short?)")
        rep = benchmark_report(samples, t_bench_end - t_bench0, len(samples), src_desc,
                               src.dropped - dropped_start, cfg)
        text = json.dumps(rep, indent=2)
        print(text)
        if args.report:
            Path(args.report).write_text(text + "\n")
    print(f"[run] done: {n} frames", file=sys.stderr)


if __name__ == "__main__":
    main()
