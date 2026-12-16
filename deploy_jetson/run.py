#!/usr/bin/env python3
"""Driver drowsiness monitor: camera -> SG1 -> SG2 + SG3 -> SG4 -> SG5 -> on-screen alert + GPIO.

  python3 run.py                                   # Jetson USB camera, configs/jetson.yaml
  python3 run.py --delegate gpu --gpio             # MediaPipe on the GPU, LED/buzzer MOSFET on pin 29
  python3 run.py --source 1                        # another /dev/video index
  python3 run.py --source csi                      # CSI camera (nvarguscamerasrc)
  python3 run.py --source clip.mp4 --no-display    # video file, headless
  python3 run.py --benchmark 600                   # 600 frames, then per-stage latency report
  python3 run.py --replay tests/data/mock_sg1_drowsy.jsonl   # no camera: replay recorded landmarks
  python3 run.py --source 0 --save demo.mp4        # also record what the window shows

Keys in the window: q / Esc = quit, r = reset the session (new driver), f = toggle fullscreen.

Threads (so the slow parts run side by side instead of one after another):
  camera thread      reads frames, keeps only the newest one         (drowsy/camera.py)
  processing thread  MediaPipe -> SG1..SG5 -> GPIO, for every frame it gets
  main thread        draws and shows the newest result (GUI must stay on the main thread)
The GPIO output is set by the processing thread straight after SG5, so drawing the
window never delays the alarm.
"""
import argparse
import collections
import csv
import json
import os
import platform
import signal
import sys
import threading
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
    ap.add_argument("--input-scale", type=float, help="override landmarks.input_scale (e.g. 0.75)")
    ap.add_argument("--gpio", action="store_true", help="enable the GPIO alarm output (also during replay)")
    ap.add_argument("--gpio-mode", choices=["steady", "toggle"], help="override gpio.mode")
    ap.add_argument("--toggle-hz", type=float, help="LED blink speed in Hz (default 8)")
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


def stats(vals):
    return {"mean": round(sum(vals) / len(vals), 3), "p50": round(percentile(vals, 50), 3),
            "p95": round(percentile(vals, 95), 3), "p99": round(percentile(vals, 99), 3), "max": round(max(vals), 3)}


def benchmark_report(samples, wall_s, n_frames, src_desc, dropped, cfg, extra):
    rep = {"device": (Path("/proc/device-tree/model").read_text(errors="ignore").strip("\x00\n")
                      if Path("/proc/device-tree/model").exists() else platform.platform()),
           "python": platform.python_version(), "source": src_desc, "frames_measured": n_frames,
           "camera_frames_dropped": dropped, "end_to_end_fps": round(n_frames / wall_s, 2) if wall_s else 0,
           "max_faces": cfg["landmarks"]["max_faces"], "delegate": cfg["landmarks"]["delegate"],
           "input_scale": cfg["landmarks"]["input_scale"],
           "gpio_enabled": cfg["gpio"]["enabled"],
           "sg2_config": cfg["sg2"]["config"], "sg5_method": cfg["sg5"]["method"], "stages_ms": {}}
    rep.update(extra)
    try:
        import cv2, mediapipe, numpy, onnxruntime  # noqa: E401
        rep["versions"] = {"opencv": cv2.__version__, "mediapipe": getattr(mediapipe, "__version__", "?"),
                           "numpy": numpy.__version__, "onnxruntime": onnxruntime.__version__}
    except Exception:  # noqa: BLE001
        pass
    for s in sorted(set().union(*(m.keys() for m in samples))):
        rep["stages_ms"][s] = stats([m[s] for m in samples if s in m])
    rep["timing_scope"] = ("Host wall-clock timings. Processing (SG1-SG5 + GPIO) and display run on separate "
                           "threads: end_to_end_fps is the processing rate; display_and_save is timed on the "
                           "display thread. capture_to_gpio starts after OpenCV read; excludes sensor/USB "
                           "buffering and physical buzzer response. Replay excludes camera and MediaPipe.")
    return rep


class Mailbox:
    """Hands results from the processing thread to the display (main) thread.

    keep_all=False: only the newest result is kept, so the window never lags behind.
    keep_all=True:  every result is delivered in order (needed when saving a video);
                    the processing thread waits if the display falls 4 results behind.
    """

    def __init__(self, keep_all):
        self.keep_all = keep_all
        self._cond = threading.Condition()
        self._items = collections.deque()
        self.closed = False
        self.skipped = 0

    def put(self, item):
        with self._cond:
            if self.keep_all:
                while len(self._items) >= 4 and not self.closed:
                    self._cond.wait(0.1)
            elif self._items:
                self.skipped += len(self._items)
                self._items.clear()
            self._items.append(item)
            self._cond.notify_all()

    def get(self, timeout=0.03):
        with self._cond:
            if not self._items and not self.closed:
                self._cond.wait(timeout)
            if not self._items:
                return None
            item = self._items.popleft()
            self._cond.notify_all()
            return item

    def finished(self):
        with self._cond:
            return self.closed and not self._items

    def close(self):
        with self._cond:
            self.closed = True
            self._cond.notify_all()


def main():
    args = parse_args()
    over = {"camera": {}, "sg2": {}, "sg5": {}, "display": {}, "gpio": {}}
    over["landmarks"] = {}
    if args.delegate:
        over["landmarks"]["delegate"] = args.delegate
    if args.input_scale:
        over["landmarks"]["input_scale"] = args.input_scale
    if args.gpio:
        over["gpio"]["enabled"] = True
    if args.gpio_mode:
        over["gpio"]["mode"] = args.gpio_mode
    if args.toggle_hz:
        over["gpio"]["toggle_hz"] = args.toggle_hz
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

    import cv2

    cv2.setNumThreads(int(cfg["performance"]["opencv_threads"]))
    from drowsy.camera import FrameSource
    from drowsy.pipeline import DrowsinessPipeline
    from drowsy.gpio_alert import GPIOAlert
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
        try:
            src = FrameSource(cam["source"], cam["width"], cam["height"], cam["fps"], cam["fourcc"],
                              cam["threaded"], cam["fixed_framerate"])
        except Exception as exc:
            pipe.close()   # close MediaPipe cleanly, so only the real error is shown
            sys.exit(f"[run] {exc}\n[run] list cameras with: v4l2-ctl --list-devices ; "
                     f"see what uses them: sudo fuser -v /dev/video*")
    warmup_ms = pipe.sg4.config.warmup_ms
    src_desc = src.describe()
    g = cfg["gpio"]
    blink = f" {g['toggle_hz']:g} Hz" if g["mode"] == "toggle" else ""
    gpio_desc = (f"GPIO pin {g.get('led_pin') or g['pin']} {g['mode']}{blink}" if g["enabled"] else "GPIO off")
    lm = cfg["landmarks"]
    scale = f" x{lm['input_scale']:g}" if lm["input_scale"] != 1 else ""
    print(f"[run] source {src_desc} | SG1 delegate {lm['delegate']}{scale} | "
          f"SG2 {pipe.sg2.config_name} (CNN {'on' if pipe.sg2_uses_cnn else 'off'}) | "
          f"SG5 {cfg['sg5']['method']} | display {'on' if show else 'off'} | {gpio_desc}", file=sys.stderr)

    state_csv_path = args.state_csv or cfg["logging"]["state_csv"]
    records_path = args.records or cfg["logging"]["records_jsonl"]
    state_csv = open(resolve(state_csv_path), "w", newline="") if state_csv_path else None
    state_writer = csv.writer(state_csv) if state_csv else None
    if state_writer:
        state_writer.writerow(["frame_id", "timestamp_ms", "state", "drowsiness_score", "alarm_flag",
                               "alarm_type", "perclos", "longest_closure_ms", "yawn_count"])
    records = open(resolve(records_path), "w") if records_path else None
    show_or_save = show or bool(args.save)
    box = Mailbox(keep_all=bool(args.save))

    ctl = {"stop": False, "reset": False, "error": None}
    signal.signal(signal.SIGINT, lambda *_: ctl.update(stop=True))
    signal.signal(signal.SIGTERM, lambda *_: ctl.update(stop=True))

    warm, bench = 30, args.benchmark
    limit = args.max_frames or (warm + bench if bench else 0)
    stats_out = {"samples": [], "n": 0, "t_bench0": None, "t_bench_end": None,
                 "dropped_start": src.dropped, "display_ms": [], "display_frames": 0}
    gpio = None

    def process_loop():
        """Processing thread: every frame from the source -> pipeline -> GPIO -> mailbox."""
        fps, last_t, last_state, t_first = 0.0, time.perf_counter(), "unset", None
        t_loop_end = time.perf_counter()
        n = 0
        try:
            for fid, ts, frame in src:
                if ctl["stop"]:
                    break
                if ctl["reset"]:
                    ctl["reset"] = False
                    pipe.reset()
                    gpio.update({})
                    last_state = "unset"
                t_frame = time.perf_counter()
                capture_wait_ms = (t_frame - t_loop_end) * 1000
                t_first = ts if t_first is None else t_first
                res = pipe.process_sg1_record(src.record) if args.replay else pipe.process(frame, fid, ts)

                d = res["sg5"]
                t_gpio = time.perf_counter()
                level = gpio.update(d)
                res["ms"]["gpio"] = (time.perf_counter() - t_gpio) * 1000
                if not args.replay and src.live and src.last_capture_monotonic is not None:
                    res["ms"]["capture_to_gpio"] = (time.monotonic() - src.last_capture_monotonic) * 1000

                now = time.perf_counter()
                fps = 1.0 / max(now - last_t, 1e-6) if n == 0 else 0.9 * fps + 0.1 / max(now - last_t, 1e-6)
                last_t = now
                n += 1
                if bench and n == warm + 1:
                    stats_out["t_bench0"] = t_loop_end
                    stats_out["dropped_start"] = src.dropped

                state = d["state"] if d["decision_valid"] else None
                if state != last_state:
                    if state_writer:
                        s4 = res["sg4"]
                        state_writer.writerow([fid, ts, state, d["drowsiness_score"], d["alarm_flag"],
                                               d.get("alarm_type"), s4["perclos"], s4["longest_closure_ms"],
                                               s4["yawn_count"]])
                        state_csv.flush()
                    if not show:
                        alarm = f"  *** {d.get('alarm_type') or 'DROWSINESS'} ALERT ***" if d["alarm_flag"] else ""
                        print(f"[run] t={ts / 1000:7.1f}s frame {fid}: state -> {state}{alarm}", file=sys.stderr)
                    last_state = state

                if show_or_save:
                    cam_fps = getattr(src, "capture_fps", 0.0) if src.live else 0.0
                    rates = {"cam": cam_fps, "proc": src.nominal_fps if args.replay and not show else fps}
                    extra = "replay (recorded landmarks)" if args.replay else \
                        (f"dropped {src.dropped}" if src.live else None)
                    box.put((frame, res, rates, extra, ts - t_first, level if g["enabled"] else None))
                elif not bench and n % 150 == 0:
                    cam_fps = getattr(src, "capture_fps", 0.0)
                    print(f"[run] {n} frames, {fps:.1f} fps processed, camera {cam_fps:.1f} fps, "
                          f"landmarks {res['ms']['sg1']:.1f} ms", file=sys.stderr)

                res["ms"]["capture_wait"] = capture_wait_ms
                t_log = time.perf_counter()
                if records:
                    records.write(json.dumps(res) + "\n")
                res["ms"]["logging"] = (time.perf_counter() - t_log) * 1000
                t_loop_end = time.perf_counter()
                res["ms"]["loop"] = (t_loop_end - t_frame) * 1000 + capture_wait_ms
                if bench and n > warm:
                    stats_out["samples"].append(dict(res["ms"]))
                    stats_out["t_bench_end"] = t_loop_end
                if ctl["stop"] or (limit and n >= limit):
                    break
        except BaseException as exc:  # noqa: BLE001 - reported by the main thread
            ctl["error"] = exc
        finally:
            stats_out["n"] = n
            gpio.update({})          # alarm off as soon as processing ends
            box.close()

    worker = threading.Thread(target=process_loop, name="processing", daemon=True)
    win = None
    writer = None
    fullscreen = cfg["display"]["fullscreen"]
    try:
        gpio = GPIOAlert(**g)
        win = display.Window(cfg["display"]["window_name"], fullscreen) if show else None
        worker.start()
        show_fps, last_show = 0.0, None
        while show_or_save and not box.finished():
            item = box.get()
            if item is None:
                if ctl["stop"] and not worker.is_alive():
                    break
                if win:
                    key = win.poll()   # keep the window responsive while waiting
                    if key in (ord("q"), 27):
                        ctl["stop"] = True
                continue
            frame, res, rates, extra, elapsed_ms, level = item
            t_out = time.perf_counter()
            if last_show is not None:
                rate = 1.0 / max(t_out - last_show, 1e-6)
                show_fps = rate if show_fps == 0 else 0.9 * show_fps + 0.1 * rate
            last_show = t_out
            if show:
                rates = dict(rates, show=show_fps)
            img = display.render(frame, res, rates, warmup_ms, elapsed_ms, cfg["display"]["show_landmarks"],
                                 extra=extra, copy=False, gpio_on=level)
            if args.save:
                if writer is None:
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"),
                                             src.nominal_fps, (img.shape[1], img.shape[0]))
                writer.write(img)
            key = win.show(img) if win else -1
            if key in (ord("q"), 27):
                ctl["stop"] = True
            if key == ord("r"):
                ctl["reset"] = True
            if key == ord("f"):
                fullscreen = not fullscreen
                cv2.setWindowProperty(win.name, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
            stats_out["display_frames"] += 1
            if bench:
                stats_out["display_ms"].append((time.perf_counter() - t_out) * 1000)
        while worker.is_alive():
            worker.join(timeout=0.2)   # short waits keep Ctrl-C working
    finally:
        ctl["stop"] = True
        box.close()
        if worker.is_alive():
            worker.join(timeout=5.0)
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
    if ctl["error"] is not None:
        raise ctl["error"]

    n = stats_out["n"]
    if bench:
        samples = stats_out["samples"]
        if not samples:
            sys.exit("[run] benchmark: no frames measured (source too short?)")
        wall = stats_out["t_bench_end"] - stats_out["t_bench0"]
        extra = {"camera_fps": round(getattr(src, "capture_fps", 0.0), 2),
                 "frames_displayed": stats_out["display_frames"],
                 "frames_not_displayed": box.skipped}
        if stats_out["display_ms"]:
            extra["display_and_save_ms"] = stats(stats_out["display_ms"])
        rep = benchmark_report(samples, wall, len(samples), src_desc,
                               src.dropped - stats_out["dropped_start"], cfg, extra)
        text = json.dumps(rep, indent=2)
        print(text)
        if args.report:
            Path(args.report).write_text(text + "\n")
    print(f"[run] done: {n} frames", file=sys.stderr)


if __name__ == "__main__":
    main()
