"""Continuous camera mode for the WhoCat demo (server side).

  camera or replay source -> newest frame only -> detect + crop -> WhoCat and PetFace embeddings
  -> /api/camera/results -> the browser applies the thresholds, as it does for photos.

Nothing here retrains a model, controls a cat flap, or stores a frame on disk. A frame is processed at
most once, at --camera-fps, and only the newest captured frame is ever waiting: if inference is slower
than the sampling rate, frames are skipped, not queued. One embedding job runs at a time (the
Embedder's own lock also covers uploaded photos).

Check a camera on its own, without the models:

  python demo/camera.py --check /dev/video0
  python demo/camera.py --check replay:/path/to/recording.mp4
"""
import argparse
import base64
import io
import os
import sys
import threading
import time
import uuid
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

KEEP = 12               # recent results (frame + crop) kept for the browser and for "use this frame"
MAX_FRAME_AGE_S = 2.0   # never score a frame that is already older than this when it is picked up
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# A second face counts as "multiple faces" if it is at least this large next to the chosen one and
# does not mostly overlap it (the cascade often reports one face twice).
MULTI_MIN_AREA = 0.5
MULTI_MAX_IOU = 0.3


class Frame:
    __slots__ = ("id", "t_wall", "t_mono", "bgr")

    def __init__(self, fid, t_wall, t_mono, bgr):
        self.id, self.t_wall, self.t_mono, self.bgr = fid, t_wall, t_mono, bgr


# ---------------------------------------------------------------- sources
class Source:
    """Captures continuously in its own thread and keeps only the newest frame."""
    kind = "camera"

    def __init__(self, label):
        self.label = label
        self._lock = threading.Lock()
        self._frame = None
        self._count = 0
        self._state, self._detail = "stopped", ""
        self._size = None
        self._fps, self._last_t = 0.0, None
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        with self._lock:
            if self._thread and self._thread.is_alive() and not self._stop.is_set():
                return
            self._stop = ev = threading.Event()   # a fresh event per run: an old, blocked thread cannot publish
            self._frame, self._fps, self._last_t = None, 0.0, None
            self._state, self._detail = "opening", ""
        self._thread = threading.Thread(target=self._run, args=(ev,), daemon=True, name=f"{self.kind}-capture")
        self._thread.start()

    def stop(self):
        self._stop.set()
        t = self._thread
        if t and t is not threading.current_thread():
            t.join(timeout=6)
        with self._lock:
            self._frame, self._state, self._detail = None, "stopped", ""

    def latest(self):
        with self._lock:
            return self._frame

    def _set(self, ev, state, detail=""):
        with self._lock:
            if ev is self._stop:
                self._state, self._detail = state, detail

    def _publish(self, ev, bgr):
        now = time.monotonic()
        with self._lock:
            if ev is not self._stop:
                return
            self._count += 1
            self._frame = Frame(self._count, time.time(), now, bgr)
            if self._last_t:
                inst = 1.0 / max(now - self._last_t, 1e-6)
                self._fps = inst if not self._fps else 0.9 * self._fps + 0.1 * inst
            self._last_t = now
            self._size = (bgr.shape[1], bgr.shape[0])
            self._state, self._detail = "streaming", ""

    def describe(self):
        with self._lock:
            f, state = self._frame, self._state
            age = None if f is None else (time.monotonic() - f.t_mono) * 1000
            if state == "streaming" and age is not None and age > 2000:
                state = "stalled"   # the capture thread is blocked inside the driver
            w, h = self._size or (None, None)
            return {"kind": self.kind, "label": self.label, "state": state, "detail": self._detail, "width": w, "height": h,
                    "capture_fps": round(self._fps, 1), "frame_age_ms": None if age is None else round(age), "frames_captured": self._count}

    def _run(self, ev):
        raise NotImplementedError


def _open_v4l2(device, size, fps):
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2) if sys.platform.startswith("linux") else cv2.VideoCapture(device)
    if not cap.isOpened():
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # cheap to decode; most USB cameras offer it
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


class CameraSource(Source):
    """A real camera (V4L2 device path or index). Reconnects by itself if it disappears."""
    kind = "camera"

    def __init__(self, device, size=(640, 480), fps=30, opener=None, retry_s=1.0):
        super().__init__(f"Camera {device}")
        self.device, self.size, self.fps = device, size, fps
        self._opener = opener or (lambda: _open_v4l2(device, size, fps))
        self._retry_s = retry_s

    def _run(self, ev):
        cap, fails = None, 0
        while not ev.is_set():
            if cap is None:
                self._set(ev, "opening", f"Opening {self.device}")
                try:
                    cap = self._opener()
                except Exception as ex:  # noqa: BLE001
                    cap = None
                    self._set(ev, "disconnected", f"{type(ex).__name__} opening {self.device}")
                if cap is None:
                    self._set(ev, "disconnected", f"Cannot open {self.device}; retrying")
                    ev.wait(self._retry_s)
                    continue
                fails = 0
            ok, bgr = cap.read()
            if not ok or bgr is None:
                fails += 1
                if fails >= 10:
                    cap.release()
                    cap = None
                    self._set(ev, "disconnected", f"Lost {self.device}; retrying")
                    ev.wait(self._retry_s)
                else:
                    ev.wait(0.03)
                continue
            fails = 0
            self._publish(ev, bgr)
        if cap is not None:
            cap.release()


class ReplaySource(Source):
    """A recorded video file, or a folder of photos shown one after another. Never a live camera."""
    kind = "replay"

    def __init__(self, path, loop=True, hold=1.0, speed=1.0):
        p = Path(path)
        super().__init__(f"Replay of {p.name}" + (" (still photos)" if p.is_dir() else ""))
        self.path, self.loop, self.hold, self.speed = p, loop, hold, speed

    def _run(self, ev):
        if self.path.is_dir():
            files = sorted(f for f in self.path.iterdir() if f.suffix.lower() in IMG_EXT)
            if not files:
                return self._set(ev, "disconnected", f"No photos in {self.path}")
            while not ev.is_set():
                for f in files:
                    bgr = cv2.imread(str(f))
                    if bgr is not None:
                        self._publish(ev, bgr)
                    if ev.wait(self.hold):
                        return
                if not self.loop:
                    return self._set(ev, "ended", "Replay finished")
            return
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            return self._set(ev, "disconnected", f"Cannot open {self.path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        step = 1.0 / ((fps if fps and fps >= 1 else 25.0) * self.speed)
        t_next, bad = time.monotonic(), 0
        while not ev.is_set():
            ok, bgr = cap.read()
            if not ok:
                bad += 1
                if not self.loop or bad > 1:
                    cap.release()
                    return self._set(ev, "ended", "Replay finished" if self.loop is False else f"No frames in {self.path}")
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            bad = 0
            self._publish(ev, bgr)
            t_next += step
            delay = t_next - time.monotonic()
            if delay > 0:
                if ev.wait(delay):
                    break
            else:
                t_next = time.monotonic()   # decoding is slower than real time: do not try to catch up
        cap.release()


def make_source(spec, size=(640, 480), fps=30, loop=True, hold=1.0):
    if spec.startswith("replay:"):
        return ReplaySource(spec[len("replay:"):], loop=loop, hold=hold)
    return CameraSource(int(spec) if spec.isdigit() else spec, size=size, fps=fps)


# ---------------------------------------------------------------- helpers
def _iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = iw * ih
    return inter / float(aw * ah + bw * bh - inter) if inter else 0.0


def other_large_faces(boxes, chosen):
    """Boxes (other than the chosen face) big enough to make 'which cat?' ambiguous."""
    if chosen is None:
        return []
    c = boxes[chosen]
    out = []
    for i, b in enumerate(boxes):
        if i != chosen and b[2] * b[3] >= MULTI_MIN_AREA * c[2] * c[3] and _iou(b, c) < MULTI_MAX_IOU:
            out.append(i)
    return out


def _png_url(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")   # lossless: the pixels passed to the model transform
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _jpeg_url(bgr, max_side=640, quality=80):
    h, w = bgr.shape[:2]
    f = max_side / max(h, w)
    if f < 1:
        bgr = cv2.resize(bgr, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def _rss_mb():
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        pass
    return None


# ---------------------------------------------------------------- the service
class CameraService:
    """Samples the source at `fps`, runs detection and both models, and keeps the last KEEP results.

    `embedder` needs .detect(PIL image) -> (crop, found, info) and .embed(crop, variants=("clean",)).
    """

    def __init__(self, embedder, source, fps=2.0, idle_stop_s=20.0, gpu_stats=None, device="cpu"):
        self.emb, self.source = embedder, source
        self.target_fps, self.idle_stop_s = float(fps), idle_stop_s
        self.epoch = uuid.uuid4().hex[:8]
        self.device, self._gpu_stats = device, gpu_stats
        self._lock = threading.Lock()
        self._results, self._crops = deque(maxlen=KEEP), {}
        self._seq = 0
        self._done = deque(maxlen=20)
        self._processed = self._skipped = self._last_id = 0
        self._running, self._reason, self._stopping = False, "", False
        self._stop = threading.Event()
        self._thread = None
        self._last_poll = time.monotonic()

    # -- control
    def start(self, fps=None):
        with self._lock:
            if self._running:
                return
            if fps:
                self.target_fps = min(10.0, max(0.2, float(fps)))
            self._clear_locked()
            self._running, self._reason = True, ""
            self._last_poll = time.monotonic()
            self._stop = ev = threading.Event()
        self.source.start()
        self._thread = threading.Thread(target=self._run, args=(ev,), daemon=True, name="camera-worker")
        self._thread.start()

    def stop(self, reason="Stopped"):
        """Stops the worker and releases the camera. Reports "not running" only once the camera is released."""
        with self._lock:
            if not self._running or self._stopping:
                return
            self._stopping = True
            self._stop.set()   # the worker finishes its current frame and drops it (see _process)
        t = self._thread
        if t and t is not threading.current_thread():
            t.join(timeout=15)
        self.source.stop()
        with self._lock:
            self._running, self._reason, self._stopping = False, reason, False

    def reset(self):
        """Drop every kept frame and counter. Does not touch the running state."""
        with self._lock:
            self._clear_locked()

    def _clear_locked(self):
        self._results.clear()
        self._crops.clear()
        self._done.clear()
        self._processed = self._skipped = self._last_id = 0

    # -- worker
    def _run(self, ev):
        period = 1.0 / self.target_fps
        next_t = time.monotonic()
        while not ev.is_set():
            delay = next_t - time.monotonic()
            if delay > 0 and ev.wait(delay):
                break
            if self.idle_stop_s and time.monotonic() - self._last_poll > self.idle_stop_s:
                self.stop(f"No browser asked for results for {self.idle_stop_s:g} s, so the camera was released.")
                return
            fr = self.source.latest()
            now = time.monotonic()
            if fr is None or fr.id == self._last_id or now - fr.t_mono > MAX_FRAME_AGE_S:
                next_t = now + 0.05   # nothing new yet: look again soon, but never queue anything
                continue
            self._process(fr, ev)
            next_t = max(next_t + period, time.monotonic())   # slow inference: skip ahead, do not catch up

    def _process(self, fr, ev):
        t_pick = time.monotonic()
        skipped = fr.id - self._last_id - 1 if self._last_id else 0
        res = {"frame_id": fr.id, "t_capture": fr.t_wall,
               "t_iso": time.strftime("%H:%M:%S", time.localtime(fr.t_wall)) + f".{int(fr.t_wall * 1000) % 1000:03d}",
               "source_kind": self.source.kind, "state": "error", "face_found": False, "n_faces": 0, "boxes": [], "chosen": None,
               "frame_w": fr.bgr.shape[1], "frame_h": fr.bgr.shape[0], "frame": None, "crop": None, "emb": None, "error": None}
        tm = {"capture_wait_ms": (t_pick - fr.t_mono) * 1000, "detect_ms": 0.0, "embed_ms": 0.0, "encode_ms": 0.0}
        crop = None
        try:
            t0 = time.perf_counter()
            pil = Image.fromarray(cv2.cvtColor(fr.bgr, cv2.COLOR_BGR2RGB))
            crop, found, info = self.emb.detect(pil)
            tm["detect_ms"] = (time.perf_counter() - t0) * 1000
            boxes = [[int(v) for v in b] for b in info["boxes"]]
            res.update(boxes=boxes, chosen=info["chosen"], n_faces=len(boxes), face_found=bool(found))
            if not found:
                res["state"] = "no_face"
            elif other_large_faces(boxes, info["chosen"]):
                res["state"] = "multiple_faces"
            else:
                t0 = time.perf_counter()
                res["emb"] = self.emb.embed(crop, variants=("clean",))   # the real frame, scored as it is
                tm["embed_ms"] = (time.perf_counter() - t0) * 1000
                res["state"] = "scored"
            t0 = time.perf_counter()
            res["frame"] = _jpeg_url(fr.bgr)
            if res["state"] == "scored":
                res["crop"] = _png_url(crop)
            tm["encode_ms"] = (time.perf_counter() - t0) * 1000
        except Exception as ex:  # noqa: BLE001  (a bad frame or a CUDA hiccup must not kill the worker)
            res["state"], res["error"], res["emb"], res["crop"] = "error", f"{type(ex).__name__}: {ex}"[:200], None, None
            if res["frame"] is None:
                try:
                    res["frame"] = _jpeg_url(fr.bgr)   # still show what the camera saw
                except Exception:  # noqa: BLE001
                    pass
        t_ready = time.monotonic()
        tm["server_total_ms"] = (t_ready - fr.t_mono) * 1000   # from capture to result ready
        res["timing"] = {k: round(v, 1) for k, v in tm.items()}
        res["_t_ready"] = t_ready
        with self._lock:
            if ev.is_set() or ev is not self._stop or not self._running:
                return   # stopped (or restarted) while this frame was in flight: drop it
            self._seq += 1
            res["seq"] = self._seq
            self._last_id = fr.id
            self._skipped += skipped
            self._processed += 1
            self._done.append(t_ready)
            if len(self._results) == self._results.maxlen:
                self._crops.pop(self._results[0]["seq"], None)
            self._results.append(res)
            if res["state"] == "scored":
                self._crops[res["seq"]] = crop

    # -- what the browser asks for
    def results(self, since=0, epoch=None):
        self._last_poll = time.monotonic()
        if epoch is not None and epoch != self.epoch:
            since = 0
        now = time.monotonic()
        with self._lock:
            out = []
            for r in self._results:
                if r["seq"] > since:
                    d = {k: v for k, v in r.items() if k != "_t_ready"}
                    d["age_ms"] = round((now - r["_t_ready"]) * 1000)
                    out.append(d)
        return {"epoch": self.epoch, "status": self.status(), "results": out}

    def crop_for(self, seq):
        """The exact 224x224 crop that was scored for `seq`, with its frame, or None."""
        with self._lock:
            crop = self._crops.get(seq)
            frame = next((r["frame"] for r in self._results if r["seq"] == seq), None)
        return (crop, frame) if crop is not None else None

    def status(self):
        with self._lock:
            done = list(self._done)
            eff = 0.0
            if len(done) >= 2 and time.monotonic() - done[-1] < 5:
                eff = (len(done) - 1) / max(done[-1] - done[0], 1e-6)
            st = {"available": True, "epoch": self.epoch, "running": self._running, "stopped_reason": self._reason,
                  "target_fps": self.target_fps, "effective_fps": round(eff, 2), "processed": self._processed,
                  "skipped": self._skipped, "latest_seq": self._seq, "device": self.device}
        st["source"] = self.source.describe()
        mem = {"rss_mb": _rss_mb()}
        if self._gpu_stats:
            try:
                mem.update(self._gpu_stats())
            except Exception:  # noqa: BLE001
                pass
        st["memory"] = mem
        return st

    def describe(self):
        return {"kind": self.source.kind, "label": self.source.label, "target_fps": self.target_fps}


# ---------------------------------------------------------------- stand-alone camera check
def check(spec, seconds=3.0, out="camera_check.jpg", size=(640, 480)):
    src = make_source(spec, size=size)
    src.start()
    t_end, last = time.monotonic() + seconds, None
    while time.monotonic() < t_end:
        last = src.latest() or last
        time.sleep(0.05)
    d = src.describe()
    print(f"{d['label']}: state={d['state']} {d['width']}x{d['height']} capture_fps={d['capture_fps']} frames={d['frames_captured']} {d['detail']}")
    ok = last is not None
    if ok:
        cv2.imwrite(out, last.bgr)
        print(f"saved a frame to {out}")
    src.stop()
    return 0 if ok and d["state"] == "streaming" else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Check a camera or replay source without loading the models.")
    ap.add_argument("--check", metavar="SPEC", required=True, help="/dev/video0, 0, or replay:/path/to/video-or-folder")
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--out", default="camera_check.jpg")
    a = ap.parse_args()
    sys.exit(check(a.check, a.seconds, a.out))
