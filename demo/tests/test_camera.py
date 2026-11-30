"""Tests for the continuous camera mode. Run from the repository's code/ folder:

  ../.venv/bin/python -m unittest discover -s demo/tests -v

They use the real OpenCV cat-face detector and the real server/handler code, but a stub in place of the two
embedding models (no GPU, no checkpoints): they check sampling, state handling, the HTTP API and that the
photo path is unchanged. They do not measure model accuracy, speed or memory. Cat photos come from
demo/web/bundle/img; without the bundle the tests that need them are skipped.
"""
import base64
import json
import shutil
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

DEMO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEMO))
try:
    import server
except ImportError:   # no torch / whocat on this machine: stand-ins are enough, the models are stubbed anyway
    t = types.ModuleType("torch")
    t.no_grad = lambda: (lambda f: f)
    sys.modules["torch"] = t
    for n in ("_boot", "whocat", "whocat.degrade", "whocat.models"):
        sys.modules[n] = types.ModuleType(n)
    sys.modules["whocat.degrade"].degrade = lambda im, kind, seed=0: im.filter(__import__("PIL.ImageFilter", fromlist=["x"]).GaussianBlur(2))
    sys.modules["whocat.models"].build = lambda name: None
    import server
import camera  # noqa: E402

IMG_DIR = DEMO / "web" / "bundle" / "img"
HAVE_IMAGES = IMG_DIR.exists() and len(list(IMG_DIR.glob("*.jpg"))) > 20
HAVE_CASCADE = server.CASCADE.exists()


class StubEmbedder(server.Embedder):
    """The real detector and crop, with the models replaced by a cheap deterministic vector."""

    def __init__(self, delay=0.0):
        self.models = {"ours": None, "petface": None}
        self.cc = cv2.CascadeClassifier(str(server.CASCADE))
        self.crop_cfg = server.CALIBRATED_CROP
        self.lock = threading.Lock()
        self.detect_lock = threading.Lock()
        self.delay, self.calls, self.active, self.max_active = delay, 0, 0, 0

    def embed(self, face, variants=("clean", "door")):
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.calls += 1
            time.sleep(self.delay)
            v = np.full(8, float(np.asarray(face).mean()), dtype=np.float32)
            b64 = base64.b64encode(v.tobytes()).decode()
            self.active -= 1
            return {m: {k: b64 for k in variants} for m in self.models}


def reference_face(emb, img):
    """The photo-path algorithm exactly as it was before the camera mode (copied from the original server.py)."""
    rgb = np.asarray(img.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    f = 640 / max(h, w)
    small = cv2.resize(bgr, (int(w * f), int(h * f))) if f < 1 else bgr
    f = min(f, 1.0)
    g = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    c = emb.crop_cfg
    mp = int(c.get("min_face_px", 40))
    boxes = emb.cc.detectMultiScale(g, scaleFactor=c.get("scale_factor", 1.05), minNeighbors=int(c.get("min_neighbors", 3)), minSize=(mp, mp))
    if len(boxes) == 0:
        s = min(h, w)
        y0, x0 = (h - s) // 2, (w - s) // 2
        return Image.fromarray(rgb[y0:y0 + s, x0:x0 + s]).resize((224, 224), Image.BICUBIC), False
    x, y, bw, bh = max(boxes, key=lambda b: b[2] * b[3]) / f
    cx, cy = x + bw / 2 + c["crop_dx"] * bw, y + bh / 2 + c["crop_dy"] * bw
    half = c["crop_scale"] * bw / 2
    x0, y0, x1, y1 = (int(round(v)) for v in (cx - half, cy - half, cx + half, cy + half))
    pad = max(0, -x0, -y0, x1 - w, y1 - h)
    if pad:
        bgr = cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 + pad, y1 + pad
    crop = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
    return Image.fromarray(crop).resize((224, 224), Image.BICUBIC), True


def cat_images(want_face, n, single=True, framed=False):
    """Bundle photos the real detector finds (or misses). framed=True judges them as they appear in the test recordings."""
    emb = StubEmbedder()
    out = []
    for f in sorted(IMG_DIR.glob("*.jpg")):
        im = Image.open(f).convert("RGB")
        if framed:
            im = Image.fromarray(cv2.cvtColor(canvas(f), cv2.COLOR_BGR2RGB))
        _, found, info = emb.detect(im)
        if found == want_face and (not want_face or not single or len(info["boxes"]) == 1):
            out.append(f)
        if len(out) == n:
            break
    return out


def canvas(img_path, size=(640, 480), cat=320):
    """A camera-sized frame with the cat photo in the middle."""
    bgr = np.full((size[1], size[0], 3), 90, np.uint8)
    cat_bgr = cv2.resize(cv2.imread(str(img_path)), (cat, cat))
    y0, x0 = (size[1] - cat) // 2, (size[0] - cat) // 2
    bgr[y0:y0 + cat, x0:x0 + cat] = cat_bgr
    return bgr


def write_video(path, frames, fps=15):
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for fr in frames:
        vw.write(fr)
    vw.release()


def wait_for(cond, timeout=8.0, every=0.02):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        v = cond()
        if v:
            return v
        time.sleep(every)
    return None


@unittest.skipUnless(HAVE_IMAGES and HAVE_CASCADE, "needs demo/web/bundle/img and the cat-face cascade")
class PhotoPathUnchanged(unittest.TestCase):
    def test_face_matches_the_original_algorithm(self):
        emb = StubEmbedder()
        files = sorted(IMG_DIR.glob("*.jpg"))[::4][:40]
        self.assertGreater(len(files), 10)
        seen = {True: 0, False: 0}
        for f in files:
            im = Image.open(f).convert("RGB")
            (a, fa), (b, fb) = emb.face(im), reference_face(emb, im)
            self.assertEqual(fa, fb, f.name)
            self.assertEqual(a.tobytes(), b.tobytes(), f.name)
            seen[fa] += 1
        self.assertTrue(seen[True] and seen[False], f"need both detected and missed photos, got {seen}")

    def test_blank_image_falls_back_to_centre_crop_as_before(self):
        emb = StubEmbedder()
        im = Image.fromarray(np.full((300, 500, 3), 128, np.uint8))
        (a, fa), (b, fb) = emb.face(im), reference_face(emb, im)
        self.assertFalse(fa)
        self.assertEqual(a.tobytes(), b.tobytes())

    def test_detect_reports_boxes_inside_the_image(self):
        emb = StubEmbedder()
        im = Image.open(cat_images(True, 1)[0]).convert("RGB")
        _, found, info = emb.detect(im)
        self.assertTrue(found)
        self.assertEqual(len(info["boxes"]), len(info["boxes"]))
        x, y, w, h = info["boxes"][info["chosen"]]
        self.assertTrue(0 <= x and 0 <= y and x + w <= im.width + 1 and y + h <= im.height + 1)
        _, found, info = emb.detect(Image.fromarray(np.full((200, 200, 3), 128, np.uint8)))
        self.assertEqual((found, info), (False, {"boxes": [], "chosen": None}))


@unittest.skipUnless(HAVE_IMAGES and HAVE_CASCADE, "needs demo/web/bundle/img and the cat-face cascade")
class ConcurrentDetection(unittest.TestCase):
    def test_parallel_uploads_and_camera_get_the_same_boxes_as_one_at_a_time(self):
        """Without Embedder.detect_lock, shared-cascade calls from several threads silently return wrong boxes."""
        emb = StubEmbedder()
        ims = [Image.open(f).convert("RGB").resize((640, 640)) for f in sorted(IMG_DIR.glob("*.jpg"))[:20]]
        # Compared as sorted lists: even on one thread OpenCV can return the same boxes in a different order (its own
        # parallel loop), which does not change the crop (the largest box is used). Wrong boxes still fail.
        ref = [sorted(emb.detect(im)[2]["boxes"]) for im in ims]
        wrong, errors = [], []

        def worker():
            for _ in range(3):
                for i, im in enumerate(ims):
                    try:
                        if sorted(emb.detect(im)[2]["boxes"]) != ref[i]:
                            wrong.append(i)
                    except Exception as ex:  # noqa: BLE001
                        errors.append(repr(ex))
        ts = [threading.Thread(target=worker) for _ in range(4)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertEqual((len(wrong), errors), (0, []))


class MultipleFaces(unittest.TestCase):
    def test_rule(self):
        big = [100, 100, 100, 100]
        self.assertEqual(camera.other_large_faces([big], 0), [])
        self.assertEqual(camera.other_large_faces([big, [105, 102, 98, 99]], 0), [], "a duplicate of the same face is not a second cat")
        self.assertEqual(camera.other_large_faces([big, [300, 100, 90, 90]], 0), [1])
        self.assertEqual(camera.other_large_faces([big, [300, 100, 30, 30]], 0), [], "a much smaller detection is ignored")
        self.assertEqual(camera.other_large_faces([], None), [])


@unittest.skipUnless(HAVE_IMAGES and HAVE_CASCADE, "needs demo/web/bundle/img and the cat-face cascade")
class Service(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.hit = cat_images(True, 6, framed=True)
        cls.miss = cat_images(False, 3, framed=True)
        cls.video = cls.tmp / "cats.mp4"
        write_video(cls.video, [canvas(f) for f in cls.hit for _ in range(5)], fps=15)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def make(self, spec=None, delay=0.0, fps=10.0, idle=0.0, hold=0.05):
        emb = StubEmbedder(delay)
        src = camera.make_source(spec or f"replay:{self.video}", hold=hold)
        svc = camera.CameraService(emb, src, fps=fps, idle_stop_s=idle)
        self.addCleanup(svc.stop)
        return emb, svc

    def collect(self, svc, seconds=None, until=None, timeout=10):
        got, since, end = [], 0, time.monotonic() + (seconds if seconds is not None else timeout)
        while time.monotonic() < end:
            r = svc.results(since)
            for x in r["results"]:
                got.append(x)
                since = x["seq"]
            if until and until(got):
                break
            time.sleep(0.02)
        return got

    def test_replay_is_labelled_replay_and_scores_real_crops(self):
        emb, svc = self.make()
        svc.start()
        got = self.collect(svc, until=lambda g: sum(x["state"] == "scored" for x in g) >= 3)
        st = svc.status()
        self.assertEqual(st["source"]["kind"], "replay")
        self.assertIn("Replay", st["source"]["label"])
        scored = [x for x in got if x["state"] == "scored"]
        self.assertGreaterEqual(len(scored), 3)
        for x in scored:
            self.assertEqual(x["source_kind"], "replay")
            self.assertTrue(x["frame"].startswith("data:image/jpeg"))
            self.assertTrue(x["crop"].startswith("data:image/png"))
            self.assertEqual(set(x["emb"]), {"ours", "petface"})
            self.assertEqual(set(x["emb"]["ours"]), {"clean"}, "camera frames are scored as they are: no door variant")
            self.assertEqual(set(x["timing"]), {"capture_wait_ms", "detect_ms", "embed_ms", "encode_ms", "server_total_ms"})
            self.assertGreater(x["timing"]["detect_ms"], 0)
            self.assertEqual(len(x["boxes"]), 1)

    def test_slow_inference_skips_frames_and_never_queues_or_overlaps(self):
        emb, svc = self.make(delay=0.35, fps=10.0)
        svc.start()
        got = self.collect(svc, seconds=3.0)
        svc.stop()
        st = svc.status()
        self.assertLessEqual(emb.max_active, 1, "one embedding job at a time")
        self.assertLessEqual(len(got), 10, "no backlog: about one result per inference")
        self.assertGreaterEqual(len(got), 4)
        self.assertGreater(st["skipped"], 10, "frames captured while busy are skipped, not queued")
        ids = [x["frame_id"] for x in got]
        self.assertEqual(ids, sorted(set(ids)), "each frame at most once, in order")
        self.assertTrue(all(x["timing"]["capture_wait_ms"] < 150 for x in got), "always the newest frame at pickup")
        self.assertLess(st["effective_fps"], 4.0)

    def test_no_face_frame_is_reported_and_never_scored(self):
        miss_dir = self.tmp / "miss"
        miss_dir.mkdir(exist_ok=True)
        cv2.imwrite(str(miss_dir / "blank.jpg"), np.full((480, 640, 3), 110, np.uint8))
        emb, svc = self.make(spec=f"replay:{miss_dir}")
        svc.start()
        got = self.collect(svc, until=lambda g: len(g) >= 2)
        self.assertGreaterEqual(len(got), 2)
        for x in got:
            self.assertEqual(x["state"], "no_face")
            self.assertIsNone(x["emb"])
            self.assertIsNone(x["crop"], "no centre crop is offered as if it were a face")
            self.assertTrue(x["frame"])
        self.assertEqual(emb.calls, 0, "no GPU work for frames without a face")

    def test_a_real_detector_miss_in_a_recording(self):
        if not self.miss:
            self.skipTest("every bundle photo is detected")
        d = self.tmp / "mixed"
        d.mkdir(exist_ok=True)
        for i, f in enumerate([self.hit[0], self.miss[0], self.hit[1]]):
            cv2.imwrite(str(d / f"{i}.png"), canvas(f))   # lossless: the replay sees exactly the pixels judged above
        emb, svc = self.make(spec=f"replay:{d}", hold=0.2, fps=8.0)
        svc.start()
        got = self.collect(svc, until=lambda g: len({x["state"] for x in g}) >= 2, timeout=8)
        states = {x["state"] for x in got}
        self.assertIn("scored", states)
        self.assertIn("no_face", states, f"expected a detector miss among {sorted(states)}")

    def test_multiple_comparable_faces_are_not_scored(self):
        a, b = self.hit[0], self.hit[1]
        wide = np.full((480, 800, 3), 90, np.uint8)
        for i, f in enumerate((a, b)):
            wide[80:400, 30 + i * 390:350 + i * 390] = cv2.resize(cv2.imread(str(f)), (320, 320))
        d = self.tmp / "two"
        d.mkdir(exist_ok=True)
        cv2.imwrite(str(d / "two.jpg"), wide)
        emb, svc = self.make(spec=f"replay:{d}")
        svc.start()
        got = self.collect(svc, until=lambda g: len(g) >= 2)
        self.assertTrue(got)
        if got[0]["n_faces"] < 2:
            self.skipTest("the cascade found only one of the two cats in this composite")
        self.assertEqual(got[0]["state"], "multiple_faces")
        self.assertIsNone(got[0]["emb"])
        self.assertEqual(emb.calls, 0)

    def test_stop_releases_the_source_and_restart_clears_old_results(self):
        emb, svc = self.make()
        svc.start()
        self.collect(svc, until=lambda g: len(g) >= 2)
        seq_before = svc.status()["latest_seq"]
        svc.stop()
        st = svc.status()
        self.assertFalse(st["running"])
        self.assertEqual(st["source"]["state"], "stopped")
        svc.start()
        got = self.collect(svc, until=lambda g: len(g) >= 1)
        self.assertGreater(got[0]["seq"], seq_before, "sequence numbers keep rising across restarts")
        self.assertTrue(svc.status()["running"])

    def test_reset_clears_kept_frames(self):
        emb, svc = self.make()
        svc.start()
        self.collect(svc, until=lambda g: len(g) >= 2)
        svc.stop("Reset")
        svc.reset()
        self.assertEqual(svc.results(0)["results"], [])
        self.assertEqual(svc.status()["processed"], 0)

    def test_camera_is_released_when_no_browser_is_asking(self):
        emb, svc = self.make(idle=0.6)
        svc.start()
        self.assertTrue(wait_for(lambda: not svc.status()["running"], timeout=5))
        st = svc.status()
        self.assertIn("No browser", st["stopped_reason"])
        self.assertEqual(st["source"]["state"], "stopped")

    def test_polling_keeps_it_alive(self):
        emb, svc = self.make(idle=0.6)
        svc.start()
        self.collect(svc, seconds=1.6)
        self.assertTrue(svc.status()["running"])

    def test_a_new_server_epoch_resets_the_clients_position(self):
        emb, svc = self.make()
        svc.start()
        self.collect(svc, until=lambda g: len(g) >= 2)
        out = svc.results(since=10_000, epoch="old-epoch")
        self.assertTrue(out["results"], "a client holding a stale sequence number still gets results")

    def test_frames_that_are_already_old_are_not_scored(self):
        emb = StubEmbedder()
        svc = camera.CameraService(emb, OldFrameSource(canvas(self.hit[0])), fps=10)
        self.addCleanup(svc.stop)
        svc.start()
        time.sleep(0.5)
        self.assertEqual(emb.calls, 0)
        self.assertEqual(svc.results(0)["results"], [])


class OldFrameSource(camera.Source):
    """Delivers one frame that was captured 5 s ago and then nothing (a stalled camera)."""

    def __init__(self, bgr):
        super().__init__("stalled test camera")
        self._bgr = bgr

    def _run(self, ev):
        with self._lock:
            self._frame = camera.Frame(1, time.time() - 5, time.monotonic() - 5, self._bgr)
            self._state = "streaming"
        ev.wait()


class FakeCap:
    def __init__(self, frames_ok):
        self.n, self.frames_ok, self.released = 0, frames_ok, False

    def read(self):
        time.sleep(0.01)
        self.n += 1
        return (True, np.full((48, 64, 3), 7, np.uint8)) if self.n <= self.frames_ok else (False, None)

    def release(self):
        self.released = True


class CameraDisconnect(unittest.TestCase):
    def test_unplug_and_replug(self):
        plan = [lambda: FakeCap(5), lambda: None, lambda: None, lambda: FakeCap(10_000)]
        opened = []

        def opener():
            step = plan[min(len(opened), len(plan) - 1)]
            opened.append(1)
            return step()

        src = camera.CameraSource("fake", opener=opener, retry_s=0.05)
        self.addCleanup(src.stop)
        src.start()
        self.assertTrue(wait_for(lambda: src.describe()["state"] == "streaming"))
        self.assertTrue(wait_for(lambda: src.describe()["state"] == "disconnected"), "read failures are reported as a disconnect")
        self.assertTrue(wait_for(lambda: src.describe()["state"] == "streaming"), "it reconnects by itself")
        self.assertTrue(wait_for(lambda: src.describe()["frames_captured"] > 8), "frames keep arriving after the reconnect")
        self.assertGreaterEqual(len(opened), 4)

    def test_missing_device_reports_disconnected_not_a_crash(self):
        src = camera.CameraSource("/dev/video-does-not-exist", retry_s=0.05)
        self.addCleanup(src.stop)
        src.start()
        self.assertTrue(wait_for(lambda: src.describe()["state"] == "disconnected"))
        self.assertIn("Cannot open", src.describe()["detail"])
        self.assertIsNone(src.latest())

    def test_service_sees_no_frames_while_disconnected(self):
        emb = StubEmbedder()
        src = camera.CameraSource("/dev/video-does-not-exist", retry_s=0.05)
        svc = camera.CameraService(emb, src, fps=10)
        self.addCleanup(svc.stop)
        svc.start()
        time.sleep(0.5)   # time for the worker to (wrongly) produce frames
        # The source retries every 0.05 s, so it moves between "opening" and "disconnected": wait for the latter.
        self.assertTrue(wait_for(lambda: svc.results(0)["status"]["source"]["state"] == "disconnected"))
        r = svc.results(0)
        self.assertEqual(r["results"], [])
        self.assertTrue(r["status"]["running"])


@unittest.skipUnless(HAVE_IMAGES and HAVE_CASCADE, "needs demo/web/bundle/img and the cat-face cascade")
class HttpApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.hit = cat_images(True, 4, framed=True)
        cls.video = cls.tmp / "cats.mp4"
        write_video(cls.video, [canvas(f) for f in cls.hit for _ in range(5)], fps=15)
        cls.emb = StubEmbedder()
        cls.svc = camera.CameraService(cls.emb, camera.make_source(f"replay:{cls.video}"), fps=10, idle_stop_s=0)
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(cls.emb, cls.svc))
        cls.base = f"http://127.0.0.1:{cls.srv.server_address[1]}"
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        # a second server without any camera: the photo demo as it was
        cls.plain = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(cls.emb))
        cls.pbase = f"http://127.0.0.1:{cls.plain.server_address[1]}"
        threading.Thread(target=cls.plain.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.svc.stop()
        for s in (cls.srv, cls.plain):
            s.shutdown()
            s.server_close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def call(self, base, path, body=None, method=None):
        data = json.dumps(body).encode() if body is not None else (b"" if method == "POST" else None)
        req = urllib.request.Request(base + path, data=data, method=method or ("POST" if data is not None else "GET"),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_health_announces_the_camera_and_the_photo_demo_does_not(self):
        code, h = self.call(self.base, "/api/health")
        self.assertEqual((code, h["ok"], h["camera"]["kind"]), (200, True, "replay"))
        code, h = self.call(self.pbase, "/api/health")
        self.assertEqual((code, h["camera"]), (200, None))
        code, out = self.call(self.pbase, "/api/camera/status")
        self.assertEqual(code, 404)

    def test_photo_upload_still_returns_both_variants_and_the_old_fields(self):
        raw = self.hit[0].read_bytes()
        body = {"image": "data:image/jpeg;base64," + base64.b64encode(raw).decode()}
        for base in (self.base, self.pbase):
            code, out = self.call(base, "/api/embed", body)
            self.assertEqual(code, 200)
            self.assertEqual(set(out), {"original", "crop", "door_crop", "face_found", "emb"})
            self.assertTrue(out["face_found"])
            self.assertEqual(set(out["emb"]["ours"]), {"clean", "door"})

    def test_start_poll_use_frame_stop(self):
        code, st = self.call(self.base, "/api/camera/start", {})
        self.assertEqual(code, 200)
        self.assertTrue(st["running"])
        since, scored, epoch = 0, None, st["epoch"]
        end = time.monotonic() + 8
        while time.monotonic() < end and not scored:
            code, r = self.call(self.base, f"/api/camera/results?since={since}&epoch={epoch}")
            self.assertEqual(code, 200)
            for x in r["results"]:
                since = x["seq"]
                if x["state"] == "scored":
                    scored = x
            time.sleep(0.05)
        self.assertIsNotNone(scored)
        self.assertIn("age_ms", scored)
        code, photo = self.call(self.base, "/api/camera/frame", {"seq": scored["seq"]})
        self.assertEqual(code, 200)
        self.assertTrue(photo["face_found"])
        self.assertEqual(set(photo["emb"]["petface"]), {"clean", "door"}, "a promoted frame embeds like an uploaded photo")
        code, err = self.call(self.base, "/api/camera/frame", {"seq": 99999})
        self.assertEqual(code, 404)
        code, st = self.call(self.base, "/api/camera/stop", {})
        self.assertFalse(st["running"])
        self.assertEqual(st["source"]["state"], "stopped")
        code, r = self.call(self.base, f"/api/camera/results?since=0&epoch={epoch}")
        self.assertFalse(r["status"]["running"], "the page can tell that results are no longer being produced")

    def test_reset_stops_and_clears(self):
        self.call(self.base, "/api/camera/start", {})
        time.sleep(0.5)
        code, st = self.call(self.base, "/api/camera/reset", {})
        self.assertEqual(code, 200)
        self.assertFalse(st["running"])
        self.assertEqual(st["processed"], 0)


if __name__ == "__main__":
    unittest.main()
