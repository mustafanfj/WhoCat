"""Live demo server: the demo page plus an /api/embed endpoint that runs the real models on your photos.

  python demo/get_weights.py     # once: joins our trained model from weights/ into checkpoints/
  python demo/server.py          # then open http://localhost:8123
Optional: PetFace's released cat model in ../checkpoints/petface/cat.pt adds the PetFace door, and the
sample-home bundle in demo/web/bundle adds the guided tour (both need PetFace's research licence). The browser only lets the page
use the camera on localhost or https, so open it as localhost, not by the machine's IP address.

Uploaded photos go through the OpenCV cat-face detector and the crop calibrated to PetFace's aligned
framing; if no face is found, the centre square is used. Nothing is stored on disk.
"""
import argparse
import base64
import importlib.util
import io
import json
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "scripts"))
import _boot  # noqa: E402,F401
from whocat.degrade import degrade  # noqa: E402
from whocat.models import build  # noqa: E402

CASCADE = ROOT / "edge" / "models" / "haarcascade_frontalcatface_extended.xml"
# Detector crop calibrated on 600 PetFace validation images (scripts/16_export_edge.py), so that a
# detected face is framed like PetFace's aligned crops. --calibrate re-runs it (needs the dataset).
CALIBRATED_CROP = dict(crop_dx=0.01, crop_dy=-0.0525, crop_scale=1.12, min_face_px=40, scale_factor=1.05, min_neighbors=3)


def load_crop_calibration(recalibrate=False):
    if not recalibrate:
        return CALIBRATED_CROP
    try:
        spec = importlib.util.spec_from_file_location("exp", ROOT / "scripts" / "16_export_edge.py")
        exp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(exp)
        from whocat.data import load_eval_images
        return {**CALIBRATED_CROP, **exp.calibrate_detector(load_eval_images(), CASCADE, n=600)}
    except Exception as ex:  # noqa: BLE001
        print("re-calibration skipped, using the stored crop:", ex)
        return CALIBRATED_CROP


class Embedder:
    def __init__(self, names, device, recalibrate=False):
        self.device = device
        self.models = {}
        for key, name in names.items():
            m = build(name).eval().to(device)
            self.models[key] = m
            print("loaded", key, name)
        if not hasattr(cv2, "CascadeClassifier"):
            sys.exit(f"OpenCV {cv2.__version__} has no cat-face detector (OpenCV 5 removed cv2.CascadeClassifier).\n"
                     'Install OpenCV 4 in this environment:  pip install "opencv-python-headless<5"')
        self.cc = cv2.CascadeClassifier(str(CASCADE))
        if self.cc.empty():
            sys.exit(f"Could not load the cat-face detector: {CASCADE}")
        self.crop_cfg = load_crop_calibration(recalibrate)
        self.lock = threading.Lock()   # one request on the GPU at a time
        # cv2.CascadeClassifier is not safe to share between threads: concurrent detectMultiScale calls silently
        # return wrong boxes. Uploads (one HTTP thread each) and the camera worker all detect, so serialise it.
        self.detect_lock = threading.Lock()

    def face(self, img):
        crop, found, _ = self.detect(img)
        return crop, found

    def detect(self, img):
        """face() plus what the detector saw: info = {"boxes": [[x, y, w, h], ...] in image pixels, "chosen": index or None}."""
        rgb = np.asarray(img.convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]
        f = 640 / max(h, w)
        small = cv2.resize(bgr, (int(w * f), int(h * f))) if f < 1 else bgr
        f = min(f, 1.0)
        g = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        c = self.crop_cfg
        mp = int(c.get("min_face_px", 40))
        with self.detect_lock:
            boxes = self.cc.detectMultiScale(g, scaleFactor=c.get("scale_factor", 1.05), minNeighbors=int(c.get("min_neighbors", 3)), minSize=(mp, mp))
        if len(boxes) == 0:
            s = min(h, w)
            y0, x0 = (h - s) // 2, (w - s) // 2
            return Image.fromarray(rgb[y0:y0 + s, x0:x0 + s]).resize((224, 224), Image.BICUBIC), False, {"boxes": [], "chosen": None}
        all_boxes = [[float(v) / f for v in b] for b in boxes]
        chosen = max(range(len(boxes)), key=lambda i: boxes[i][2] * boxes[i][3])
        x, y, bw, bh = max(boxes, key=lambda b: b[2] * b[3]) / f
        cx, cy = x + bw / 2 + c["crop_dx"] * bw, y + bh / 2 + c["crop_dy"] * bw
        half = c["crop_scale"] * bw / 2
        x0, y0, x1, y1 = (int(round(v)) for v in (cx - half, cy - half, cx + half, cy + half))
        pad = max(0, -x0, -y0, x1 - w, y1 - h)
        if pad:
            bgr = cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
            x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 + pad, y1 + pad
        crop = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
        return Image.fromarray(crop).resize((224, 224), Image.BICUBIC), True, {"boxes": all_boxes, "chosen": chosen}

    @torch.no_grad()
    def embed(self, face, variants=("clean", "door")):
        """Both models, for the given variants. Photos use both; the continuous camera scores the real frame ("clean")."""
        with self.lock:
            return self._embed(face, variants)

    def _embed(self, face, names=("clean", "door")):
        variants = {"clean": face}
        if "door" in names:
            variants["door"] = degrade(face, "door", seed=0)
        variants = {k: v for k, v in variants.items() if k in names}
        out = {}
        for key, m in self.models.items():
            out[key] = {}
            for v, im in variants.items():
                e = m(m.transform(im).unsqueeze(0).to(self.device)).float().cpu().numpy()[0]
                e = e / max(np.linalg.norm(e), 1e-12)
                out[key][v] = base64.b64encode(e.astype(np.float32).tobytes()).decode()
        return out


def data_url(img):
    buf = io.BytesIO()
    # Lossless preview: these are the pixels passed to the model transform.
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def make_handler(emb, cam=None):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(HERE / "web"), **kw)

        def _json(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/api/health":
                return self._json(200, {"ok": True, "models": list(emb.models), "camera": cam.describe() if cam else None})
            if self.path.startswith("/api/camera/"):
                if not cam:
                    return self._json(404, {"error": "No camera is configured. Start the server with --camera."})
                url = urlparse(self.path)
                q = parse_qs(url.query)
                if url.path == "/api/camera/status":
                    return self._json(200, cam.status())
                if url.path == "/api/camera/results":
                    try:
                        since = int(q.get("since", ["0"])[0])
                    except ValueError:
                        since = 0
                    return self._json(200, cam.results(since, q.get("epoch", [None])[0]))
                return self._json(404, {"error": "unknown endpoint"})
            return super().do_GET()

        def _camera_post(self):
            if not cam:
                return self._json(404, {"error": "No camera is configured. Start the server with --camera."})
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n) or b"{}") if n else {}
            if self.path == "/api/camera/start":
                cam.start(req.get("fps"))
                return self._json(200, cam.status())
            if self.path == "/api/camera/stop":
                cam.stop("Stopped")
                return self._json(200, cam.status())
            if self.path == "/api/camera/reset":
                cam.stop("Reset")
                cam.reset()
                return self._json(200, cam.status())
            if self.path == "/api/camera/frame":   # "use this frame": the exact scored crop, embedded like an uploaded photo
                got = cam.crop_for(int(req["seq"]))
                if not got:
                    return self._json(404, {"error": "That frame is no longer available, or it was not scored."})
                face, frame_url = got
                door = degrade(face, "door", seed=0).convert("RGB")
                return self._json(200, {"original": frame_url, "crop": data_url(face), "door_crop": data_url(door), "face_found": True, "emb": emb.embed(face)})
            return self._json(404, {"error": "unknown endpoint"})

        def do_POST(self):
            if self.path.startswith("/api/camera/"):
                try:
                    return self._camera_post()
                except Exception as ex:  # noqa: BLE001
                    return self._json(400, {"error": f"Camera request failed ({type(ex).__name__})."})
            if self.path != "/api/embed":
                return self._json(404, {"error": "unknown endpoint"})
            try:
                n = int(self.headers.get("Content-Length", 0))
                if n > 15_000_000:
                    return self._json(413, {"error": "That photo is larger than 15 MB."})
                req = json.loads(self.rfile.read(n))
                raw = base64.b64decode(req["image"].split(",", 1)[-1])
                img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
                face, found = emb.face(img)
                door = degrade(face, "door", seed=0).convert("RGB")   # the same copy embed() scores
                return self._json(200, {"original": data_url(img.convert("RGB")), "crop": data_url(face), "door_crop": data_url(door), "face_found": found, "emb": emb.embed(face)})
            except Exception as ex:  # noqa: BLE001
                return self._json(400, {"error": f"Could not read that photo ({type(ex).__name__})."})

        def log_message(self, fmt, *a):
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser()
    from whocat import paths
    ap.add_argument("--ours", default=f"ckpt:{paths.CKPT / 'arc_coat_door' / 'best.pt'}")
    ap.add_argument("--base", default="petface")
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--calibrate", action="store_true", help="re-fit the detector crop on PetFace (needs the dataset)")
    ap.add_argument("--camera", metavar="SPEC", help="enable continuous camera mode: /dev/video0, a camera index, or replay:PATH (a recorded video or a folder of photos; shown as a replay, never as live)")
    ap.add_argument("--camera-fps", type=float, default=2.0, help="frames scored per second (default 2); slower inference skips frames, it never queues them")
    ap.add_argument("--camera-size", default="640x480", help="requested capture size (default 640x480)")
    ap.add_argument("--replay-hold", type=float, default=1.0, help="seconds each photo is shown when replaying a folder")
    ap.add_argument("--no-replay-loop", action="store_true", help="stop at the end of the replay instead of looping")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ours = Path(args.ours[5:]) if args.ours.startswith("ckpt:") else None
    if ours is not None and not (ours.exists() and (ours.parent / "config.json").exists()):
        sys.exit(f"Our trained model is missing ({ours}).\nSet it up with:  python demo/get_weights.py")
    names = {"ours": args.ours}
    if args.base == "petface" and not paths.PETFACE_WEIGHTS.exists():
        print(f"Note: PetFace's model not found at {paths.PETFACE_WEIGHTS}; the PetFace door is switched off (optional, see README).")
    else:
        names["petface"] = args.base
    if not (HERE / "web" / "bundle" / "bundle.json").exists():
        print("Note: no sample homes in demo/web/bundle; the page opens on 'Your own cat' (sample homes are optional, see README).")
    emb = Embedder(names, dev, args.calibrate)
    cam = None
    if args.camera:
        import camera
        w, h = (int(v) for v in args.camera_size.lower().split("x"))
        src = camera.make_source(args.camera, size=(w, h), loop=not args.no_replay_loop, hold=args.replay_hold)
        gpu = (lambda: {"gpu_allocated_mb": round(torch.cuda.memory_allocated() / 2**20, 1), "gpu_reserved_mb": round(torch.cuda.memory_reserved() / 2**20, 1)}) if dev == "cuda" else None
        cam = camera.CameraService(emb, src, fps=args.camera_fps, gpu_stats=gpu, device=dev)
        print(f"Camera mode: {src.label} at {args.camera_fps:g} scored frames/s (starts when you press Start in the page).")
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(emb, cam))
    shown = "localhost" if args.host in ("127.0.0.1", "0.0.0.0") else args.host
    print(f"WhoCat demo on http://{shown}:{args.port}  (device: {dev}). Ctrl+C to stop.")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if cam:
            cam.stop("Server stopped")
        srv.server_close()


if __name__ == "__main__":
    main()
