"""Command-line demo: load our trained WhoCat model, run the door on example images, save the results.

  python demo/get_weights.py        # once: joins the trained model into checkpoints/
  python demo/predict.py            # runs the sample homes in demo/web/bundle, writes demo/outputs/

Your own photos:

  python demo/predict.py --enrol owner1.jpg owner2.jpg owner3.jpg --visitor visitor.jpg \
                         [--neighbour neighbour1.jpg neighbour2.jpg] [--detect]

The door rule is the one in the report: the visitor is let in only if
  (1) its cosine similarity to the owner's template is above the look-alike threshold t, and
  (2) it is closer to the owner than to every stored neighbour by more than the margin m.
Thresholds come from demo/web/models.json (tuned on validation cats only).
Images in the bundle are already aligned 224x224 face crops; for ordinary photos pass --detect
to find and crop the cat face first (OpenCV cat-face detector, same crop as the live demo).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "scripts"))
import _boot  # noqa: E402,F401
from whocat import paths  # noqa: E402
from whocat.models import build  # noqa: E402

CFG = json.loads((HERE / "web" / "models.json").read_text())["models"]["ours"]
BUNDLE = HERE / "web" / "bundle"


class Door:
    def __init__(self, ckpt, device, detect=False):
        self.device = device
        self.model = build(f"ckpt:{ckpt}").eval().to(device)
        self.detector = None
        if detect:
            import importlib.util
            spec = importlib.util.spec_from_file_location("whocat_server", HERE / "server.py")
            srv = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(srv)
            self.detector = srv.Embedder.__new__(srv.Embedder)   # detector only, no second model load
            import cv2, threading
            self.detector.cc = cv2.CascadeClassifier(str(srv.CASCADE))
            self.detector.crop_cfg = dict(srv.CALIBRATED_CROP)
            self.detector.detect_lock = threading.Lock()

    def load(self, path):
        img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        if self.detector is not None:
            img, _ = self.detector.face(img)
        elif img.size != (224, 224):
            s = min(img.size)
            img = ImageOps.fit(img, (s, s)).resize((224, 224), Image.BICUBIC)
        return img

    @torch.no_grad()
    def embed(self, img):
        e = self.model(self.model.transform(img).unsqueeze(0).to(self.device)).float().cpu().numpy()[0]
        return e / max(np.linalg.norm(e), 1e-12)

    def decide(self, enrol, visitor, neighbours=()):
        tpl = np.sum([self.embed(im) for im in enrol], axis=0)
        tpl /= max(np.linalg.norm(tpl), 1e-12)
        x = self.embed(visitor)
        k = str(min(3, len(enrol)))
        t, m = CFG["t_lookalike"][k], CFG["margin"][k]
        s_owner = float(x @ tpl)
        s_nb = [float(x @ self.embed(n)) for n in neighbours]
        pass1 = s_owner > t
        pass2 = (s_owner - max(s_nb) > m) if s_nb else None
        return dict(s_owner=s_owner, t=t, m=m, s_neighbours=s_nb, pass1=pass1, pass2=pass2,
                    open=bool(pass1 and (pass2 is None or pass2)))


def font(size):
    for name in ("DejaVuSans-Bold.ttf", "arial.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def panel(enrol, visitor, neighbours, r, title, truth=None):
    """One result image: owner photos | visitor | stored neighbours, with the decision underneath."""
    T = 160
    tiles = [("Owner", im) for im in enrol] + [("Visitor", visitor)] + [(f"Neighbour {chr(65 + i)}", im) for i, im in enumerate(neighbours)]
    W = 20 + len(tiles) * (T + 12)
    H = 60 + T + 30 + 120
    out = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(out)
    d.text((20, 15), title, fill="black", font=font(22))
    for i, (lab, im) in enumerate(tiles):
        x = 20 + i * (T + 12)
        out.paste(im.resize((T, T)), (x, 60))
        if lab == "Visitor":
            d.rectangle([x - 3, 57, x + T + 2, 60 + T + 2], outline=(20, 110, 120), width=4)
        d.text((x, 60 + T + 6), lab, fill="black", font=font(15))
    y = 60 + T + 36
    ok = r["open"]
    d.text((20, y), "OPEN" if ok else "KEEP OUT", fill=(20, 130, 70) if ok else (190, 40, 40), font=font(30))
    c1 = f"1) match to owner {r['s_owner']:.3f} {'>' if r['pass1'] else '<='} t = {r['t']:.3f}  {'pass' if r['pass1'] else 'fail'}"
    if r["pass2"] is None:
        c2 = "2) no neighbours stored"
    else:
        gap = r["s_owner"] - max(r["s_neighbours"])
        c2 = f"2) owner - closest neighbour = {gap:+.3f} {'>' if r['pass2'] else '<='} m = {r['m']:.2f}  {'pass' if r['pass2'] else 'fail'}"
    d.text((200, y + 2), c1, fill="black", font=font(16))
    d.text((200, y + 26), c2, fill="black", font=font(16))
    if truth:
        d.text((200, y + 54), f"Ground truth: {truth}", fill=(90, 90, 90), font=font(16))
    return out


def run_bundle(door, out_dir, n_homes):
    b = json.loads((BUNDLE / "bundle.json").read_text())
    img = lambda p: door.load(BUNDLE / p)
    rows, correct, total = [], 0, 0
    for h in b["homes"][:n_homes]:
        enrol = [img(p) for p in h["enrol"]]
        stored = [img(n["stored"]) for n in h["neighbours"]]
        visits = [(v, "owner", True) for v in h["owner_visits"]]
        visits += [(v, f"look-alike neighbour {chr(65 + j)} (cat {n['cat']})", False)
                   for j, n in enumerate(h["neighbours"]) for v in n["visits"][:1]]
        for i, (p, who, should_open) in enumerate(visits):
            vis = img(p)
            r = door.decide(enrol, vis, stored)
            ok = r["open"] == should_open
            correct += ok
            total += 1
            name = f"{h['name'].replace(' ', '_').lower()}_visit{i + 1}.png"
            panel(enrol, vis, stored, r, f"{h['name']}: is this the owner's cat?", f"{who} -> should {'OPEN' if should_open else 'KEEP OUT'}").save(out_dir / name)
            rows.append(f"{h['name']:8s}  visit {i + 1}  {who:40s}  s_owner={r['s_owner']:.3f}  -> {'OPEN    ' if r['open'] else 'KEEP OUT'}  {'correct' if ok else 'WRONG'}")
    print("\n".join(rows))
    print(f"\n{correct}/{total} decisions correct. Result images in {out_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=str(Path(paths.CKPT) / "arc_coat_door" / "best.pt"))
    ap.add_argument("--enrol", nargs="+", help="1-3 photos of the owner's cat")
    ap.add_argument("--visitor", help="photo of the cat at the door")
    ap.add_argument("--neighbour", nargs="*", default=[], help="photos of neighbours the door already keeps out")
    ap.add_argument("--detect", action="store_true", help="detect and crop the cat face first (for ordinary photos)")
    ap.add_argument("--homes", type=int, default=4, help="how many sample homes to run (default 4)")
    ap.add_argument("--out", default=str(HERE / "outputs"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if not Path(a.ckpt).exists():
        sys.exit(f"Trained model not found at {a.ckpt}. Run: python demo/get_weights.py")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    door = Door(a.ckpt, a.device, detect=a.detect)
    if a.enrol and a.visitor:
        enrol = [door.load(p) for p in a.enrol]
        vis = door.load(a.visitor)
        nbs = [door.load(p) for p in a.neighbour]
        r = door.decide(enrol, vis, nbs)
        print(json.dumps(r, indent=1))
        panel(enrol, vis, nbs, r, "WhoCat door decision").save(out / "result.png")
        print(f"Result image: {out / 'result.png'}")
    else:
        if not (BUNDLE / "bundle.json").exists():
            sys.exit("No sample homes in demo/web/bundle. Pass --enrol and --visitor with your own photos.")
        run_bundle(door, out, a.homes)


if __name__ == "__main__":
    main()
