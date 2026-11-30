# WhoCat continuous camera mode

**Status:** built and tested on a laptop-class sandbox with stand-in models and a recorded replay. **Not yet
tested on the Jetson, with its camera, or with the real models in camera mode.** Do not describe the camera
pipeline as working on the Jetson until the checklist in section 5 has been run there.

## 1. What it does

```
camera (or a recorded replay) ── capture thread: keeps only the newest frame
   └─ worker, at --camera-fps (default 2): picks the newest frame, never queues
        ├─ existing OpenCV cat-face detector + calibrated crop (same code as photos)
        ├─ no face → "no cat face", not scored (no centre-crop fallback in camera mode)
        ├─ several similar-sized faces → "several faces", not scored
        └─ one face → WhoCat + PetFace embeddings of the real crop (no synthetic door degradation)
   └─ /api/camera/results ← the page polls every 0.3 s
        └─ the page applies the existing thresholds and neighbour memory to every frame (same decide() as photos)
             └─ visitor result (experimental, see below) + every frame kept visible
```

* The camera is read **by the server**, so the page can be opened from the laptop over the LAN
  (`http://<jetson-ip>:8123`). The old browser-camera button still needs localhost/HTTPS; that is unchanged.
* One embedding job at a time (the existing GPU lock). If inference is slower than the sampling rate, frames are
  **skipped, not queued**; frames already older than 2 s are never scored.
* Results older than 3 s, a disconnected camera, a stopped camera, or an unreachable server all show
  **no door decision**, only the reason.
* Stop releases the camera. If no browser asks for results for 20 s, the server stops and releases the camera.
* Reset session (existing button) also stops the camera and clears every kept frame.
* "Use this frame as the visitor" / "Add this frame as enrolment photo" send the exact scored crop into the existing
  photo flow. Enrolment is still exactly three photos. **Nothing is remembered as a neighbour automatically**:
  that is still the explicit "Remember as a neighbour" button.
* Replay is labelled **REPLAY, not live camera footage** in the page and in every result.

### Visitor-level result (experimental, not evaluated)

Each frame is decided on its own. For the visitor result the page uses the newest 5 scored frames from the
last 5 s: it shows a decision only with at least 3 scored frames, and opens only if at least 3 of them open.
Three unscored frames in a row (no face / several faces) → waiting. **This rule has not been evaluated; the
paper's single-photo results do not apply to it.**

### Decisions and why

| Decision | Chosen | Alternative | Why |
|---|---|---|---|
| Face detector | Existing Haar cascade | A learned cat-face detector | The crop offsets and both models were calibrated/evaluated on this detector's boxes. On the phone clips it finds ~26 % of frames (handheld, side views); on a fixed door camera with the cat approaching it should do better. Revisit only if the Jetson test shows too few scored frames. |
| Where frames are captured | Server (OpenCV/V4L2) | Browser getUserMedia | The browser camera is the viewer's camera and needs localhost/HTTPS; the door camera is on the Jetson. |
| Door variant | Real frames as captured | Add the synthetic door degradation | The camera already *is* the door camera; it also halves GPU work (2 forward passes instead of 4). |
| Several faces | Not scored | Score the largest | It is unclear which cat is at the door; a wrong admit is worse than waiting. |

### Bug fixed on the way (affects the existing photo demo too)

`cv2.CascadeClassifier` is not safe to share between threads. The server already handles requests in parallel
threads; in a test with 4 threads, **606 of 720 detections returned wrong boxes with no error**. Two photos
uploaded at the same moment could get the wrong crop; the camera worker makes the overlap constant.
`Embedder.detect` now holds its own lock (separate from the GPU lock). A regression test covers it.

## 2. Laptop (native, the fastest check)

```bash
cd ~/projects/WhoCat/code
../.venv/bin/python -m unittest discover -s demo/tests -v          # 23 tests, about 1.5 min
../.venv/bin/python demo/server.py --port 8123 --camera replay:demo/replay/ginger_cat_replay.mp4
```

Open http://localhost:8123 → Try your cat → Continuous camera → Start. Enrol three photos of a cat first to see
door decisions (the replay is a ginger cat; any three photos of another cat should give "stays closed").
Ctrl+C stops the server. Without `--camera` the server is exactly the photo demo.

## 3. Laptop (Docker, CPU, replay only)

```bash
cd ~/projects/WhoCat/code
docker compose -f deploy/laptop/compose.yaml up --build             # http://localhost:8123
docker compose -f deploy/laptop/compose.yaml down
```

WSL normally cannot see a USB camera, so the laptop container always uses the replay. CPU timings are not Jetson timings.

## 4. Jetson

### 4a. Copy the change (from the laptop)

```bash
# on the Jetson, once: keep the current files
cd ~/whocat-photo-demo && tar czf ~/whocat-before-camera.tgz demo/server.py demo/web/app.js demo/web/app.css demo/web/index.html

# on the laptop
cd ~/projects/WhoCat/code
tar czf - demo/server.py demo/camera.py demo/tests demo/replay demo/web/app.js demo/web/app.css demo/web/index.html deploy demo/CAMERA_MODE.md \
  | ssh tahnoon@<jetson-ip> 'cd ~/whocat-photo-demo && tar xzf -'
```

To undo: `cd ~/whocat-photo-demo && tar xzf ~/whocat-before-camera.tgz && rm demo/camera.py`.

### 4b. Native first (uses the venv that is already verified)

```bash
cd ~/whocat-photo-demo
ps -p "$(cat server.pid)" -o pid,args && kill "$(cat server.pid)"   # stop the running photo demo
ls -l /dev/video*; groups                                           # your user needs the "video" group
WHOCAT_ROOT=$PWD OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  .venv/bin/python -u demo/server.py --host 0.0.0.0 --port 8123 --camera /dev/video0
```

Check the camera alone, without the models: `.venv/bin/python demo/camera.py --check /dev/video0` (saves `camera_check.jpg`).

### 4c. Docker (layer 1: the container; layer 2: Start/Stop in the page)

Needs the NVIDIA runtime: `docker info | grep -i runtime` must list `nvidia`. If Docker needs `sudo`, add yourself
to the `docker` group instead (`sudo usermod -aG docker $USER`, log out and in), so `${HOME}` in the compose
file is your home.

Optional, avoids the online wheel index: put the same `torch-2.8.0-…aarch64.whl` and
`torchvision-0.23.0-…aarch64.whl` used for the native install into `deploy/jetson/wheels/` before building.

```bash
cd ~/whocat-photo-demo                                   # stop the native server first (same port)
docker compose -f deploy/jetson/compose.yaml up -d --build
docker compose -f deploy/jetson/compose.yaml logs -f     # expect "CUDA available: True" and "device: cuda"
docker compose -f deploy/jetson/compose.yaml down        # stop (it then stays off after a reboot)
CAMERA=replay:/app/demo/replay/ginger_cat_replay.mp4 docker compose -f deploy/jetson/compose.yaml up -d   # replay instead
```

The container mounts the deployment **read-only** and starts again after a reboot (`restart: unless-stopped`).
It refuses to start if CUDA is not available, rather than silently running on the CPU. The native venv is untouched
and stays the fallback.

## 5. Jetson validation checklist (record the numbers)

1. Logs: `CUDA available: True` and `device: cuda`. `curl localhost:8123/api/health` lists both models and the camera.
2. Photo demo still works: three enrolment photos, a visitor photo, both decisions.
3. Camera, live: the banner says **Live camera**. Point it at a cat (or a cat photo on a phone, which is a photo,
   not a live cat: there is no anti-spoofing). Note from the page: **Scored** (effective fps), **This frame**
   (detection / both models / server total), **Browser**, **Memory** (process and GPU). Also run `tegrastats` for
   whole-board RAM.
4. Detector miss: point the camera away → frames show "no cat face" and the door says "Waiting: no cat face in view".
5. Unplug the camera → "camera is disconnected", no decision; plug it back → it recovers by itself.
6. Stop → no decision shown; `fuser /dev/video0` shows nothing. Reset session → frames cleared.
7. Reboot (Docker) → the page comes back without logging in.

## 6. What was tested, and what was not

Tested in a sandbox (x86 CPU, OpenCV 4.14, the real detector, **stand-in models**):
* 23 Python tests: photo path byte-identical to the original crop code; concurrent detection; newest-frame-only
  sampling with slow inference (no backlog, one GPU job at a time); no-face and multiple-face frames never scored;
  camera unplug/replug; idle release; Stop/Reset; old frames never scored; HTTP API; photo upload unchanged.
* Browser tests (headless Chrome) against the real server code with a replay and with a simulated camera:
  resident → opens, other cat → stays closed, no cat → waiting; no decision on stale, unscored or < 3 frames;
  replay labelled; Stop/Reset/disconnect/dead-server; no neighbour remembered automatically; no JS errors.
* Phone clips through the real detector: 54 of 207 sampled frames scorable (26 %).
* Docker: compose files validated, startup script logic tested, all pinned packages resolve for Python 3.10 on arm64
  and x86-64. **The images were not built** (no Docker daemon available) and the PyTorch CPU index could not be reached.

Tested on the laptop (WSL2, CUDA, **the real models**, replay clip, 30 Nov 2026): 1.99 frames/s processed at the
2 fps target, 49 % scored; detection median 46 ms, both models median 23 ms (about 1 s for the first, warm-up
frame), server total median 79 ms; embeddings finite and unit length; process 1.7 GB, GPU 423 MB allocated
(486 MB reserved). Checked by hand in the browser: another cat enrolled → door stays closed; frames of the
ginger cat enrolled → door would open.

Not tested: the Jetson, its camera, GPU timings and memory in camera mode, the Docker
build and NVIDIA runtime, long runs and heat, low light, a real cat at a real door. Not provided: physical cat-flap
control, anti-spoofing, retraining.
