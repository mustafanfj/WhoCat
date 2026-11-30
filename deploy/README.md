# Exporting to the Jetson

How to take the camera-mode demo from the laptop to the Jetson Orin Nano, natively or in Docker. The design and
the reasons behind it are in [`demo/CAMERA_MODE.md`](../demo/CAMERA_MODE.md). The verified photo-demo install
that this builds on is in [`jetson/JETSON_ORIN_NANO_DEPLOYMENT.md`](jetson/JETSON_ORIN_NANO_DEPLOYMENT.md).

```
deploy/
  common/   entrypoint.sh, requirements.txt   shared by both images
  laptop/   Dockerfile, compose.yaml          x86-64, CPU only, replay clip
  jetson/   Dockerfile, compose.yaml, wheels/ arm64, GPU (NVIDIA runtime), /dev/video0
```

Both compose files use the repository root as build context and mount it read-only at `/app`
(`WHOCAT_DIR`, default `../..`). Run them from the repository root, as below.

**Status:** the native laptop run is tested with the real models. The Docker images have only been validated
with `docker compose config`, and nothing here has run on the Jetson yet.

## 1. Before you copy: back up the Jetson

The working photo demo in `~/whocat-photo-demo` is the fallback. Keep a full copy of its code (not the venv):

```bash
# on the Jetson
cd ~ && tar czf ~/whocat-photo-demo-backup-$(date +%Y%m%d-%H%M).tgz --exclude=.venv --exclude=__pycache__ whocat-photo-demo
hostname -I                                          # the IP to use below
```

To roll back: stop the camera server (or `docker compose -f deploy/jetson/compose.yaml down`), then
`cd ~ && tar xzf ~/whocat-photo-demo-backup-<stamp>.tgz` and start the photo demo as before.

## 2. Copy the change (from the laptop)

```bash
cd ~/projects/WhoCat/code
tar czf - --exclude=__pycache__ demo/server.py demo/camera.py demo/tests demo/replay \
    demo/web/app.js demo/web/app.css demo/web/index.html demo/CAMERA_MODE.md deploy \
  | ssh tahnoon@<jetson-ip> 'cd ~/whocat-photo-demo && tar xzf -'
```

The models, checkpoints and the `.venv` on the Jetson are not touched.

## 3. Native (first: uses the venv that is already verified)

```bash
cd ~/whocat-photo-demo
ps -p "$(cat server.pid)" -o pid,args && kill "$(cat server.pid)"   # stop the running photo demo
ls -l /dev/video*; groups                                           # your user needs the "video" group
.venv/bin/python demo/camera.py --check /dev/video0                 # camera alone, saves camera_check.jpg
WHOCAT_ROOT=$PWD OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  .venv/bin/python -u demo/server.py --host 0.0.0.0 --port 8123 --camera /dev/video0
```

Open `http://<jetson-ip>:8123` → Try your cat → Continuous camera → Start.

## 4. Docker (second)

```bash
docker info | grep -i runtime                            # must list nvidia
cd ~/whocat-photo-demo                                   # stop the native server first (same port)
docker compose -f deploy/jetson/compose.yaml up -d --build
docker compose -f deploy/jetson/compose.yaml logs -f     # expect "CUDA available: True" and "device: cuda"
docker compose -f deploy/jetson/compose.yaml down
```

Optional, to avoid the online wheel index: put the `torch` and `torchvision` aarch64 wheels used for the native
install into `deploy/jetson/wheels/` before building. The container refuses to start without CUDA and restarts
after a reboot (`restart: unless-stopped`). Replay instead of the camera:
`CAMERA=replay:/app/demo/replay/ginger_cat_replay.mp4 docker compose -f deploy/jetson/compose.yaml up -d`.

On the laptop, the same image runs on the CPU with the replay: `docker compose -f deploy/laptop/compose.yaml up --build`.

## 5. Validation checklist (record numbers, native and Docker)

1. **Start-up:** logs show `CUDA available: True` and `device: cuda`; `curl localhost:8123/api/health` lists both
   models and the camera.
2. **Photo demo unchanged:** three enrolment photos and a visitor photo give both decisions.
3. **Live camera:** the banner says "Live camera". Record from the page: Scored (effective fps), This frame
   (detection / both models / server total), Memory (process and GPU), and `tegrastats` for whole-board RAM.
4. **Detector miss:** point the camera away → "no cat face", the door says it is waiting.
5. **Unplug and replug:** "camera is disconnected", no decision; it recovers by itself when plugged back in.
6. **Stop and Reset:** Stop → no decision, `fuser /dev/video0` shows nothing; Reset clears the frames.
7. **Reboot (Docker):** the page comes back without logging in.

Write the results, including what was not tested, to `deploy/jetson/VALIDATION.md`.

## Known limits

- The visitor rule (≥ 3 of the newest 5 scored frames in 5 s) is experimental and not evaluated. The paper's
  single-photo metrics do not apply to it.
- No anti-spoofing: a photo of a cat on a phone is scored like a cat.
- The door is simulated. Nothing controls a physical cat flap.
- The replay is a recording and is always labelled as one.
