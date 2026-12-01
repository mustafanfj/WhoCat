# Deploying WhoCat: laptop and Jetson (edge AI)

WhoCat runs as a live camera pipeline on a laptop or on an NVIDIA Jetson Orin Nano. A camera watches the door; every
sampled frame goes through face detection and both face models, and the page shows the door decision as it updates.

## Pipeline

```mermaid
flowchart LR
    A[Camera<br/>or recorded clip] --> B[Capture<br/>newest frame only]
    B --> C[Sampler<br/>a few frames/s]
    C --> D[Cat-face detector<br/>+ 224×224 crop]
    D --> E[WhoCat + PetFace<br/>face embeddings]
    E --> F[Door rule<br/>per frame]
    F --> G[Visitor decision<br/>open / closed / waiting]
    subgraph Server [Server · Python · GPU]
    B
    C
    D
    E
    end
    subgraph Browser [Web page]
    F
    G
    end
```

| Part | File | What it does |
|---|---|---|
| Capture and sampler | `demo/camera.py` | Reads the camera (or a clip), keeps only the newest frame, scores a few frames per second |
| Detector and models | `demo/server.py` | OpenCV cat-face detector and crop; WhoCat (DINOv2 ViT-B) and PetFace (ResNet-50) embeddings on the GPU |
| Door rule and page | `demo/web/` | Compares each frame with the enrolled cat and the remembered neighbours; shows frame, crop, scores and decision |
| Containers | `deploy/` | Docker images for the laptop and the Jetson |

## Two steps to run it

1. **Start the container:** `docker compose … up`. The web page opens and the models load.
2. **Start the camera:** open the page → **Try your cat** → enrol three photos → **Continuous camera** → **Start**.
   **Stop** turns the camera off.

Photo upload works as soon as step 1 is done.

## Laptop

Needs Docker and the repository with our weights (`python demo/get_weights.py`, see [`demo/README.md`](../demo/README.md)).

```bash
docker compose -f deploy/laptop/compose.yaml up --build
```

Open http://localhost:8123. The laptop container plays the recorded clip `demo/replay/ginger_cat_replay.mp4`, which the
page labels as a replay. Stop with Ctrl+C, then `docker compose -f deploy/laptop/compose.yaml down`.

Without Docker: `python demo/server.py --camera replay:demo/replay/ginger_cat_replay.mp4` (or `--camera 0` for a webcam).

## Jetson Orin Nano

Needs JetPack 6.2, Docker with the NVIDIA runtime (`docker info | grep -i runtime` lists `nvidia`), and a USB camera at
`/dev/video0`.

```bash
git clone https://github.com/mustafanfj/WhoCat.git && cd WhoCat
python3 demo/get_weights.py
docker compose -f deploy/jetson/compose.yaml up -d --build
```

The first build downloads NVIDIA's JetPack base image, so it takes a while. Then open http://localhost:8123 on the Jetson
(or `http://<jetson-ip>:8123` from another computer) and press **Start**.

The container uses the GPU, reads the live camera, and starts again by itself after a reboot.

```bash
docker compose -f deploy/jetson/compose.yaml logs -f   # see it start
docker compose -f deploy/jetson/compose.yaml down      # stop it
```

If the NVIDIA runtime is missing:

```bash
sudo apt install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `CAMERA` | `/dev/video0` (Jetson), the clip (laptop) | A camera device, `replay:<path>` for a clip, or empty for photos only |
| `CAMERA_FPS` | `2` | Frames scored per second |

Example: `CAMERA_FPS=3 docker compose -f deploy/jetson/compose.yaml up -d`

PetFace's model is optional (`checkpoints/petface/cat.pt`, see [`demo/README.md`](../demo/README.md)). Without it, the second door uses our model with a plain threshold.

## Notes

- **Simulated door:** the door is a decision on screen; no cat flap is connected.
- **Experimental visitor decision:** "3 of the last 5 frames" is new and not part of the paper's evaluation.
