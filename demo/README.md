# WhoCat demo

A front-door simulator. One visitor, two cat doors side by side, each showing its decision, both checks and every score:
- the **WhoCat door**: our model with the full door rule (a threshold tuned on look-alike cats, and a memory of the neighbours it has turned away);
- the other door: our model with a plain threshold, or PetFace's model, depending on what is installed. Change either door under **Adjust the doors**.

## Quick start (any laptop)

```
git clone https://github.com/mustafanfj/WhoCat.git
cd WhoCat
pip install -r demo/requirements.txt
python demo/get_weights.py        # joins our model from weights/ (once, no download)
python demo/server.py             # then open http://localhost:8123
```

Open the page as `http://localhost:8123`: browsers allow the camera only on `localhost` or `https`. The models run on the CPU if there is no GPU; a photo takes about one to three seconds. No internet is needed after the download.

GitHub does not take files over 100 MB, so the weights are stored as pieces in `weights/`. `get_weights.py` joins them, checks their SHA-256, and puts `best.pt` and `config.json` in `checkpoints/arc_coat_door/`. Use `git clone` or **Code → Download ZIP**; both include the pieces.

## Two tabs

- **Example homes**: the 12 held-out PetFace homes, the five-scene tour, the scoreboard and the door settings. These use embeddings the models computed in advance (the sample-home bundle), so this tab also works without Python, for example in `WhoCat_demo.html`.
- **Try your cat** (needs `demo/server.py`): enrol the resident cat with exactly three photos (1 of 3, 2 of 3, Ready), photograph or upload a visitor, and see PetFace and WhoCat side by side with both checks of the full door rule. The presenter can say who the visitor really was (the page never guesses), remember a different cat as a neighbour, test a new photo of it, and reset the session. Nothing is trained and nothing is saved to disk.

If `python demo/server.py` stops with a message about `CascadeClassifier`, the environment has OpenCV 5, which removed the cat-face detector: `pip install "opencv-python-headless<5"`.

## What it can show

| You have | What the demo does |
|---|---|
| Our model only (the quick start) | Your own cat: webcam or uploaded photos, our model with a plain threshold vs the full door rule, neighbour memory, door-camera view, the paper's scoreboard |
| + PetFace's cat model in `checkpoints/petface/cat.pt` | Also PetFace's model as the second door, on every photo |
| + the sample-home bundle in `demo/web/bundle/` | Also 12 held-out PetFace homes, the five-scene guided tour, and a scoreboard counted on those homes |

PetFace's model comes from https://github.com/mapooon/PetFace. The bundle is made from the PetFace dataset with `python demo/export_bundle.py --ours ckpt:<path>/best.pt` (needs the dataset and our embedding caches). Both are under PetFace's non-commercial research licence, so they are not in this repository.

## Other ways to run it

- **Sample homes without Python models:** with the bundle in place, `python -m http.server 8123 --directory demo/web --bind 127.0.0.1` serves the page; the tour and scoreboard work, the camera does not.
- **One file:** `python demo/build_single.py` writes `demo/WhoCat_demo.html` (sample homes, opens by double-click).
- **On a remote GPU machine:** run `python demo/server.py` there and `ssh -L 8123:localhost:8123 <machine>` on your laptop, then open http://localhost:8123 on the laptop; the camera works because the page is still `localhost`.

## How it decides

Photos go through OpenCV's cat-face detector, cropped the way PetFace's aligned faces are framed (calibrated on 600 PetFace validation images); if no face is found, the centre square is used. Each model turns the face into a 512-d embedding; the enrolment embeddings are averaged into the owner template. The page then applies the door rule in the browser with the thresholds from `demo/web/models.json`, which were tuned on PetFace validation homes. Nothing is written to disk.


## Whole-image uploads and retry

“Try your cat” shows the original uploaded photo (resized by the browser) beside the lossless 224 × 224 crop actually passed to the model transforms. Visitor history restores the corresponding original/crop pair; select an enrolment thumbnail to inspect that photo. The detector status stays visible in both clear and simulated door-camera views. The largest detected face is used when several faces are present.

If no cat face is detected, the centre-crop fallback is shown **before adding the photo**. Choose **Retry with another photo**, **Retake with camera**, or **Discard this photo**. You can explicitly choose **Use centre crop anyway** for an illustrative comparison; the result is labelled as a fallback and cannot be remembered as a neighbour. A failure does not establish that there is no cat in the image. For a retry, use a closer, front-facing photo in good light or crop it around the face yourself. A failed detection stops a multi-photo upload batch; upload remaining photos after resolving it.

## Local validation on 24 November 2026

Real WhoCat and PetFace weights were used through `/api/embed` and Chromium on localhost. Detector parameters, model weights, similarity thresholds and margins were kept unchanged.

| Photo | Detector result |
| --- | --- |
| Whole ginger cat lying under a chair, looking down | **Miss**; centre-crop fallback |
| PetFace close-up `../demo_examples/Experiment_01_resident_117445/01_enrol_resident_3_photos/117445_13194.jpg` (from `code/`) | Face detected |
| Ground/plant photo without a cat | No face detected; centre-crop fallback |
| Two whole cats lying on a sofa, faces angled down | **Miss**; centre-crop fallback |
| Front-facing whole cat standing in snow | Face detected |

The whole-cat inputs were the [OpenCV tutorial cat photo](https://github.com/samwestby/OpenCV-Python-Tutorial/blob/main/assets/cat.jpg), [Hugging Face's COCO sample](https://huggingface.co/datasets/huggingface/documentation-images/blob/main/coco_sample.png), and [Wikimedia's cat in snow](https://commons.wikimedia.org/wiki/File:Felis_catus-cat_on_snow.jpg). These small checks do not measure detector recall. Test downloads and screenshots were kept under `/tmp/whocat-tests`, outside the repository.

API checks confirmed 512-element finite, unit-normalized embeddings for both models in clean/door variants, and pixel equality between returned PNG previews and the clean/door crops used by inference. Browser checks covered upload retry, explicit fallback use, three-photo enrolment, fallback visitor messaging, door-camera crop switching, neighbour memory, Example homes, and reset without JavaScript errors. Physical webcam capture and all Jetson hardware/runtime checks remain untested.

See [the WhoCat Jetson Orin Nano plan](../deploy/jetson/JETSON_ORIN_NANO_PLAN.md) before installing packages on the device. Keep this laptop demo as the presentation fallback.

## Continuous camera mode

Start the server with `--camera` to have it read a camera (`--camera /dev/video0`) or a recorded clip
(`--camera replay:demo/replay/ginger_cat_replay.mp4`) and score a few frames per second with the same detector, models
and thresholds. Without `--camera` the server is exactly the photo demo. The design, commands and what has been tested
are in [`CAMERA_MODE.md`](CAMERA_MODE.md).
