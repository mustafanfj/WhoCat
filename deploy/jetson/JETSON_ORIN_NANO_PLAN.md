# WhoCat Jetson Orin Nano deployment plan

Status: this was the pre-deployment plan. The photo demo was subsequently deployed and tested on the actual Jetson on 24 November 2026; see [verified startup commands and results](JETSON_ORIN_NANO_DEPLOYMENT.md). The checks and proposals below retain the planning context. Keep the working laptop demo as a fallback.

## Verify the device before choosing packages

The earlier runbook reports JetPack 6.2.x, L4T R36.5, Ubuntu 22.04, Python 3.10, CUDA 12.6, 8 GB shared memory and a USB camera at `/dev/video0`. These remain unverified. In particular, NVIDIA documents JetPack 6.2.1 with **L4T R36.4.4**, Ubuntu 22.04 and CUDA 12.6. Resolve the version pairing from the device's installed packages before selecting a framework build. [NVIDIA JetPack release notes](https://docs.nvidia.com/jetson/jetpack/release-notes/)

Run these read-only checks on the Jetson and save their output:

```bash
uname -m                               # must be aarch64
cat /proc/device-tree/model
cat /etc/nv_tegra_release
cat /etc/os-release
dpkg-query -W nvidia-jetpack nvidia-l4t-core
python3 --version
python3 -m pip debug --verbose          # Python ABI and supported wheel tags
/usr/local/cuda/bin/nvcc --version
ldconfig -p | rg 'cudnn|cudart|cusparseLt|openblas'
free -h                                # RAM is shared with the GPU
df -h . /tmp
nvpmodel -q                            # record power mode; do not change it yet
ls -l /dev/video0 /dev/v4l/by-id
id
v4l2-ctl --device=/dev/video0 --all      # if already installed
v4l2-ctl --device=/dev/video0 --list-formats-ext
```

Do not infer the CUDA toolkit version solely from `nvidia-smi`. Check each installed Python package independently so one missing module does not hide the others:

```bash
python3 - <<'PY'
import importlib, platform, sys
print(platform.machine(), sys.version, sys.executable)
for name in ('torch', 'torchvision', 'timm', 'cv2', 'numpy', 'PIL'):
    try:
        m = importlib.import_module(name)
        print(name, m.__version__, m.__file__)
        if name == 'torch':
            print('CUDA build', m.version.cuda, 'available', m.cuda.is_available())
            if m.cuda.is_available():
                print('GPU', m.cuda.get_device_name(0), m.cuda.get_device_capability(0))
                x = m.ones((32, 32), device='cuda')
                print('CUDA operation', (x @ x).sum().item())
                m.cuda.synchronize()
        if name == 'cv2':
            print('CascadeClassifier', hasattr(m, 'CascadeClassifier'))
            print(m.getBuildInformation())
    except Exception as e:
        print(name, type(e).__name__, str(e))
PY
```

Also check any existing container runtime and NVIDIA container toolkit before choosing a container route. Preserve a working device environment rather than upgrading its system Python or CUDA to match the laptop.

## WhoCat requirements from the current code and checkpoints

Inspected: `demo/server.py`, `whocat/models.py`, `whocat/degrade.py`, `whocat/paths.py`, both requirements files, `demo/get_weights.py`, and `checkpoints/arc_coat_door/config.json`.

| Component | Actual requirement |
| --- | --- |
| WhoCat checkpoint | `checkpoints/arc_coat_door/best.pt` plus sibling `config.json`; config selects `vit_base_patch14_dinov2.lvd142m`, `img_size=224`, `dim=512`. Loader reads checkpoint key `model` and constructs timm backbone with `pretrained=False`; no backbone download is needed. |
| Optional PetFace comparison | `checkpoints/petface/cat.pt`; torchvision ResNet-50 with Linear → 512 and BatchNorm neck. Loader accepts `state_dict_backbone` or a bare state dict. Preserve its research licence. |
| Input and output | RGB PIL crop → bicubic resize to 224 × 224 → float tensor in [0,1] → model normalization. PetFace uses ImageNet mean `(0.485,0.456,0.406)` / std `(0.229,0.224,0.225)`; WhoCat reads the timm pretrained configuration. Output is a 512-d embedding, L2-normalized by the server. Record actual WhoCat normalization on the target. |
| Detector | OpenCV 4, `CascadeClassifier`, and `edge/models/haarcascade_frontalcatface_extended.xml`. Use `CALIBRATED_CROP` from the server unchanged. Largest detected face is scored; failure uses a centre square with an explicit UI warning and retry. |
| Decision rule | `demo/web/models.json` and bundle model settings contain thresholds and margins; the browser applies enrolment averaging and neighbour memory. Keep these assets with the demo; a model-only deployment does not implement the door rule. |
| Demo runtime | PyTorch, matching torchvision, `timm>=1.0.9`, OpenCV 4, Pillow, NumPy. The training requirements also pull transformers, pandas, ONNX tooling, etc.; they are unnecessary for this checkpoint demo. |

Both checkpoint loaders currently use `torch.load(..., weights_only=False)`; use the supplied trusted checkpoints. Compare SHA-256 against `demo/get_weights.py`: WhoCat `8fb0189c49b41d300ba78030953fc2756fd9c5d95b6dc4c6f2cca17eb95750d6`, PetFace `f167eb84add4f8d4f39115290da02700a501a5f6ba2b64489b5306f6f7ef92a6`.

## Package compatibility gate

Select the complete set after reading the device checks, before issuing an install command:

| Package | Selection rule for ARM64 and JetPack |
| --- | --- |
| torch | Use a Jetson/iGPU build explicitly supporting the verified JetPack/L4T and CUDA stack, with the right Python ABI (e.g. `cp310`) and `linux_aarch64` tags. An x86 CUDA wheel or generic ARM CPU wheel is unsuitable for GPU inference. NVIDIA's current matrix lists JetPack 6.2 **containers** 25.02–25.06, but no standalone wheel in those rows. Verify the selected image's ARM64/iGPU support, Python and host compatibility; do not invent a JetPack 6.2 wheel URL. [NVIDIA compatibility matrix](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform-release-notes/pytorch-jetson-rel.html) |
| torchvision | Must match the exact torch build/ABI, including compiled operators. Upstream release families are torch 2.5 / vision 0.20, 2.6 / 0.21, 2.7 / 0.22, 2.8 / 0.23; these are candidate families, not certification of NVIDIA prerelease combinations. Prefer the framework image's matched build. If needed, build the matching vision tag against the installed torch on ARM64, and test it. [torchvision compatibility table](https://github.com/pytorch/vision#installation) |
| CUDA libraries and build prerequisites | Preserve JetPack's CUDA/cuDNN. Check the selected torch build's cuSPARSELt requirement and library loader resolution. NVIDIA's installation instructions require OpenBLAS and, for releases from 24.06, cuSPARSELt. For source-built vision, check compiler, Python headers, setuptools/wheel and JPEG/PNG development libraries. [NVIDIA installation instructions](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html) |
| timm | Start with `timm==1.0.31` (laptop-tested) if supported by the selected torch/Python build. Resolve its declared dependencies, including huggingface_hub, safetensors and PyYAML, without replacing torch/vision. Strictly load this checkpoint and record normalization. `>=1.0.9` alone is not a reproducible deployment pin. |
| NumPy and Pillow | Choose ARM64 wheels compatible with Python and binary packages. For an older JetPack torch/OpenCV stack built against NumPy 1, `numpy==1.26.4` is a candidate; first test `torch.from_numpy` and OpenCV conversions. Do not copy the laptop's NumPy 2.2.6 blindly. Pillow must provide `ImageOps.exif_transpose` and image decoding. Pin the working versions. |
| OpenCV | Prefer the existing JetPack/system OpenCV 4 if imports, cascade detection and V4L2 camera capture work in the chosen environment. Otherwise choose one ARM64 OpenCV 4 build compatible with NumPy. For upload/browser demo, a headless build suffices. Do not install both headless and GUI pip variants or overlay a working system cv2. Avoid OpenCV 5 because this code needs the cascade API. |

The local sandbox's CPU imports report Python 3.12, torch 2.15.0+cu132, torchvision 0.29.2+cu132, timm 1.0.31, OpenCV 4.12.0, NumPy 2.2.6 and Pillow 13.0.0. These identify the laptop environment, **not** a JetPack installation recipe. The project's training requirements comment about torch 2.7.0+cu128 is also not a Jetson pin.

## Installation proposal after the gate passes

1. Record selected artifact URLs/image digest, architecture, Python version, package versions and hashes in a device report. Reuse an existing working GPU framework environment where possible. If using a container, validate host compatibility and camera/device access before adding the demo.
2. Use an isolated device venv (with system site packages only if deliberately reusing JetPack's cv2/framework), or the verified container. Install the matched torch/vision artifacts and their CUDA dependencies first. Install timm and image dependencies under constraints that preserve that pair. Inspect pip's resolution before applying it. Do **not** run `pip install -r demo/requirements.txt` indiscriminately on the Jetson.
3. Copy `whocat/`, `scripts/_boot.py`, `demo/` (including web assets/bundle), the cascade, and both checkpoint/config assets to a separate device checkout. Confirm `WHOCAT_ROOT` resolves there and that outputs directories are writable. `python3 demo/get_weights.py` can assemble missing weights locally from repository parts and verify hashes; existing valid weights need no rewriting.
4. Smoke-test model construction on CPU, then CUDA, one model at a time before loading both into shared RAM. Do not switch to the small model without its own checkpoint and separately verified thresholds. Then start `python3 demo/server.py --port 8123` and check `/api/health` lists `ours` and `petface`.

The default server binds localhost. On the Jetson desktop, browse `http://localhost:8123`. To drive Jetson inference from the laptop browser, use `ssh -L 8123:localhost:8123 <jetson-user>@<jetson-host>` with the Jetson server running, then browse laptop `http://localhost:8123`. That browser's camera is the **laptop camera**. To exercise the Jetson USB camera, run the browser on the Jetson, or capture a frame on the Jetson and upload it. The Python demo server itself does not open `/dev/video0`.

Keep the independent laptop server available on port 8124 while port 8123 is forwarded; switch to `http://localhost:8124` if device setup is incomplete. No laptop dependency or model changes are required for this plan.

## Acceptance checks on the Jetson

- Import torch/vision/timm together, run a CUDA tensor operation and `torch.from_numpy`, load both checkpoints strictly, and test a torchvision compiled operator (e.g. `torchvision.ops.nms` on CPU and CUDA). Record versions and any ABI errors.
- Load the cascade and confirm `empty()` is false. Test whole-cat, close-up and no-cat images through `/api/embed`. Verify lossless previews match the actual crops; report detector misses and false positives. Failure is not proof that no cat is present.
- Compare fixed-image normalized embeddings/cosine scores and actual door decisions with the laptop at float32 precision, including probes close to thresholds. Test three-photo enrolment, Example homes, neighbour memory, history and reset. Keep thresholds fixed; investigate numerical differences before any precision optimization.
- Check `/dev/video0` ownership and supported format, then explicitly open it with OpenCV V4L2 and read/release several frames. Confirm frames show the intended camera and a real cat's face; use actual frames through the upload flow. Browser camera access also needs localhost/HTTPS and permission.
- Monitor `tegrastats` during model load and repeated clean/door requests. Record peak shared RAM, power mode, temperature, throttling, warm-up and end-to-end p50/p95 times with CUDA synchronization. Include both models and all four model/variant passes per request. No WhoCat Jetson latency or memory-fit claim is available yet.

## Later optimization

Only after PyTorch parity works, consider exporting **these WhoCat weights** to ONNX/TensorRT with input `1 × 3 × 224 × 224` and output `1 × 512`, preserving crop, normalization and door policy. This checkout contains the detector XML but no deployable ONNX model or `edge/config.json`; the existing `edge/README.md` describes older Nano/Pi work and is not an Orin Nano recipe. Build any TensorRT engine on the target stack and repeat score/decision parity checks before FP16/INT8 use.

The earlier facial-expression runbook's ONNX model, 48 × 48 input, `fedfer` commands, `checkin.py`, and latency figures do not apply to WhoCat.
