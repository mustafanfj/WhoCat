# WhoCat photo demo on the Jetson Orin Nano

Deployed and tested on the actual Jetson on 24 November 2026. Open **http://172.20.10.6:8123** from the laptop while connected to the same hotspot. The existing photo demo is running on the Jetson GPU; no video processing, training, model conversion, or threshold changes were made. The laptop fallback at http://localhost:8124 remains available.

## Startup and shutdown

From Windows PowerShell (or WSL while its hotspot route works):

```powershell
ssh tahnoon@172.20.10.6
```

Then, on the Jetson, when the demo is stopped:

```bash
cd ~/whocat-photo-demo
./start-demo.sh
```

This exact startup path was tested. The script sets `WHOCAT_ROOT` to this checkout, uses `.venv/bin/python`, sets OMP/OpenBLAS threads to 4, and runs:

```bash
.venv/bin/python -u demo/server.py --host 0.0.0.0 --port 8123
```

The currently running instance was started in the background using:

```bash
cd ~/whocat-photo-demo
nohup ./start-demo.sh > server.log 2>&1 < /dev/null &
printf '%s\n' "$!" > server.pid
```

Check it with:

```bash
curl http://127.0.0.1:8123/api/health
cat server.pid
tail -20 server.log
```

Health returns `{"ok": true, "models": ["ours", "petface"]}`; the log confirms `device: cuda`. To stop the background instance, check that the recorded PID still identifies this demo, then stop it:

```bash
cd ~/whocat-photo-demo
ps -p "$(cat server.pid)" -o pid,args
kill "$(cat server.pid)"
```

Foreground startup stops with Ctrl+C. There is no boot service: restart the demo after a Jetson reboot. Do not start a second instance on the same port. The hotspot IP can change; use `hostname -I` on the Jetson if needed. Upload photos over the LAN URL; browser camera capture requires localhost/HTTPS and was outside this task.

## Verified device and environment

| Item | Observed on the Jetson |
| --- | --- |
| Device | NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super, aarch64 |
| OS | Ubuntu 22.04.5 LTS |
| L4T | 36.5.2-20260716114719, `/etc/nv_tegra_release` revision 5.2 |
| JetPack family | L4T maps to JetPack 6.2.3 in NVIDIA's archive; `nvidia-jetpack` metapackage is not installed, apt candidate is 6.2.3+b81 |
| Python | 3.10.12 |
| CUDA / cuDNN | CUDA toolkit 12.6.68; cuDNN 9.3.0.75 |
| RAM / disk before install | 7.4 GiB shared RAM, 6.4 GiB available; 3.7 GiB unused swap; 416 GB free on NVMe |
| Power mode | 25 W, unchanged |
| Initial framework | No torch, torchvision or timm installed in system Python |
| Demo environment | `/home/tahnoon/whocat-photo-demo/.venv`, with system site packages to reuse JetPack OpenCV |
| Installed in venv | torch 2.8.0, torchvision 0.23.0, timm 1.0.31, NumPy 1.26.4, Pillow 10.4.0, huggingface_hub 0.36.0 and required dependencies |
| Reused system packages | OpenCV 4.8.0 with Haar cascade support; PyYAML 5.4.1 and other satisfied Python dependencies |
| System packages after install | NumPy 1.21.5, OpenCV 4.8.0, Pillow 9.0.1 preserved |

NVIDIA's [JetPack archive](https://developer.nvidia.com/embedded/jetpack-archive) maps L4T 36.5.2 to 6.2.3. The ARM64 `cp310` torch/torchvision wheels came from the JetPack 6/CUDA 12.6 index used in [PyTorch's JetPack instructions](https://docs.pytorch.org/TensorRT/v2.12.0/getting_started/jetpack.html). Remaining wheels were downloaded on the laptop for Python 3.10/aarch64. Installation on the Jetson was offline with `--no-index`; no system packages, Docker images, CUDA libraries or existing application environments were changed.

System ensurepip was absent, so pip 25.3 was extracted into the new venv rather than installing apt packages. The venv overlays its NumPy/Pillow and framework packages while reusing system cv2. Exact venv additions are recorded in `~/whocat-photo-demo/requirements-installed.txt`. Pip also reported an inherited, pre-existing `onnxruntime-gpu` requirement for missing `coloredlogs`; WhoCat does not use that package, and it was left untouched.

## Transferred runtime

`~/whocat-photo-demo` contains 370 runtime files plus a checksum manifest: the existing server/web UI, all 12 example homes and their 176 clean/door image pairs, model/config modules, the detector XML, and the two assembled checkpoints. The transfer was 682,229,760 bytes as an uncompressed tar stream; no archive copy was stored on the Jetson. All 370 file hashes passed verification there.

Only runtime code was transferred: no training scripts, datasets, `demo_examples`, split-weight pieces, `.git`, laptop virtualenv, or old facial-expression model. The startup script, installed-package record and deployment evidence were added separately. Package installers are removed after successful setup; their hashes are retained on the device.

| Checkpoint | Verified SHA-256 |
| --- | --- |
| WhoCat `checkpoints/arc_coat_door/best.pt` | `8fb0189c49b41d300ba78030953fc2756fd9c5d95b6dc4c6f2cca17eb95750d6` |
| PetFace `checkpoints/petface/cat.pt` | `f167eb84add4f8d4f39115290da02700a501a5f6ba2b64489b5306f6f7ef92a6` |

WhoCat loads `vit_base_patch14_dinov2.lvd142m`, 224 × 224 RGB input and 512-d output. Its target normalization was verified as ImageNet mean/std, matching PetFace. Supplied weights and browser thresholds/margins were preserved. The PetFace model and example data retain their research licence.

## Tests and measured timing

- CUDA tensor multiplication, torch–NumPy conversion, and torchvision NMS on CPU and CUDA passed. CUDA identifies the GPU as `Orin`, capability 8.7.
- Both real checkpoints loaded strictly and produced finite, unit-normalized 512-element clean/door embeddings. Both-model construction took 7.11 seconds in the benchmark process.
- The Jetson-hosted UI was opened in Chromium on the laptop at the LAN URL. Three distinct enrolment photos and the same cat's held-out visitor photo all detected a face. PetFace accepted the visitor at `0.863 > 0.750`; WhoCat accepted at `0.758 > 0.509`.
- A front-facing whole cat in snow was detected; both doors rejected it as a different cat. Neighbour memory and switching to the actual simulated door crop passed. A ground/plant photo without a cat used the explicit centre-crop fallback. No JavaScript errors occurred.
- After a detached restart, health and the CUDA startup log were checked again. The service remains available after the temporary deployment SSH access is removed.

At unchanged 25 W power mode, after one warm-up request and explicit CUDA synchronization, `Embedder.embed` took **188.22, 195.64, and 187.74 ms** (median **188.22 ms**). This covers both models × clean/door variants: four forward passes, transforms and L2 normalization. It excludes face detection, request encoding, HTTP and browser rendering. These are three observations, not a sustained latency benchmark.

The same-cat visitor's browser upload/response took **781 ms**; the larger whole-cat upload took **1,721 ms**. All six tested upload/response times ranged from 781 to 1,905 ms, including the network and browser processing. These timings came from this WhoCat deployment, not the older expression-recognition runbook. One post-load memory snapshot showed 1.8 GiB used, 5.4 GiB available and no swap use; peak memory and sustained thermal behavior were not benchmarked.

Raw benchmark results, browser results, wheel hashes and package versions are stored with the deployed app. Browser screenshots remain on the laptop under `/tmp/whocat-deploy/jetson-same-cat.png` and `jetson-whole-cat.png`.

## Access and remaining limits

The old Wi-Fi (`192.168.0.133`) and USB (`192.168.55.1`) addresses timed out. PowerShell located the reachable hotspot connection; WSL SSH/SCP also worked at `172.20.10.6`, so the transfer used that route. Temporary deployment-key access is removed after testing. Normal SSH startup uses the user's own password/key.

No blocker remains for the tested photo demo. Auto-start after reboot, long-duration thermal testing, and physical camera use are not configured or tested. Nothing here deploys video processing or performs training. Keep the independent laptop demo as a fallback.
