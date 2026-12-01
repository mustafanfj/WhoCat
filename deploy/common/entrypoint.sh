#!/bin/sh
# Starts demo/server.py inside the container, like ~/whocat-photo-demo/start-demo.sh does natively.
#   CAMERA      /dev/video0 (default in the Jetson compose), replay:/app/demo/replay/ginger_cat_replay.mp4, or empty for photo-only
#   CAMERA_FPS  frames scored per second (default 2)
#   REQUIRE_CUDA=1  refuse to start on the CPU (the Jetson image sets it)
set -eu
cd /app
if [ ! -f demo/server.py ]; then
  echo "WhoCat code is not mounted at /app (expected /app/demo/server.py). Check WHOCAT_DIR in the compose file." >&2
  exit 2
fi
if [ "${REQUIRE_CUDA:-0}" = "1" ]; then
  if ! python3 -c "import sys, torch; ok = torch.cuda.is_available(); print('torch', torch.__version__, '| CUDA available:', ok); sys.exit(0 if ok else 3)"; then
    echo "CUDA is not available inside the container, so the models would run on the CPU. Refusing to start." >&2
    echo "Check that Docker uses the NVIDIA runtime:  docker info | grep -i runtime" >&2
    exit 3
  fi
fi
set -- python3 -u demo/server.py --host 0.0.0.0 --port "${PORT:-8123}"
if [ -n "${CAMERA:-}" ]; then
  set -- "$@" --camera "$CAMERA" --camera-fps "${CAMERA_FPS:-2}"
fi
echo "Starting: $*"
exec "$@"
