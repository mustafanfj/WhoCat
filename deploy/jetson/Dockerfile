# WhoCat demo runtime for the Jetson Orin Nano (JetPack 6.2.x, L4T R36.4/R36.5, CUDA 12.6, cuDNN 9.3).
#
# The image holds only the Python environment. The code and the checkpoints stay on the Jetson and are
# mounted read-only (see compose.jetson.yaml), so the image is not rebuilt for a code change and the
# 680 MB of checkpoints are never copied into it.
#
# NVIDIA has published no l4t-jetpack image newer than r36.4.0; it is the one NVIDIA recommends for
# JetPack 6.2, and its CUDA 12.6 / cuDNN 9.3 match the Jetson's own.
FROM nvcr.io/nvidia/l4t-jetpack:r36.4.0

ENV DEBIAN_FRONTEND=noninteractive PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-pip libgl1 libglib2.0-0 libopenblas0 \
 && rm -rf /var/lib/apt/lists/*

# Same versions as the verified native deployment (torch 2.8.0, torchvision 0.23.0 on JetPack 6.2).
# torch/torchvision must be the Jetson builds. The Jetson index has been offline at times and has replaced
# wheel files, so the exact wheels can be put in deploy/jetson/wheels/ (the ones used for the native install);
# then nothing is downloaded for them. Otherwise they come from the Jetson index.
ARG JETSON_INDEX=https://pypi.jetson-ai-lab.io/jp6/cu126
COPY deploy/jetson/wheels/ /wheels/
COPY deploy/common/requirements.txt /tmp/requirements.txt
# torch first (its own dependencies, then torch with --no-deps), so nothing pulls a generic torch from PyPI.
RUN python3 -m pip install --no-cache-dir filelock 'typing-extensions>=4.10' 'sympy>=1.13.3' networkx jinja2 fsspec numpy==1.26.4 Pillow==10.4.0 \
 && if ls /wheels/torch-2.8.0-*.whl >/dev/null 2>&1; then \
      python3 -m pip install --no-cache-dir --no-deps /wheels/torch-2.8.0-*.whl /wheels/torchvision-0.23.0-*.whl ; \
    else \
      python3 -m pip install --no-cache-dir --no-deps --index-url "$JETSON_INDEX" torch==2.8.0 torchvision==0.23.0 ; \
    fi \
 && python3 -m pip install --no-cache-dir -r /tmp/requirements.txt \
 && python3 -c "import cv2; assert hasattr(cv2, 'CascadeClassifier'); print('cv2', cv2.__version__)" \
 && (python3 -c "import torch, torchvision, timm; print('torch', torch.__version__, 'torchvision', torchvision.__version__, 'timm', timm.__version__)" \
     || echo "NOTE: torch could not be imported during the build. That is normal when Docker's default runtime is not nvidia; the container checks CUDA again at startup.") \
 && python3 -m pip freeze > /requirements-installed.txt

COPY deploy/common/entrypoint.sh /usr/local/bin/whocat-entrypoint
RUN chmod +x /usr/local/bin/whocat-entrypoint
WORKDIR /app
ENV WHOCAT_ROOT=/app OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 REQUIRE_CUDA=1
EXPOSE 8123
ENTRYPOINT ["whocat-entrypoint"]
