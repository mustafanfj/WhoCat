# WhoCat demo runtime for the laptop (x86-64, CPU only). Same entrypoint and requirements as the Jetson image,
# so the container setup can be tried with the replay clip before the Jetson. CPU timings are not Jetson timings.
FROM python:3.10-slim-bookworm

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*
COPY deploy/common/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir filelock 'typing-extensions>=4.10' 'sympy>=1.13.3' networkx jinja2 fsspec numpy==1.26.4 Pillow==10.4.0 \
 && pip install --no-cache-dir --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0 \
 && pip install --no-cache-dir -r /tmp/requirements.txt \
 && python -c "import torch, torchvision, cv2, timm; print('torch', torch.__version__, 'cv2', cv2.__version__); assert hasattr(cv2, 'CascadeClassifier')" \
 && pip freeze > /requirements-installed.txt \
 && ln -s "$(command -v python)" /usr/local/bin/python3 2>/dev/null || true

COPY deploy/common/entrypoint.sh /usr/local/bin/whocat-entrypoint
RUN chmod +x /usr/local/bin/whocat-entrypoint
WORKDIR /app
ENV WHOCAT_ROOT=/app OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 REQUIRE_CUDA=0
EXPOSE 8123
ENTRYPOINT ["whocat-entrypoint"]
