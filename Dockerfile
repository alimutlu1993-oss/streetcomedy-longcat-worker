# STREET COMEDY - LongCat-Video-Avatar 1.6 (offizielle Implementierung, ohne ComfyUI)
# Stack wie im offiziellen Repo: Python 3.10, torch 2.6.0 (cu124), flash-attn 2.7.4.post1. Laeuft auf Ampere/Ada (A40, A6000, L40S), NICHT auf Blackwell.
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 HF_HUB_ENABLE_HF_TRANSFER=1 \
    LONGCAT_MODELS=/models LONGCAT_REPO=/opt/LongCat-Video
RUN rm -f /etc/apt/sources.list.d/*.list; \
    apt-get update && apt-get install -y --no-install-recommends python3.10 python3-pip git ffmpeg wget ca-certificates libsndfile1 build-essential python3.10-dev \
    && ln -sf /usr/bin/python3.10 /usr/bin/python && rm -rf /var/lib/apt/lists/*

# torch 2.6.0 aus PyPI ist die CUDA-12.4-Variante
RUN pip install --no-cache-dir -U pip wheel setuptools && \
    pip install --no-cache-dir torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0
# vorkompiliertes flash-attn (Version laut offizieller Anleitung)
RUN pip install --no-cache-dir "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && pip install --no-cache-dir runpod "huggingface_hub[hf_transfer]"

# offizieller Code, fest auf einen Commit (15.11.2026, Avatar 1.6)
ARG LONGCAT_COMMIT=58eb336edc5c8c63389838727e40b8c18434e54e
RUN git clone https://github.com/meituan-longcat/LongCat-Video /opt/LongCat-Video && \
    cd /opt/LongCat-Video && git checkout ${LONGCAT_COMMIT}

WORKDIR /app
COPY patch_loader.py handler.py download_models.py /app/
# einzige Aenderung am offiziellen Code: RAM-Spitze beim INT8-Laden (siehe patch_loader.py)
RUN python /app/patch_loader.py
CMD ["python", "-u", "/app/handler.py"]
