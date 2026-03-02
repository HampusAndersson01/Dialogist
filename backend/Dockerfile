FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3-pip \
    python3.10-venv \
    python3.10-dev \
    build-essential \
    ffmpeg \
    curl \
    git \
    libsndfile1 \
    pkg-config \
    libavformat-dev \
    libavcodec-dev \
    libavdevice-dev \
    libavutil-dev \
    libavfilter-dev \
    libswscale-dev \
    libswresample-dev \
    && rm -rf /var/lib/apt/lists/*

# Set python3.10 as default
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1 && \
    update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1

WORKDIR /app

# Install PyTorch with CUDA 12.1 support first (separate layer for caching)
RUN pip install --upgrade pip setuptools wheel && \
    pip install torch==2.2.1+cu121 torchaudio==2.2.1+cu121 \
        --index-url https://download.pytorch.org/whl/cu121

# Copy requirements and install remaining deps (excludes pyannote.audio)
COPY requirements.txt .
RUN pip install -r requirements.txt

# Install pyannote.audio separately after torch to avoid resolution-too-deep.
# pip sees the pre-installed torch+cu121 as satisfied and resolves cleanly.
RUN pip install "pyannote.audio==4.0.3"

# Verify CUDA is accessible at build time
RUN python -c "\
import torch; \
print(f'PyTorch {torch.__version__}'); \
print(f'CUDA compiled: {torch.version.cuda}'); \
print(f'cuDNN: {torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else \"N/A\"}')"

# Copy application code
COPY app/ ./app/

# Create data directories (used as fallback; Docker volumes are the primary store)
RUN mkdir -p /data/uploads /data/output /data/jobs

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
