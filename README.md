# LocalTranscript

Fully local, GPU-accelerated speech transcription system with speaker diarization. Optimized for long Swedish audio recordings (2+ hours).

## Architecture

- **Frontend**: React + Vite + TypeScript + Tailwind CSS
- **Backend**: FastAPI + faster-whisper + pyannote + Silero VAD
- **GPU**: NVIDIA CUDA with float16 compute
- **Container**: Docker Compose with NVIDIA runtime

## Features

- Smart speaker-aware segmentation (never chunks by fixed time windows)
- Speaker diarization with overlap detection
- Silero VAD for silence removal
- Configurable segment merging and padding
- Confidence scoring per segment
- Export: TXT, SRT, Markdown, JSON
- Real-time progress via WebSocket
- Graceful GPU → CPU fallback
- Streams large files to disk (no memory overflow)

## Pipeline

```
Upload → FFmpeg Normalize (16kHz mono WAV) → Silero VAD → pyannote Diarization
→ Segment Processing (pad ±0.2s, merge same-speaker, split long) 
→ faster-whisper Transcription (sequential, GPU) → Assembly → Export
```

## Prerequisites

1. **Docker** with Docker Compose v2
2. **NVIDIA GPU** with CUDA support
3. **GPU runtime** — see section for your platform below
4. **HuggingFace Token** (for pyannote models):
   - Create account at https://huggingface.co
   - Accept model terms at https://huggingface.co/pyannote/speaker-diarization-3.1
   - Accept model terms at https://huggingface.co/pyannote/segmentation-3.0
   - Generate token at https://huggingface.co/settings/tokens

### GPU on Windows (Docker Desktop + WSL2)

> This is the recommended setup for Windows hosts with an NVIDIA GPU.

**1. Install or update the NVIDIA GPU driver on Windows**

Download the latest Game Ready / Studio driver from
<https://www.nvidia.com/Download/index.aspx> and install it.
After installation, open **PowerShell** and verify:

```powershell
nvidia-smi
# Expected: a table showing your RTX 3070, driver version, and CUDA version
```

**2. Ensure WSL2 is installed and active**

```powershell
wsl --install          # installs Ubuntu by default; reboot if prompted
wsl --update           # ensure the latest WSL kernel
wsl -l -v              # all distros should show VERSION 2
```

**3. Verify GPU passthrough inside WSL**

```powershell
wsl nvidia-smi
# Expected: same table as on the Windows host
```

If it fails, reboot and ensure the **latest** NVIDIA driver is installed
(the WSL GPU driver is bundled with the regular Windows driver since R495).

**4. Configure Docker Desktop**

1. Open **Docker Desktop → Settings → General**
2. Check **"Use the WSL 2 based engine"** (must be ON)
3. Under **Resources → WSL Integration**, enable integration for your distro
4. Click **Apply & Restart**

> Docker Desktop ≥ 4.x with WSL2 backend automatically exposes the GPU to
> containers when the `deploy.resources.reservations.devices` section is
> present in the Compose file. No separate "NVIDIA Container Toolkit"
> install is needed on Windows — the driver handles it via WSL.

**5. Verify GPU inside a container**

```powershell
docker run --rm --gpus all nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi
# Expected: nvidia-smi table inside the container
```

**6. Verify LocalTranscript backend**

```powershell
docker compose up --build -d
docker compose exec backend nvidia-smi
# Expected: nvidia-smi table

docker compose exec backend python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# Expected: True NVIDIA GeForce RTX 3070

# Or use the debug endpoint:
curl http://localhost:8212/debug/gpu
# Expected JSON: {"cuda_available": true, "device_name": "NVIDIA GeForce RTX 3070", ...}
```

### GPU on Linux (NVIDIA Container Toolkit)

```bash
# Ubuntu/Debian
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

## Quick Start

1. **Clone and configure:**
   ```bash
   cd LocalTranscript
   ```

2. **Set your HuggingFace token in `.env`:**
   ```env
   HF_TOKEN=hf_your_token_here
   ```

3. **Build and run:**
   ```bash
   docker compose up --build
   ```

4. **Open browser:**
   - Frontend: http://localhost:5173
   - API docs: http://localhost:8000/docs

## Configuration

All settings via environment variables in `.env`:

| Variable | Default | Description |
|---|---|---|
| `MODEL_SIZE` | `medium` | Whisper model (tiny/base/small/medium/large-v3) |
| `LANGUAGE` | `sv` | Transcription language |
| `CONFIDENCE_THRESHOLD` | `0.6` | Minimum confidence to include segment |
| `MAX_SEGMENT_LENGTH` | `30` | Maximum segment duration (seconds) |
| `GPU_ENABLED` | `true` | Use GPU acceleration |
| `MAX_CONCURRENT_SEGMENTS` | `1` | Parallel transcription segments (1 for low VRAM) |
| `SEGMENT_PADDING` | `0.2` | Padding around segments (seconds) |
| `MERGE_GAP_THRESHOLD` | `0.5` | Max gap to merge same-speaker segments |
| `HF_TOKEN` | `` | HuggingFace access token (required for diarization) |

## Project Structure

```
LocalTranscript/
├── docker-compose.yml
├── .env
├── backend/
│   ├── Dockerfile
│   ├── requirements.txt
│   └── app/
│       ├── __init__.py
│       ├── main.py            # FastAPI app, routes, WebSocket
│       ├── config.py          # Settings from environment
│       ├── models.py          # Data models
│       ├── pipeline.py        # Pipeline orchestrator
│       ├── audio_utils.py     # FFmpeg normalization
│       ├── vad.py             # Silero VAD
│       ├── diarization.py     # pyannote speaker diarization
│       ├── segmentation.py    # Segment merging/padding
│       ├── transcription.py   # faster-whisper transcription
│       └── exporter.py        # TXT/SRT/MD/JSON export
└── frontend/
    ├── Dockerfile
    ├── package.json
    ├── vite.config.ts
    ├── tailwind.config.js
    ├── tsconfig.json
    ├── index.html
    └── src/
        ├── main.tsx
        ├── App.tsx
        ├── index.css
        ├── api.ts
        ├── hooks/
        │   └── useTranscription.ts
        ├── components/
        │   ├── FileUpload.tsx
        │   ├── ProgressBar.tsx
        │   ├── LogConsole.tsx
        │   ├── TranscriptViewer.tsx
        │   └── DownloadButtons.tsx
        └── types/
            └── index.ts
```

## GPU Memory Notes

- **GTX 1060 (6GB)**: Use `medium` model with `MAX_CONCURRENT_SEGMENTS=1`
- **RTX 3060 (12GB)**: Can use `large-v3` model
- **RTX 4090 (24GB)**: Can increase `MAX_CONCURRENT_SEGMENTS=2`

The pipeline processes segments sequentially by default, releasing GPU memory between stages to prevent OOM errors.

## Export Formats

- **TXT**: Speaker-labeled plain text with timestamps
- **SRT**: Standard subtitle format with speaker tags
- **Markdown**: Clean formatted conversation with metadata
- **JSON**: Full structured data (speaker, start, end, text, confidence, overlap)

## Troubleshooting

**Docker GPU not detected:**
```bash
# Linux:
docker run --rm --gpus all nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi
# Windows (PowerShell):
docker run --rm --gpus all nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi
```
If this fails on Windows, ensure Docker Desktop uses the WSL2 backend and your
NVIDIA driver is up to date. On Linux, reinstall NVIDIA Container Toolkit.

**Check GPU inside LocalTranscript:**
```bash
docker compose exec backend nvidia-smi
# Or hit the debug endpoint:
curl http://localhost:8212/debug/gpu
```

**pyannote model access denied:**
Ensure you accepted the model license on HuggingFace and set `HF_TOKEN`.

**Out of memory:**
Reduce `MODEL_SIZE` to `small` or `base`, or ensure `MAX_CONCURRENT_SEGMENTS=1`.

**Slow on CPU:**
Set `GPU_ENABLED=true` and ensure CUDA is available. CPU fallback works but is ~10x slower.
