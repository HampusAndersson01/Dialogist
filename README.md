<p align="center">
  <img src="assets/logo.svg" alt="Dialogist" width="96" />
</p>
<h1 align="center">Dialogist</h1>
<p align="center">
  Local-first speech transcription with speaker diarization
</p>
<p align="center">
  <a href="#gpu-acceleration"><img src="https://img.shields.io/badge/GPU-NVIDIA_CUDA_12.1-76b900?logo=nvidia" alt="NVIDIA CUDA" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue" alt="MIT License" /></a>
</p>

Dialogist transcribes audio files and identifies who said what. It runs entirely on your hardware — no cloud services, no data leaves your network. Upload a file, get a timestamped, speaker-labeled transcript. Export to TXT, SRT, Markdown, or JSON.

---

## Features

- **GPU-accelerated transcription** — [faster-whisper](https://github.com/SYSTRAN/faster-whisper) on CUDA, CPU fallback with int8
- **Speaker diarization** — [pyannote.audio 3.1](https://github.com/pyannote/pyannote-audio) with overlap detection
- **Voice activity detection** — Silero VAD filters silence before processing
- **100+ languages** — manual selection or Whisper auto-detect
- **Real-time progress** — WebSocket updates per pipeline stage
- **File-based job queue** — single worker, restart-safe, no database
- **Cancel and retry** — graceful GPU cleanup; retry any failed job
- **Export** — TXT, SRT, Markdown, JSON per job

Accepts WAV, MP3, FLAC, OGG, M4A, WMA, AAC, OPUS, WEBM, and MP4 up to 10 GB.

---

## Quick Start

### Prerequisites

- Docker and Docker Compose
- NVIDIA GPU with CUDA (or CPU-only, slower)
- A [HuggingFace](https://huggingface.co) account (see [HuggingFace Setup](#huggingface-setup))

### Install and run

```bash
git clone https://github.com/HampusAndersson01/Dialogist.git
cd Dialogist
```

Create `.env`:

```env
HF_TOKEN=hf_your_token_here
```

```bash
docker compose up --build
```

Open **http://localhost:8211**. The first launch downloads ~2–3 GB of models; subsequent starts use cached weights.

---

## HuggingFace Setup

Dialogist uses gated pyannote models for diarization. You must accept their license terms before use.

1. Create an account at [huggingface.co](https://huggingface.co)
2. Accept the license on **both** model pages:
   - [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1)
   - [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)
3. Generate a token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
4. Add it to `.env` as `HF_TOKEN`

The UI shows a clear error with a Retry button if the token is missing or licenses are not accepted.

---

## GPU Acceleration

Uses CUDA 12.1 with float16 when an NVIDIA GPU is present. Falls back to CPU (int8) otherwise.

**Windows** — Install the latest NVIDIA driver; enable WSL2 in Docker Desktop. GPU passthrough is automatic. Verify with `wsl nvidia-smi`.

**Linux** — Install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), then `sudo systemctl restart docker`.

**Verify:**

```bash
docker run --rm --gpus all nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi
```

---

## Architecture

```
┌──────────────┐        ┌────────────────────────────────────────────────┐
│   React UI   │───────▶│  FastAPI Backend (single worker)               │
│   Nginx      │◀───────│                                                │
│   :8211      │   WS   │  Queue → Normalize → VAD → Diarize            │
│              │        │    → Segment → Transcribe → Export             │
└──────────────┘        └────────────────────────────────────────────────┘
                              │                       │
                              ▼                       ▼
                        NVIDIA GPU             /data/jobs/{id}/
                        (float16)              ├── job.json
                                               ├── transcript.*
```

**Frontend:** React 18 + TypeScript + Tailwind CSS + Vite, served by Nginx.
**Backend:** FastAPI + faster-whisper + pyannote + Silero VAD, running on Python 3.10.

One job runs at a time (GPU-safe). Jobs queue in order. All state is JSON on disk — no database. This is a single-user, local-network tool with no authentication.

### Pipeline stages

| Stage         | Description                                                        |
|---------------|--------------------------------------------------------------------|
| **Normalize** | FFmpeg → 16 kHz mono WAV                                          |
| **VAD**       | Silero VAD detects speech regions                                  |
| **Diarize**   | pyannote identifies speakers and overlaps                          |
| **Segment**   | Refine boundaries, pad, merge same-speaker, split long segments    |
| **Transcribe**| faster-whisper transcribes each segment on GPU                     |
| **Export**     | Write JSON, TXT, SRT, Markdown                                    |

Each stage streams progress via WebSocket. Cancel is possible at any stage boundary.

---

## Configuration

Priority: **environment variables** > **config.yaml** > **defaults**.

### Environment variables

Set in `.env` or `docker-compose.yml`:

| Variable | Default | Description |
|---|---|---|
| `HF_TOKEN` | — | **Required.** HuggingFace token |
| `MODEL_SIZE` | `medium` | `tiny` / `base` / `small` / `medium` / `large-v2` / `large-v3` |
| `LANGUAGE` | `sv` | Default language (ISO 639-1). Overridden per-request. |
| `GPU_ENABLED` | `true` | Set `false` to force CPU |
| `CONFIDENCE_THRESHOLD` | `0.6` | Low-confidence segment flagging threshold |
| `MAX_SEGMENT_LENGTH` | `30` | Max segment duration (seconds) |
| `SEGMENT_PADDING` | `0.2` | Padding around segment boundaries (seconds) |
| `MERGE_GAP_THRESHOLD` | `0.5` | Max gap to merge same-speaker segments (seconds) |
| `DIARIZATION_TIMEOUT_SECONDS` | `1800` | Diarization timeout (seconds) |
| `LOG_LEVEL` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |

### config.yaml

Optionally mounted at `/app/config.yaml`. Same keys in snake_case (`model_size`, `language`, `gpu_enabled`, etc.).

### Docker services

| Service | Host port | Description |
|---|---|---|
| `dialogist-web` | **8211** | Nginx reverse proxy + React build |
| `dialogist-api` | **8212** | FastAPI + Uvicorn |

Two Docker volumes persist data: `shared-data` (`/data` — jobs) and `huggingface-cache` (model weights).

---

## API

Swagger UI available at **http://localhost:8212/docs**.

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/jobs` | Upload file, create queued job |
| `GET` | `/api/jobs` | List all jobs (newest first) |
| `GET` | `/api/jobs/{id}` | Job detail (includes result when completed) |
| `DELETE` | `/api/jobs/{id}` | Delete job and files |
| `POST` | `/api/jobs/{id}/cancel` | Cancel queued or running job |
| `POST` | `/api/jobs/{id}/retry` | Retry job (new UUID) |
| `GET` | `/api/jobs/{id}/download/{fmt}` | Download transcript (`txt`/`srt`/`md`/`json`) |
| `GET` | `/api/system/status` | System readiness |
| `GET` | `/api/system/languages` | Supported languages |
| `GET` | `/api/health` | Health check |
| `WS` | `/ws/{job_id}` | Real-time progress |

---

## Troubleshooting

| Problem | Fix |
|---|---|
| CUDA not available | Check NVIDIA drivers; run `docker run --rm --gpus all nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi` |
| Model access denied | Accept licenses at [speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) and [segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0) |
| HF token missing | Set `HF_TOKEN` in `.env` — [generate one here](https://huggingface.co/settings/tokens) |
| First run is slow | Initial model download is ~2–3 GB; cached in a Docker volume after that |
| Out of GPU memory | Use a smaller `MODEL_SIZE` (`small` or `base`) |

---

## License

[MIT](LICENSE)

