<p align="center">
  <img src="assets/logo.svg" alt="Dialogist logo" width="100" />
</p>
<h1 align="center">Dialogist</h1>
<p align="center">
  <strong>Local-first, privacy-focused transcription and speaker diarization</strong><br/>
  Powered by Whisper and Pyannote
</p>
<p align="center">
  <a href="#gpu-support"><img src="https://img.shields.io/badge/GPU-NVIDIA%20CUDA-76b900?logo=nvidia" alt="NVIDIA CUDA" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green" alt="MIT License" /></a>
</p>
<p align="center">
  Runs entirely on your machine — no cloud, no data leaves your network.<br/>
  Upload an audio file, get a speaker-labeled transcript with timestamps in seconds.
</p>

---

## Features

| | Feature |
|---|---|
| 🎙 | **GPU-accelerated transcription** via [faster-whisper](https://github.com/SYSTRAN/faster-whisper) |
| 👥 | **Speaker diarization** via [pyannote.audio](https://github.com/pyannote/pyannote-audio) 3.1 |
| 🔢 | **Manual speaker count** — set exact number or let it auto-detect |
| 🌍 | **Multi-language support** — all Whisper languages, manual or auto-detect |
| 📂 | **Export formats** — TXT, JSON, SRT, Markdown |
| 🐳 | **Docker-first deployment** — one command to run |
| 🔒 | **Fully local** — no cloud, no telemetry, no data collection |
| 🚀 | **Web UI** with live progress, WebSocket updates, and stage visualization |
| 🛑 | **Cancel running jobs** — graceful GPU cleanup |
| 🔄 | **Retry & History** — file-based job queue, retry failed jobs, full history |
| 🔁 | **Restart-safe** — jobs survive container restarts, no database needed |

---

## Architecture

```
┌─────────────┐     ┌──────────────────────────────────────────────────────┐
│  React UI   │────▶│  FastAPI Backend                                     │
│  (Vite +    │◀────│                                                      │
│   Tailwind) │ WS  │  Job Queue → FFmpeg Normalize → Silero VAD          │
│  :8211      │     │    → pyannote Diarization → Segment Processing      │
│             │     │    → faster-whisper Transcription → Export           │
└─────────────┘     └──────────────────────────────────────────────────────┘
                          │                          │
                          ▼                          ▼
                    NVIDIA GPU (CUDA)     /data/jobs/{id}/transcript.*
```

**Frontend:** React + Vite + TypeScript + Tailwind CSS
**Backend:** FastAPI + faster-whisper + pyannote + Silero VAD
**GPU:** NVIDIA CUDA with float16 compute
**Container:** Docker Compose with NVIDIA GPU runtime

---

## Quick Start

### Docker (Recommended)

```bash
git clone https://github.com/HampusAndersson01/Dialogist.git
cd Dialogist
```

Create a `.env` file with your HuggingFace token (see [First Run](#first-run--huggingface-setup)):

```env
HF_TOKEN=hf_your_token_here
```

Build and run:

```bash
docker compose up --build
```

Open your browser:

```
http://localhost:8211
```

---

## GPU Support

Dialogist requires an **NVIDIA GPU** with CUDA support for optimal performance.

### Requirements

- NVIDIA GPU with CUDA capability
- Latest NVIDIA drivers
- Docker with GPU support

### Windows (Docker Desktop + WSL2)

1. Install the latest NVIDIA GPU driver from [nvidia.com](https://www.nvidia.com/Download/index.aspx)
2. Ensure WSL2 is installed and active:
   ```powershell
   wsl --install
   wsl --update
   ```
3. Verify GPU passthrough: `wsl nvidia-smi`
4. In Docker Desktop → Settings → General → enable **"Use the WSL 2 based engine"**
5. Under Resources → WSL Integration, enable your distro

> Docker Desktop ≥ 4.x with WSL2 backend automatically exposes the GPU to containers. No separate NVIDIA Container Toolkit install is needed on Windows.

### Linux (NVIDIA Container Toolkit)

```bash
# Ubuntu/Debian
distribution=$(. /etc/os-release; echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
  sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

### Verify GPU Access

```bash
docker run --rm --gpus all nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi
```

---

## First Run & HuggingFace Setup

Dialogist uses **pyannote** models hosted on HuggingFace for speaker diarization. These are gated models that require you to accept their license terms.

### Steps

1. **Create a HuggingFace account** at [huggingface.co](https://huggingface.co)

2. **Accept model license terms** for both models:
   - [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
   - [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)

3. **Generate an access token** at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)

4. **Add the token** to your `.env` file:
   ```env
   HF_TOKEN=hf_your_token_here
   ```

### First Launch Behavior

On the first launch, Dialogist will automatically download:
- The Whisper model (~1.5 GB for `medium`)
- The pyannote diarization models
- The Silero VAD model

This may take several minutes. Subsequent launches use the cached models.

If the token is missing or invalid, Dialogist will log a clear error message:

```
[Dialogist][ERROR] HuggingFace token missing.
  Set HF_TOKEN in .env and press Retry.
```

---

## 🌍 Language Support

Dialogist supports **all Whisper languages** (100+). You can:

- **Select a language manually** for best accuracy
- **Use automatic detection** — Whisper will identify the language from the audio

### Manual selection improves:

- **Accuracy** — the model doesn't need to guess
- **Speed** — skips language detection overhead
- **Fewer hallucinations** — reduces spurious output in silent sections

### API Example

```json
POST /api/jobs
Content-Type: multipart/form-data

file=@interview.mp3
language=en
num_speakers=2
```

Response:

```json
{
  "job_id": "...",
  "status": "queued",
  "filename": "interview.mp3"
}
```

Omit `language` (or set to `null`) for automatic detection.

### Languages Endpoint

```
GET /api/system/languages
```

Returns:

```json
[
  {"code": "en", "name": "English"},
  {"code": "sv", "name": "Swedish"},
  {"code": "de", "name": "German"},
  ...
]
```

### Detected Language

When using auto-detect, Dialogist logs the detected language:

```
[Dialogist][Transcription] Detected language: English (en)
```

The detected language is also sent to the frontend via WebSocket and displayed in the UI.

---

## Configuration

### Job Queue & History

Dialogist uses a **file-based job queue** — no database required.

#### How It Works

- All job state is stored as JSON files in `/data/jobs/{job_id}/job.json`
- A single background worker processes one job at a time (GPU-safe)
- Jobs survive container restarts — on startup, queued jobs are re-queued and interrupted jobs are marked as failed
- All exports (TXT, SRT, JSON, MD) are stored alongside the job metadata

#### Job Lifecycle

```
queued → running → completed
                 → error (retryable)
                 → cancelling → cancelled (user-initiated)
```

#### Storage

Each job gets its own self-contained folder:

```
/data/jobs/{uuid}/
├── job.json          # Job metadata and status
├── original.mp3      # Uploaded audio file
├── transcript.json   # Full transcript (JSON)
├── transcript.txt    # Plain text export
├── transcript.srt    # SRT subtitles
└── transcript.md     # Markdown export
```

#### Example job.json

```json
{
  "id": "9f82ab34-...",
  "filename": "interview.mp3",
  "status": "completed",
  "language": "en",
  "num_speakers": 2,
  "progress": 1.0,
  "message": "Transcription complete",
  "created_at": "2025-03-01T10:00:00+00:00",
  "started_at": "2025-03-01T10:00:01+00:00",
  "completed_at": "2025-03-01T10:05:30+00:00",
  "duration_seconds": 342.5,
  "error": null
}
```

#### Design Principles

- **No database** — plain JSON files on disk
- **Single worker** — one job at a time, safe for GPU
- **Restart-safe** — state survives container restarts
- **Atomic writes** — job.json is written via temp file + rename to prevent corruption

---

### config.yaml

Settings can be configured via `config.yaml` (mounted into the container) or environment variables. Environment variables take priority.

```yaml
# Whisper model size: tiny, base, small, medium, large-v2, large-v3
model_size: medium

# Primary transcription language (ISO 639-1)
language: sv

# GPU acceleration
gpu_enabled: true

# Minimum segment confidence score
confidence_threshold: 0.6

# Diarization timeout in seconds
diarization_timeout: 1800
```

### Environment Variables

All settings can also be set via environment variables in `.env`:

| Variable | Default | Description |
|---|---|---|
| `HF_TOKEN` | _(required)_ | HuggingFace access token for diarization models |
| `MODEL_SIZE` | `medium` | Whisper model (`tiny` / `base` / `small` / `medium` / `large-v3`) |
| `LANGUAGE` | `sv` | Default/fallback transcription language (ISO 639-1 code). Overridden by per-request language selection. |
| `GPU_ENABLED` | `true` | Enable GPU acceleration |
| `CONFIDENCE_THRESHOLD` | `0.6` | Minimum confidence to include a segment |
| `MAX_SEGMENT_LENGTH` | `30` | Maximum segment duration in seconds |
| `MAX_CONCURRENT_SEGMENTS` | `1` | Parallel transcription segments (1 for low VRAM) |
| `SEGMENT_PADDING` | `0.2` | Padding around segments in seconds |
| `MERGE_GAP_THRESHOLD` | `0.5` | Max gap to merge same-speaker segments |
| `DIARIZATION_TIMEOUT_SECONDS` | `1800` | Diarization timeout in seconds |
| `LOG_LEVEL` | `INFO` | Logging level (`DEBUG` / `INFO` / `WARNING` / `ERROR`) |

---

## Project Structure

```
Dialogist/
├── docker-compose.yml
├── config.yaml
├── .env                        # Your environment variables
├── backend/
│   ├── Dockerfile
│   ├── requirements.txt
│   └── app/
│       ├── main.py             # FastAPI app, routes, WebSocket
│       ├── config.py           # Settings from env / config.yaml
│       ├── models.py           # Data models
│       ├── pipeline.py         # Pipeline orchestrator
│       ├── job_manager.py      # File-based job queue & worker
│       ├── audio_utils.py      # FFmpeg normalization
│       ├── vad.py              # Silero VAD
│       ├── diarization.py      # pyannote speaker diarization
│       ├── segmentation.py     # Segment merging / padding
│       ├── transcription.py    # faster-whisper transcription
│       ├── exporter.py         # TXT / SRT / MD / JSON export
│       ├── gpu.py              # GPU / CUDA utilities
│       ├── languages.py        # Whisper language list & helpers
│       └── errors.py           # Custom exceptions & system state
└── frontend/
    ├── Dockerfile
    ├── package.json
    ├── nginx.conf
    └── src/
        ├── App.tsx
        ├── api.ts
        ├── hooks/
        │   └── useTranscription.ts
        └── components/
            ├── FileUpload.tsx
            ├── ProgressBar.tsx
            ├── LogConsole.tsx
            ├── TranscriptViewer.tsx
            ├── DownloadButtons.tsx
            ├── JobHistory.tsx
            ├── LanguageSelect.tsx
            └── SystemStatusBanner.tsx
```

---

## Pipeline

```
Upload → Queue → FFmpeg Normalize (16kHz mono WAV)
  → Silero VAD (speech region detection)
  → pyannote Diarization (speaker identification)
  → Segment Processing (pad ±0.2s, merge same-speaker, split long)
  → faster-whisper Transcription (sequential, GPU)
  → Assembly → Export to /data/jobs/{id}/ (TXT, SRT, Markdown, JSON)
```

Only one job runs at a time (single worker, GPU-safe).
Each stage reports real-time progress to the frontend via WebSocket.

---

## API Documentation

When running, interactive API docs are available at:

```
http://localhost:8212/docs
```

### Key Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/jobs` | Upload file and create queued job |
| `GET` | `/api/jobs` | List all jobs (history, newest first) |
| `GET` | `/api/jobs/active` | Get current active job |
| `GET` | `/api/jobs/{id}` | Get job details (includes result when completed) |
| `DELETE` | `/api/jobs/{id}` | Delete job and all files |
| `POST` | `/api/jobs/{id}/cancel` | Cancel queued or running job |
| `POST` | `/api/jobs/{id}/retry` | Retry failed/cancelled job (new UUID) |
| `GET` | `/api/jobs/{id}/download/{fmt}` | Download result (txt/srt/md/json) |
| `GET` | `/api/system/languages` | List all supported Whisper languages |
| `GET` | `/api/system/status` | System readiness status |
| `POST` | `/api/system/retry` | Retry system initialization |
| `WS` | `/ws/{job_id}` | Real-time progress WebSocket |
| `GET` | `/api/health` | Health check |
| `GET` | `/api/debug/gpu` | GPU diagnostic info |

---

## Roadmap

- [ ] Batch processing (multiple files)
- [ ] Better speaker clustering algorithms
- [ ] Named speaker labeling (assign real names)
- [ ] REST API public mode (authentication, rate limiting)
- [x] Multi-language support with auto-detection
- [ ] Custom vocabulary / prompt support

---

## Troubleshooting

### "CUDA not available"

Ensure your NVIDIA drivers are installed and Docker can access the GPU:
```bash
docker run --rm --gpus all nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi
```

### "Model access denied"

You must accept the pyannote model licenses on HuggingFace:
1. https://huggingface.co/pyannote/speaker-diarization-3.1
2. https://huggingface.co/pyannote/segmentation-3.0

### "HuggingFace token missing"

Set `HF_TOKEN` in your `.env` file. Generate a token at https://huggingface.co/settings/tokens

### First run is slow

The first launch downloads ~2-3 GB of models. Subsequent runs use cached models stored in a Docker volume.

---

## License

[MIT License](LICENSE)

---

**Dialogist** — Local-first AI transcription. No cloud. No compromise.

