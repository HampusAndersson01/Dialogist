<p align="center">
  <img src="assets/logo.svg" alt="Dialogist" width="96" />
</p>
<h1 align="center">Dialogist</h1>
<p align="center">
  Local-first speech transcription and speaker attribution
</p>
<p align="center">
  <a href="#gpu-acceleration"><img src="https://img.shields.io/badge/GPU-NVIDIA_CUDA_12.1-76b900?logo=nvidia" alt="NVIDIA CUDA" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/Python-FastAPI-009688?logo=fastapi&logoColor=white" alt="Python and FastAPI" />
  <img src="https://img.shields.io/badge/React-TypeScript-3178C6?logo=react&logoColor=white" alt="React and TypeScript" />
  <img src="https://img.shields.io/badge/status-self--hosted_project-blue" alt="Self-hosted project" />
</p>

<p align="center"><a href="https://hampusandersson.dev">Developer portfolio</a> · <a href="#quick-start">Run locally</a> · <a href="#architecture">System design</a></p>

## Why I built it

Dialogist is a self-hosted application for turning speech recordings into timestamped, speaker-labelled transcripts. I wanted a workflow that processes recordings on the host I control rather than uploading them to a transcription API.

The engineering challenge is combining multiple ML stages with a responsive interface: a queued job streams progress to the browser, speaker boundaries are aligned with word-level timestamps, and results can be exported in useful formats.

Audio inference is local to the host. Initial model setup requires network access to Hugging Face and acceptance of model terms. This is a personal self-hosted project for trusted users, not a multi-tenant production service.

---

<p align="center"><img src="docs/transcript-demo.png" width="900" alt="Dialogist interface displaying an expressly synthetic transcript and export options" /></p>
<p align="center"><em>Actual frontend with simulated job data and synthetic transcript text; no model inference was run to produce this screenshot.</em></p>

## Features

- **GPU-accelerated transcription** — [faster-whisper](https://github.com/SYSTRAN/faster-whisper) on CUDA, CPU fallback with int8
- **Speaker diarization** — [pyannote.audio](https://github.com/pyannote/pyannote-audio) with overlap detection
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
- NVIDIA GPU with CUDA and working Docker GPU passthrough (the supplied Compose file reserves one GPU). The application supports CPU inference, but CPU-only deployment requires adjusting the supplied GPU reservation.
- A [HuggingFace](https://huggingface.co) account (see [HuggingFace Setup](#huggingface-setup))

### Install and run

```bash
git clone https://github.com/HampusAndersson01/Dialogist.git
cd Dialogist
```

Copy `.env.example` to `.env` and set your own token:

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
**Backend:** FastAPI + faster-whisper + pyannote.audio 4.0.3 + Silero VAD, running on Python 3.10.

One job runs at a time (GPU-safe). Jobs queue in order. All state is JSON on disk — no database. This is a single-user, local-network tool with no authentication. Do not expose the web UI or API directly on the public internet, and provide access controls before using it on a shared network. Recordings, transcripts and job metadata are stored on the host; protect the data volume and backups.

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

All settings are managed through the **Settings** page in the web UI (click the gear icon in the header).

Settings are persisted to `/data/settings.json` inside the Docker volume. Changes to most settings take effect immediately; changes to **model size** and **GPU enabled** require a container restart.

### Settings categories

| Category | Settings |
|---|---|
| **General** | Whisper model size, GPU enabled, log level |
| **Transcription** | Confidence threshold, max segment length, segment padding, merge gap threshold, diarization timeout |
| **Diarization** | Min/max speakers, refine short segments, min segment duration, smooth window, reclustering, recluster threshold, preprocess audio, debug mode |

### Migration from config.yaml

If upgrading from a previous version that used `config.yaml`, the backend will automatically:
1. Read the existing `config.yaml`
2. Convert it to `/data/settings.json`
3. Remove the old YAML file

No manual action is needed.

### Environment variables

Only `HF_TOKEN` is read from the environment (via `.env`). All other settings are managed through the UI.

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
| `GET` | `/api/settings` | Get current settings |
| `PUT` | `/api/settings` | Update and save settings |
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
| Out of GPU memory | Choose a smaller Whisper model (such as small or base) in Settings and restart when required |

---

## How Speaker Attribution Works

Dialogist uses a word-level speaker attribution pipeline:

1. **Audio normalization** — FFmpeg converts audio to 16 kHz mono WAV.
2. **Preprocessing** — Optional DC-offset removal, loudness normalization, and silence trimming for cleaner diarization input. A trim offset is tracked so timestamps can be realigned.
3. **Diarization** — pyannote.audio identifies speaker turns (start/end/speaker). Timestamps are shifted by the trim offset to match the original audio timeline.
4. **Transcription** — faster-whisper transcribes the full normalized audio with word-level timestamps.
5. **Word→Speaker assignment** — Each word is matched to the diarization segment with the greatest temporal overlap. If overlap is below 15ms, the nearest diarization segment (by midpoint) is used as a fallback.
6. **Majority voting** — A sliding window (±3 words) corrects isolated mis-attributed words, but speaker transition boundaries are explicitly protected to preserve short turns.
7. **Speaker turns** — Consecutive same-speaker words are grouped. Mixed turns (where the nominal speaker has <70% of words) are split at each speaker change point.
8. **Segment processing** — Turns are refined against VAD boundaries, padded, merged (same-speaker only), and clamped.
9. **Normalization** — Speaker labels are renumbered sequentially by first appearance (Speaker 1, 2, …N) with no gaps.

### How to Debug Diarization

Enable debug mode in the Settings UI (`Diarization → Debug mode`) or set it via the API:

```bash
curl -X PUT http://localhost:8212/api/settings \
  -H 'Content-Type: application/json' \
  -d '{"diarization": {"debug": true}}'
```

When enabled, the backend logs (visible via `docker compose logs -f dialogist-api`):

- **Raw diarization turns** — start/end/speaker for each pyannote output segment, plus per-speaker turn counts and durations.
- **Trim offset** — how much leading silence was removed during preprocessing, and confirmation that timestamps were compensated.
- **Timeline sanity check** — compares diarization span vs. word span vs. audio duration, and warns if they diverge by >2 seconds.
- **Word→speaker overlap scores** — per-speaker overlap accumulation, fallback counts, and distribution before/after majority voting.
- **Final speaker distribution** — segment count per speaker after all processing.

Debug logging is structured with `[Diarization][DEBUG]` or `[Pipeline][DEBUG]` prefixes and is off by default.

### Force Speaker Count

To constrain diarization to an exact number of speakers, use the `num_speakers` parameter when uploading:

```bash
curl -X POST http://localhost:8212/api/jobs \
  -F 'file=@interview.wav' \
  -F 'num_speakers=2'
```

Or set a default in Settings → Diarization → `num_speakers`. When set, pyannote will attempt to cluster exactly that many speakers. If the model's output doesn't match, the pipeline continues with whatever it finds.

### Running Tests

Tests exercise speaker attribution logic with mocked ML dependencies and no GPU or model downloads:

```bash
cd backend
python -m pip install pytest pydantic==2.6.3 numpy==1.26.4
python -m pytest tests/ -v
```

The current source has been checked with a successful frontend build and 28 mocked speaker-attribution tests. The screenshot above was rendered with a simulated local API; full model execution was not part of this verification.

---

## License

Application source: [MIT](LICENSE). The downloaded models, libraries and any input recordings are subject to their respective licenses and permissions. Speaker labels are estimated speaker groups, not verified identities.

