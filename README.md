# AI Manga Studio (`ai-manga-studio`)

An end-to-end, local-first **AI Anime / Manga Short-Film Production Pipeline** written in Python. It orchestrates storyboard drafting, character consistency bibles, isolated TTS voiceover synthesis with frame-accurate timeline alignment, multi-provider image/video render queues, strict budget guards, a local web shot-review studio, and 1080p30 FFmpeg + multi-track NLE draft export.

## Key Features

- **Frame-Accurate Offline Render Pipeline (`phase1.py`, `src/ai_manga_studio/animatic.py`, `media.py`)**:
  - Deterministic `1920x1080 @ 30fps` canvas using half-open frame intervals `[start_frame, end_frame)`.
  - Produces `final_16x9.mp4`, frame-synced `.srt` subtitles, 4-track NLE draft bundles (visuals, dialogue, BGM, editable subtitles), and automated `ffprobe` validation (`validation.json`).
- **Character Bible & Consistency Management (`bible_importer.py`, `characters.py`, `ref_analyzer.py`)**:
  - Structured character sheets (`character_bible.json`), reference video shot breakdown, and visual consistency specs across episodes.
- **Isolated TTS & Audio-Driven Timeline Sync (`phase2a.py`, `tts_isolated.py`, `_cosyvoice_worker.py`)**:
  - Runs TTS synthesis in isolated worker processes and dynamically reflows shot durations from actual synthesized voiceover lengths.
- **Render Queue, Budget Guard & Local Review UI (`phase2b.py`, `phase3.py`, `budget_guard.py`, `review_server.py`, `review_ui.html`)**:
  - Serialized job queue (`queue.py`) with pluggable image/video providers (`providers.py`, `real_render.py`).
  - Built-in **Budget Guard** preventing runaway API spend before batch generation.
  - Lightweight local HTTP shot-by-shot review interface (`review_ui.html`) for human-in-the-loop approval.
- **Automated Test Suite (`tests/`)**:
  - Pytest coverage for episode manifests, character bibles, budget guardrails, TTS isolation, queue scheduling, review server, and end-to-end rendering.

## Project Structure

```text
ai-manga-studio/
├── src/ai_manga_studio/
│   ├── animatic.py          # Frame-accurate timeline & animatic assembly
│   ├── asset_pipeline.py    # Shot asset ingestion & versioning
│   ├── bible_importer.py    # Character & season bible parser
│   ├── budget_guard.py      # Pre-flight cost estimation & spend caps
│   ├── episode.py           # Episode manifest schema & validation
│   ├── media.py             # FFmpeg / ffprobe rendering & verification
│   ├── providers.py         # Pluggable image/video/TTS provider adapters
│   ├── queue.py             # Deterministic shot render queue
│   ├── real_render.py       # Batch production render orchestrator
│   ├── review_server.py     # Local web review server
│   └── review_ui.html       # Shot-by-shot visual review UI
├── docs/pilot_30s_5shots/   # Sample 5-shot pilot spec & character bible
├── tests/                   # Pytest unit & integration tests
├── phase1.py .. phase3.py   # Stage CLI entrypoints
└── pyproject.toml
```

## Quick Start

### Prerequisites

- Python 3.12+
- `ffmpeg` and `ffprobe` available in `PATH`

### Setup & Offline Smoke Test

```bash
python -m venv .venv
# Activate your virtual environment, then install dependencies
pip install pytest

cp .env.example .env
# Configure your local data directory and model API keys in .env

# Run the offline 5-shot deterministic render smoke test
python -B -X utf8 phase1.py --build-test

# Run automated tests
pytest
```

## Roadmap (Planned Grok Integration)

- Integrate **Grok API** for automated storyboard & script-to-shotlist expansion.
- Add **Grok Imagine** & **Grok Voice** provider backends into `providers.py` for unified character-consistent keyframes, video clips, and expressive dialogue generation.

## License

MIT License — see [LICENSE](./LICENSE).
