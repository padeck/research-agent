# AGENTS.md

## Project overview
Local AI agent that fetches YouTube transcripts, chunks them, and answers questions using a llama.cpp-served local model.

## Key commands
- `pip install -r requirements.txt && pip install -e .` — install and link the package
- `yt-agent "URL" -m model.gguf -q "question"` — single question
- `yt-agent "URL" -m model.gguf -i` — interactive mode

## Architecture
- `src/yt_agent/transcript.py` — YouTube transcript fetching (handles youtu.be and youtube.com URLs)
- `src/yt_agent/chunker.py` — splits text into overlapping chunks with sentence-aware boundaries
- `src/yt_agent/model.py` — llama.cpp wrapper, loads GGUF models, handles chat completion
- `src/yt_agent/agent.py` — orchestrates load -> chunk -> ask flow
- `src/yt_agent/cli.py` — argparse CLI entrypoint

## Model setup
- Requires a `.gguf` model file on disk (not downloaded automatically)
- `n_gpu_layers=-1` offloads all layers to GPU by default; set to 0 for CPU-only
- Context window defaults to 8192 tokens

## Transcript quirks
- Falls back from requested language to any manually created transcript if language not found
- No transcript available = exception (no auto-generated captions fallback yet)

## Chunking defaults
- Chunk size: 4000 chars, overlap: 500 chars
- Attempts sentence-boundary splits when possible

## Testing
- `pytest` — run all tests (pure unit tests, no LLM required)
- `pip install -e ".[dev]"` — install dev dependencies (pytest)
- Tests are in `tests/`, covering extract_video_id, chunkers, recency, search filters, parsing, config, and session logic.
- All tests are pure unit tests — no model or network needed.
