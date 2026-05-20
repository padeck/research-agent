# yt-agent

Local AI agent for asking questions about YouTube videos. Uses llama.cpp to run a local model — no API keys, no cloud.

## Quick start

```bash
pip install -r requirements.txt
pip install -e .

yt-agent "https://youtube.com/watch?v=VIDEO_ID" -m /path/to/model.gguf -q "What is the main topic?"
```

## Interactive mode

```bash
yt-agent "https://youtube.com/watch?v=VIDEO_ID" -m /path/to/model.gguf -i
```

## Requirements

- Python 3.10+
- A GGUF model file (e.g. Llama 3, Mistral, Phi-3)
- llama-cpp-python installed with appropriate backend (CPU or GPU)

## How it works

1. Fetches the YouTube transcript via `youtube-transcript-api`
2. Splits the transcript into overlapping chunks
3. Feeds chunks as context to a local LLM via llama.cpp
4. Answers questions based only on the transcript content
