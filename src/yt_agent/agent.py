"""Main agent logic: fetch, chunk, and answer questions about YouTube videos."""

from llama_cpp import Llama

from yt_agent.chunker import chunk_text
from yt_agent.model import load_model, query_model
from yt_agent.transcript import fetch_transcript


class YtAgent:
    """Agent that answers questions about YouTube videos using a local LLM."""

    def __init__(self, model_path: str):
        self.llm = load_model(model_path)
        self.chunks: list[str] = []

    def load_video(self, video_id: str, chunk_size: int = 4000) -> int:
        """Load a YouTube video transcript and chunk it.

        Args:
            video_id: YouTube video ID or URL.
            chunk_size: Characters per chunk.

        Returns:
            Number of chunks created.
        """
        transcript = fetch_transcript(video_id)
        self.chunks = chunk_text(transcript, chunk_size=chunk_size)
        return len(self.chunks)

    def ask(self, question: str) -> str:
        """Ask a question about the loaded video.

        Searches all chunks and returns the best answer.

        Args:
            question: The user's question.

        Returns:
            Model's answer.
        """
        if not self.chunks:
            return "No video loaded. Use load_video() first."

        full_context = "\n---\n".join(self.chunks)
        return query_model(self.llm, question, full_context)
