"""Fetch and parse YouTube video transcripts."""

from youtube_transcript_api import YouTubeTranscriptApi


def extract_video_id(url: str) -> str:
    """Extract video ID from various YouTube URL formats."""
    if "youtu.be/" in url:
        return url.split("youtu.be/")[-1].split("?")[0].split("&")[0].rstrip("/")
    if "v=" in url:
        return url.split("v=")[-1].split("&")[0]
    return url.strip()


def fetch_transcript(video_id: str, lang: str = "en") -> str:
    """Fetch transcript for a YouTube video.

    Args:
        video_id: YouTube video ID or full URL.
        lang: Preferred language code (default: "en").

    Returns:
        Full transcript as a single string.

    Raises:
        Exception: If no transcript is available.
    """
    vid = extract_video_id(video_id)
    transcript_list = YouTubeTranscriptApi.list_transcripts(vid)

    try:
        transcript = transcript_list.find_transcript([lang])
    except:
        transcript = transcript_list.find_manually_created_transcript()

    entries = transcript.fetch()
    return " ".join(entry["text"] for entry in entries)
