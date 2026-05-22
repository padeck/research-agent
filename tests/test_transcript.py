"""Tests for yt_agent.transcript — extract_video_id."""

from yt_agent.transcript import extract_video_id


def test_standard_youtube_url():
    assert extract_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"


def test_youtube_url_with_extra_params():
    assert extract_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=120s") == "dQw4w9WgXcQ"


def test_youtu_be_url():
    assert extract_video_id("https://youtu.be/dQw4w9WgXcQ") == "dQw4w9WgXcQ"


def test_youtu_be_url_with_params():
    assert extract_video_id("https://youtu.be/dQw4w9WgXcQ?si=abc123") == "dQw4w9WgXcQ"


def test_plain_video_id():
    assert extract_video_id("dQw4w9WgXcQ") == "dQw4w9WgXcQ"


def test_url_with_ampersand_in_path():
    url = "https://youtu.be/dQw4w9WgXcQ&feature=shared"
    assert extract_video_id(url) == "dQw4w9WgXcQ"


def test_url_trailing_slash():
    assert extract_video_id("https://youtu.be/dQw4w9WgXcQ/") == "dQw4w9WgXcQ"
