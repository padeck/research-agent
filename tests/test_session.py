"""Tests for research_agent.session — Session dataclass, save/load."""

import json
from pathlib import Path

from research_agent.session import Session, SubQuestionResult, SourceFinding, list_sessions


class TestSessionCreate:
    def test_create_session(self):
        session = Session.create(topic="AI", sub_questions=["Q1", "Q2"])
        assert session.topic == "AI"
        assert session.sub_questions == ["Q1", "Q2"]
        assert len(session.results) == 2
        assert all(r.status == "pending" for r in session.results)
        assert session.status == "planning"
        assert session.id and len(session.id) == 8

    def test_empty_sub_questions(self):
        session = Session.create(topic="T", sub_questions=[])
        assert session.results == []


class TestSessionStatus:
    def test_advance_status(self):
        session = Session.create(topic="T", sub_questions=["Q"])
        session.advance_status("researching")
        assert session.status == "researching"

    def test_is_resumable_planning(self):
        session = Session.create(topic="T", sub_questions=["Q"])
        assert session.is_resumable() is True

    def test_is_not_resumable_completed(self):
        session = Session.create(topic="T", sub_questions=["Q"])
        session.advance_status("completed")
        assert session.is_resumable() is False

    def test_next_pending_index(self):
        session = Session.create(topic="T", sub_questions=["Q1", "Q2"])
        assert session.next_pending_index() == 0
        session.mark_sub_question(0, "completed")
        assert session.next_pending_index() == 1
        session.mark_sub_question(1, "completed")
        assert session.next_pending_index() is None

    def test_mark_sub_question_with_finding(self):
        session = Session.create(topic="T", sub_questions=["Q1"])
        finding = SourceFinding(source_title="S", source_url="https://s", source_type="web",
                                summary="sum", relevance_score=4)
        session.mark_sub_question(0, "in_progress", finding=finding)
        assert len(session.results[0].findings) == 1
        assert session.results[0].findings[0].source_title == "S"

    def test_mark_sub_question_with_error(self):
        session = Session.create(topic="T", sub_questions=["Q1"])
        session.mark_sub_question(0, "failed", error="Network error")
        assert session.results[0].error == "Network error"

    def test_completed_count(self):
        session = Session.create(topic="T", sub_questions=["Q1", "Q2", "Q3"])
        session.mark_sub_question(0, "completed")
        session.mark_sub_question(1, "completed")
        assert session.completed_count() == 2

    def test_total_count(self):
        session = Session.create(topic="T", sub_questions=["Q1", "Q2"])
        assert session.total_count() == 2


class TestSessionPersistence:
    def test_save_and_load(self, tmp_path: Path):
        session_dir = tmp_path / ".research_sessions"
        session = Session.create(topic="Test Topic", sub_questions=["SQ1", "SQ2"])
        path = session.save(session_dir)
        assert path.exists()

        loaded = Session.load(session.id, session_dir)
        assert loaded.topic == "Test Topic"
        assert loaded.sub_questions == ["SQ1", "SQ2"]
        assert loaded.id == session.id
        assert len(loaded.results) == 2

    def test_save_updates_timestamp(self, tmp_path: Path):
        session = Session.create(topic="T", sub_questions=[])
        before = session.updated_at
        import time
        time.sleep(0.01)
        session.save(tmp_path)
        after = session.updated_at
        assert after > before

    def test_load_nonexistent(self, tmp_path: Path):
        import pytest
        with pytest.raises(FileNotFoundError):
            Session.load("nonexistent", tmp_path)


class TestListSessions:
    def test_list_empty_dir(self, tmp_path: Path):
        assert list_sessions(tmp_path / "empty_dir") == []

    def test_list_sessions(self, tmp_path: Path):
        s1 = Session.create(topic="Alpha", sub_questions=[])
        s2 = Session.create(topic="Beta", sub_questions=[])
        s1.save(tmp_path)
        s2.save(tmp_path)

        sessions = list_sessions(tmp_path)
        assert len(sessions) == 2
        topics = {s["topic"] for s in sessions}
        assert topics == {"Alpha", "Beta"}


class TestSubQuestionResult:
    def test_initial_state(self):
        r = SubQuestionResult(question="Q")
        assert r.status == "pending"
        assert r.findings == []
        assert r.error is None
        assert r.started_at is None
        assert r.completed_at is None


class TestSourceFinding:
    def test_minimal_finding(self):
        f = SourceFinding(source_title="T", source_url="https://u", source_type="web",
                          summary="s", relevance_score=3)
        assert f.source_title == "T"
        assert f.relevance_score == 3
