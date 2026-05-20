"""Session persistence: save, load, and resume research sessions."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class SourceFinding:
    source_title: str
    source_url: str
    source_type: str  # "web" or "arxiv"
    summary: str
    relevance_score: int


@dataclass
class SubQuestionResult:
    question: str
    status: str = "pending"  # pending, in_progress, completed, failed
    findings: list[SourceFinding] = field(default_factory=list)
    error: str | None = None
    started_at: str | None = None
    completed_at: str | None = None


@dataclass
class Session:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    topic: str = ""
    sub_questions: list[str] = field(default_factory=list)
    results: list[SubQuestionResult] = field(default_factory=list)
    status: str = "planning"  # planning, researching, synthesizing, completed, failed
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    error: str | None = None

    @classmethod
    def create(cls, topic: str, sub_questions: list[str]) -> Session:
        session = cls(
            topic=topic,
            sub_questions=sub_questions,
            results=[SubQuestionResult(question=q) for q in sub_questions],
        )
        return session

    @classmethod
    def load(cls, session_id: str, session_dir: Path) -> Session:
        path = session_dir / f"{session_id}.json"
        if not path.exists():
            raise FileNotFoundError(f"Session {session_id} not found at {path}")

        with open(path) as f:
            raw = json.load(f)

        results = [SubQuestionResult(**r) for r in raw.get("results", [])]
        return cls(
            id=raw["id"],
            topic=raw["topic"],
            sub_questions=raw.get("sub_questions", []),
            results=results,
            status=raw.get("status", "planning"),
            created_at=raw.get("created_at"),
            updated_at=raw.get("updated_at"),
            error=raw.get("error"),
        )

    def save(self, session_dir: Path) -> Path:
        session_dir.mkdir(parents=True, exist_ok=True)
        path = session_dir / f"{self.id}.json"
        self.updated_at = datetime.now(timezone.utc).isoformat()

        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

        return path

    def mark_sub_question(self, index: int, status: str, finding: SourceFinding | None = None, error: str | None = None):
        result = self.results[index]
        result.status = status
        if finding:
            result.findings.append(finding)
        if error:
            result.error = error
        if status == "in_progress" and not result.started_at:
            result.started_at = datetime.now(timezone.utc).isoformat()
        if status in ("completed", "failed"):
            result.completed_at = datetime.now(timezone.utc).isoformat()

    def advance_status(self, new_status: str):
        self.status = new_status
        self.updated_at = datetime.now(timezone.utc).isoformat()

    def is_resumable(self) -> bool:
        return self.status in ("planning", "researching")

    def next_pending_index(self) -> int | None:
        for i, result in enumerate(self.results):
            if result.status == "pending":
                return i
        return None

    def completed_count(self) -> int:
        return sum(1 for r in self.results if r.status == "completed")

    def total_count(self) -> int:
        return len(self.results)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def list_sessions(session_dir: Path) -> list[dict[str, str]]:
    if not session_dir.exists():
        return []

    sessions = []
    for path in sorted(session_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        with open(path) as f:
            raw = json.load(f)
        sessions.append({
            "id": raw["id"],
            "topic": raw["topic"],
            "status": raw.get("status", "unknown"),
            "created_at": raw.get("created_at", ""),
            "updated_at": raw.get("updated_at", ""),
        })
    return sessions
