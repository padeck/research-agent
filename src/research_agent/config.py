"""Configuration loading: config file + CLI overrides."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG_PATH = Path(__file__).parent.parent.parent / "research_config.yaml"


@dataclass
class ModelConfig:
    path: str = ""
    n_ctx: int = 8192
    n_gpu_layers: int = -1


@dataclass
class SearchConfig:
    web_results: int = 10
    arxiv_results: int = 5
    semantic_scholar_results: int = 5
    wikipedia_results: int = 3
    relevance_threshold: int = 3
    reddit_cooldown: float = 3.0


@dataclass
class ResearchConfig:
    max_sub_questions: int = 5
    max_sources_per_question: int = 5
    chunk_size: int = 3000
    chunk_overlap: int = 300


@dataclass
class OutputConfig:
    format: str = "markdown"
    include_sources: bool = True
    include_disputed: bool = True


@dataclass
class SessionConfig:
    directory: str = ".research_sessions"
    auto_save: bool = True


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    research: ResearchConfig = field(default_factory=ResearchConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    session: SessionConfig = field(default_factory=SessionConfig)

    @classmethod
    def from_file(cls, path: str | Path | None = None) -> Config:
        config_path = Path(path) if path else DEFAULT_CONFIG_PATH
        if not config_path.exists():
            return cls()

        with open(config_path) as f:
            raw = yaml.safe_load(f) or {}

        return cls._from_dict(raw)

    @classmethod
    def _from_dict(cls, raw: dict[str, Any]) -> Config:
        return cls(
            model=ModelConfig(**raw.get("model", {})),
            search=SearchConfig(**raw.get("search", {})),
            research=ResearchConfig(**raw.get("research", {})),
            output=OutputConfig(**raw.get("output", {})),
            session=SessionConfig(**raw.get("session", {})),
        )

    def apply_overrides(self, overrides: dict[str, Any]) -> Config:
        merged = self._to_dict()
        _deep_merge(merged, overrides)
        return self._from_dict(merged)

    def _to_dict(self) -> dict[str, Any]:
        return {
            "model": _dataclass_to_dict(self.model),
            "search": _dataclass_to_dict(self.search),
            "research": _dataclass_to_dict(self.research),
            "output": _dataclass_to_dict(self.output),
            "session": _dataclass_to_dict(self.session),
        }


def _dataclass_to_dict(obj: Any) -> dict[str, Any]:
    return {f.name: getattr(obj, f.name) for f in fields(obj)}


def _deep_merge(base: dict, override: dict) -> None:
    for key, value in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
