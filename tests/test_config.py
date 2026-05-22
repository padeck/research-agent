"""Tests for research_agent.config — Config loading and overrides."""

from pathlib import Path

from research_agent.config import Config


class TestConfigDefaults:
    def test_default_config(self):
        config = Config()
        assert config.model.n_ctx == 8192
        assert config.model.n_gpu_layers == -1
        assert config.search.web_results == 10
        assert config.research.chunk_size == 3000
        assert config.output.format == "markdown"
        assert config.session.directory == ".research_sessions"

    def test_from_file_missing(self):
        config = Config.from_file("/nonexistent/path.yaml")
        assert config.model.n_ctx == 8192


class TestConfigFromFile:
    def test_from_file(self, tmp_path: Path):
        cfg_path = tmp_path / "test_config.yaml"
        cfg_path.write_text("""
model:
  path: "/models/test.gguf"
  n_ctx: 4096
  n_gpu_layers: 0
search:
  web_results: 5
""")
        config = Config.from_file(str(cfg_path))
        assert config.model.path == "/models/test.gguf"
        assert config.model.n_ctx == 4096
        assert config.model.n_gpu_layers == 0
        assert config.search.web_results == 5

    def test_from_file_partial_overrides(self, tmp_path: Path):
        cfg_path = tmp_path / "partial.yaml"
        cfg_path.write_text("search:\n  web_results: 3\n")
        config = Config.from_file(str(cfg_path))
        assert config.search.web_results == 3
        assert config.model.n_ctx == 8192  # default


class TestApplyOverrides:
    def test_apply_overrides(self):
        config = Config()
        overrides = {"output": {"format": "json"}}
        updated = config.apply_overrides(overrides)
        assert updated.output.format == "json"
        assert updated.model.n_ctx == 8192  # unchanged

    def test_apply_nested_overrides(self):
        config = Config()
        overrides = {"model": {"n_ctx": 4096, "path": "/new/path"}}
        updated = config.apply_overrides(overrides)
        assert updated.model.n_ctx == 4096
        assert updated.model.path == "/new/path"
