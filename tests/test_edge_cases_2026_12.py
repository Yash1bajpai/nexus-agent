"""Edge cases found by driving the real CLI, not by reading the existing tests.

Four failures a person can hit without trying hard: piped stdin, a damaged session
database, a stray file where the config directory belongs, and a malformed numeric
setting. Each one used to end in a spin or a raw traceback.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

from nexus_agent_ai.agent.core import _query_needs_tools
from nexus_agent_ai.cli import app as cli


def _history_db() -> Path:
    return Path.home() / ".nexus-agent" / "history.db"


def test_repl_ends_when_stdin_is_exhausted(monkeypatch):
    """Piped or closed stdin must end the session, not loop on click's Abort forever."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("NEXUS_AGENT_ASSUME_YES", "1")
    result = CliRunner().invoke(cli.app, ["repl", "-p", "openai"], input="")
    assert result.exit_code == 0, result.output
    assert "End of input" in result.output
    assert "Error during request" not in result.output


def test_sessions_reports_a_damaged_database():
    """A corrupt history.db is reported once, with a way out, not as a traceback."""
    db = _history_db()
    db.parent.mkdir(parents=True, exist_ok=True)
    db.write_bytes(b"this is not a sqlite database" * 40)

    result = CliRunner().invoke(cli.app, ["sessions"])
    assert result.exit_code == 1
    assert "Could not read the session database" in result.output
    assert "Traceback" not in result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)

    deleted = CliRunner().invoke(cli.app, ["sessions", "--delete", "all"])
    assert deleted.exit_code == 1
    assert "Could not read the session database" in deleted.output


@pytest.mark.skipif(os.name == "nt", reason="HOME does not drive Path.home() on Windows")
def test_cli_starts_when_the_config_path_is_a_file(tmp_path):
    """A file sitting where ~/.nexus-agent belongs must not break every command at import."""
    home = tmp_path / "home"
    home.mkdir()
    (home / ".nexus-agent").write_text("not a directory")
    env = {**os.environ, "HOME": str(home), "NEXUS_AGENT_HOME": str(home / ".nexus-agent")}
    env.pop("NEXUS_AGENT_ASSUME_YES", None)

    result = subprocess.run([sys.executable, "-m", "nexus_agent_ai", "--version"],
                            capture_output=True, text=True, env=env, timeout=180)
    assert result.returncode == 0, result.stderr
    assert "Nexus-Agent CLI" in result.stdout
    assert "Traceback" not in result.stderr


def test_invalid_numeric_setting_falls_back_to_the_default(tmp_path):
    """MAX_CONVERSATION_MESSAGES=abc used to be a ValueError at import, for every command."""
    home = tmp_path / "home"
    home.mkdir()
    env = {**os.environ, "HOME": str(home), "MAX_CONVERSATION_MESSAGES": "abc"}
    result = subprocess.run([sys.executable, "-m", "nexus_agent_ai", "--version"],
                            capture_output=True, text=True, env=env, timeout=180)
    assert result.returncode == 0, result.stderr
    assert "Nexus-Agent CLI" in result.stdout
    assert "MAX_CONVERSATION_MESSAGES" in result.stderr
    assert "using 60" in result.stderr
    assert "Traceback" not in result.stderr


def test_a_very_long_prompt_is_routed_quickly():
    """The intent patterns use .* between word groups, so a 100k prompt used to stall
    for minutes before any request was sent. The head-and-tail probe keeps it flat."""
    started = time.monotonic()
    assert _query_needs_tools("x" * 100000) is False
    assert _query_needs_tools("x" * 100000 + " please read config.py") is True
    assert time.monotonic() - started < 10


def test_pull_model_without_arguments_picks_a_model_that_fits(monkeypatch):
    """`pull-model` used to fetch the 2.6B model (about 3.6 GB of RAM) even when doctor
    and the setup wizard had picked the 1.2B model for the same machine."""
    import nexus_agent_ai.utils.model_select as model_select
    from nexus_agent_ai.providers import local_provider

    monkeypatch.delenv("NEXUS_AGENT_MODEL_REPO", raising=False)
    monkeypatch.delenv("NEXUS_AGENT_MODEL_FILENAME", raising=False)
    monkeypatch.setattr(model_select, "available_ram_gb", lambda: 1.6)
    monkeypatch.setattr(
        model_select, "pick_model",
        lambda gb, context_size=4096, android=False: {
            "repo": "LiquidAI/LFM2.5-1.2B-Instruct-GGUF",
            "filename": "LFM2.5-1.2B-Instruct-Q4_0.gguf",
            "reason": "Only 1.6 GB RAM free, so the small model was chosen.",
        },
    )
    seen = {}
    monkeypatch.setattr(
        local_provider.LocalProvider, "setup_model",
        lambda self, verify_download=False: seen.update(
            repo=self.model_id, file=self.filename) or "/tmp/model.gguf",
    )

    cli._pull_model()

    assert seen == {"repo": "LiquidAI/LFM2.5-1.2B-Instruct-GGUF",
                    "file": "LFM2.5-1.2B-Instruct-Q4_0.gguf"}
