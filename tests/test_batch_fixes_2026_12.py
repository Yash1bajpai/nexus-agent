"""Regression tests for the deferred batch fixes recorded during the Nov 2026
bigger-model slate (decision: nexus-batch-fixes-after-model-tests):

1. display.print_error fed untrusted error text to Rich with markup enabled;
   a model's literal "[/INST]" token crashed the error path (MarkupError) and
   masked the original error.
2. patch_file/write_file validation used ast.parse, which accepts a bare
   top-level "return" - a file that cannot compile was written to disk.
3. The unresolved-error map never retired stale errors: an early failed
   git_status kept a finished, verified task alive to max iterations and
   forced exit code 1.
"""

import pytest

from nexus_agent_ai.agent import core
from nexus_agent_ai.agent.core import Agent
from nexus_agent_ai.cli import display
from nexus_agent_ai.providers.base import BaseProvider, ProviderResponse, Tool, ToolCall
from nexus_agent_ai.providers.messages import assistant_message


MARKUP_LIKE = "Fatal execution error: unexpected token [/INST] at position 495 [bold] oops"


def test_print_error_survives_markup_like_text(capsys):
    display.print_error(MARKUP_LIKE)
    out = capsys.readouterr().out
    assert "[/INST]" in out and "[bold]" in out


def test_print_warn_and_info_survive_markup_like_text(capsys):
    display.print_warn(MARKUP_LIKE)
    display.print_info(MARKUP_LIKE)
    out = capsys.readouterr().out
    assert out.count("[/INST]") == 2


def test_thinking_tool_call_and_result_survive_markup_like_text(capsys):
    display.print_thinking("reasoning about [/INST] tokens")
    display.print_tool_call("patch_file", {"path": "x.py[/INST]", "target": "a", "replacement": "b"})
    display.print_tool_result("ERROR: saw [/INST] in output", 0.1, "run_tests")
    out = capsys.readouterr().out
    assert "[/INST]" in out


def test_status_update_survives_markup_like_text():
    status = display.create_status("Thinking...")
    try:
        display.update_status(status, "Running tool: bad[/INST](path='x')...")
    finally:
        display.stop_status(status)


def test_stream_chunk_is_not_parsed_as_markup(capsys):
    display.print_stream_chunk("partial [/INST] chunk")
    out = capsys.readouterr().out
    assert "[/INST]" in out


@pytest.mark.parametrize("operation", ["write", "patch"])
def test_toplevel_return_rejected_without_mutation(tmp_path, operation):
    from nexus_agent_ai.agent.tools import execute_patch_file, execute_read_file, execute_write_file

    p = tmp_path / "divider.py"
    original = "def divide(a, b):\n    return a / b\n"
    p.write_text(original)
    execute_read_file(str(p))
    body_only = "if b == 0:\n    return None\nelse:\n    return a / b\n"
    if operation == "write":
        result = execute_write_file(str(p), body_only)
    else:
        result = execute_patch_file(str(p), original, body_only)
    assert "syntax validation failed" in result
    assert p.read_text() == original
    assert not p.with_name("divider.py.bak").exists()


def test_new_file_with_toplevel_return_is_not_created(tmp_path):
    from nexus_agent_ai.agent.tools import execute_write_file

    p = tmp_path / "new_module.py"
    result = execute_write_file(str(p), "return 42\n")
    assert "syntax validation failed" in result
    assert not p.exists()


class Scripted(BaseProvider):
    model = "scripted"

    def __init__(self, turns, local=False):
        self.turns = list(turns)
        self.is_local = local

    def complete(self, messages, tools, system):
        turn = self.turns.pop(0)
        if isinstance(turn, tuple):
            call = ToolCall(f"call_{len(self.turns)}", turn[0], turn[1])
            return ProviderResponse(tool_calls=[call], raw_assistant_message=assistant_message("", [call]))
        return ProviderResponse(text=turn, raw_assistant_message=assistant_message(turn, []))

    def stream(self, **kwargs):
        response = self.complete(**kwargs)
        if response.text:
            yield response.text
        yield response

    def format_tool_result_message(self, call_id, result):
        return {"role": "tool", "tool_call_id": call_id, "content": result}


def tool(name):
    return Tool(name, "", {}, lambda **kwargs: "unused")


def _git_fail_then_edit_then_green(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "calc.py"
    target.write_text("def add(a, b):\n    return a - b\n")

    def execute(name, args):
        if name == "git_status":
            return "ERROR: git status failed: not a git repository"
        if name == "run_tests":
            return "=== Pytest Results: PASSED ===\n1 passed"
        if name == "write_file":
            target.write_text(args["content"])
            return f"Wrote {args['path']}"
        raise AssertionError(f"unexpected tool {name}")

    monkeypatch.setattr(core, "execute_tool", execute)
    return [
        ("git_status", {}),
        ("write_file", {"path": "calc.py", "content": "def add(a, b):\n    return a + b\n"}),
        ("run_tests", {}),
        "Fixed the bug and verified: tests pass.",
    ]


def test_green_tests_retire_stale_nonwrite_error(tmp_path, monkeypatch):
    turns = _git_fail_then_edit_then_green(tmp_path, monkeypatch)
    agent = Agent(Scripted(turns, local=True), tools=[tool("git_status"), tool("write_file"), tool("run_tests")], verbose=False)
    final = agent.run("fix the add function in calc.py")
    assert agent.unresolved_errors == []
    assert "Tool errors occurred" not in final


def test_failed_write_survives_green_tests(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a - b\n")

    def execute(name, args):
        if name == "patch_file":
            return "ERROR: Target text not found in calc.py"
        if name == "run_tests":
            return "=== Pytest Results: PASSED ===\n1 passed"
        raise AssertionError(f"unexpected tool {name}")

    monkeypatch.setattr(core, "execute_tool", execute)
    agent = Agent(Scripted([
        ("patch_file", {"path": "calc.py", "target": "a - b", "replacement": "a + b"}),
        ("run_tests", {}),
        "All done.",
        "All done.",
        "All done.",
    ], local=True), tools=[tool("patch_file"), tool("run_tests")], verbose=False)
    agent.run("fix the add function in calc.py")
    assert any("Target text not found" in e for e in agent.unresolved_errors)


def test_stale_error_without_green_tests_stays_unresolved(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def execute(name, args):
        if name == "git_status":
            return "ERROR: git status failed: not a git repository"
        raise AssertionError(f"unexpected tool {name}")

    monkeypatch.setattr(core, "execute_tool", execute)
    agent = Agent(Scripted([
        ("git_status", {}),
        "The repo state is unavailable.",
        "Still cannot check git state.",
        "Final answer without git info.",
    ], local=True), tools=[tool("git_status")], verbose=False)
    final = agent.run("check git status")
    assert agent.unresolved_errors
    assert "Tool errors occurred" in final
