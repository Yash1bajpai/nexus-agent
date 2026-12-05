"""Regression tests for the unoffered-tool guidance wording.

When a model calls a real Nexus tool that this session never offered (for
example run_tests without execution consent), the old bare "not allowed in
this session" error made local models retry the same call blindly, burning
turns and ending runs uncleanly. The replacement message names the situation,
says why for run_tests, and tells the model to stop retrying and report what
it could not do.
"""

from nexus_agent_ai.agent import core
from nexus_agent_ai.agent.core import Agent, _unoffered_tool_message
from nexus_agent_ai.providers.base import BaseProvider, ProviderResponse, Tool, ToolCall
from nexus_agent_ai.providers.messages import assistant_message


def test_run_tests_message_explains_and_unblocks():
    msg = _unoffered_tool_message("run_tests")
    assert "not available in this session" in msg
    assert "test execution is not enabled" in msg
    assert "Do not call it again" in msg
    assert "not allowed" not in msg


def test_unknown_tool_message_is_generic_but_still_guiding():
    msg = _unoffered_tool_message("fly_to_moon")
    assert "not available in this session" in msg
    assert "Do not call it again" in msg
    assert "test execution" not in msg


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


def test_agent_loop_surfaces_guidance_for_unoffered_run_tests(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a + b\n")

    executed = []

    def execute(name, args):
        executed.append(name)
        return "ok"

    monkeypatch.setattr(core, "execute_tool", execute)
    agent = Agent(Scripted([
        ("run_tests", {}),
        "I edited nothing; I could not run the tests because they are not enabled here.",
        "I could not run the tests because they are not enabled here.",
        "I could not run the tests because they are not enabled here.",
        "I could not run the tests because they are not enabled here.",
    ], local=True), tools=[tool("read_file")], verbose=False)
    final = agent.run("verify calc.py")

    tool_results = [m for m in agent.memory.get() if m.get("role") == "tool"]
    assert any("not available in this session" in str(m.get("content")) for m in tool_results)
    assert any("Do not call it again" in str(m.get("content")) for m in tool_results)
    assert executed == []  # the unoffered tool must never execute
    assert "could not run the tests" in final
