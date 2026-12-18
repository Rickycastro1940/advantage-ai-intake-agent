import json

from agent.core import Agent
from agent.llm import ScriptedClient, ToolCall, Turn
from agent.tools import SYSTEM_PROMPT, TOOLS


def make(turns, max_steps=6):
    client = ScriptedClient(turns)
    return Agent(client, TOOLS, SYSTEM_PROMPT, max_steps=max_steps), client


def test_tool_result_is_fed_back_before_final_answer():
    agent, client = make([
        Turn(tool_calls=[ToolCall("c1", "search_services", {"query": "invoices"})]),
        Turn(content="We parse invoices. Source: https://advantageaisolutions.pro/services#document-parsing"),
    ])
    result = agent.run("Do you handle invoices?")
    assert result.tools_called == ["search_services"] and result.steps[0].ok
    tool_msg = client.requests[1][-1]
    assert tool_msg["role"] == "tool" and tool_msg["tool_call_id"] == "c1"
    assert json.loads(tool_msg["content"])["matches"][0]["id"] == "documents"
    assert "parse invoices" in result.answer


def test_unknown_tool_becomes_an_error_the_model_can_see():
    agent, client = make([
        Turn(tool_calls=[ToolCall("c1", "delete_database", {})]),
        Turn(content="Sorry, I can't do that."),
    ])
    result = agent.run("hi")
    assert not result.steps[0].ok
    assert "Unknown tool" in json.loads(client.requests[1][-1]["content"])["error"]


def test_bad_arguments_are_rejected_by_schema_validation():
    agent, _ = make([
        Turn(tool_calls=[ToolCall("c1", "qualify_lead", {"need": "free stuff", "timeline": "now"})]),
        Turn(content="Let me ask a clarifying question."),
    ])
    result = agent.run("qualify me")
    assert not result.steps[0].ok and "must be one of" in result.steps[0].result["error"]


def test_missing_required_argument():
    agent, _ = make([Turn(tool_calls=[ToolCall("c1", "save_lead", {"email": "a@b.co"})]), Turn(content="ok")])
    assert "Missing required" in agent.run("save").steps[0].result["error"]


def test_consent_guard_holds_even_if_model_tries_to_save(tmp_path, monkeypatch):
    monkeypatch.setenv("LEADS_FILE", str(tmp_path / "leads.jsonl"))
    call = ToolCall("c1", "save_lead", {"email": "a@b.co", "need": "automation", "timeline": "later",
                                         "consent_to_contact": False})
    agent, _ = make([Turn(tool_calls=[call]), Turn(content="I'll need your OK first.")])
    result = agent.run("here's my email a@b.co")
    assert not result.steps[0].ok and not (tmp_path / "leads.jsonl").exists()


def test_step_budget_stops_a_looping_model():
    loop = [Turn(tool_calls=[ToolCall(f"c{i}", "get_contact_options", {})]) for i in range(10)]
    agent, _ = make(loop, max_steps=3)
    result = agent.run("loop forever")
    assert result.stopped == "max_steps" and len(result.steps) == 3


def test_history_carries_across_turns():
    agent, client = make([Turn(content="Hi!"), Turn(content="Still here.")])
    agent.run("first")
    agent.run("second")
    roles = [m["role"] for m in client.requests[1]]
    assert roles == ["system", "user", "assistant", "user"]
