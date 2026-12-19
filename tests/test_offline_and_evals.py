import importlib.util
from pathlib import Path

from agent import build_agent

ROOT = Path(__file__).resolve().parent.parent


def test_offline_agent_answers_with_a_source():
    result = build_agent(offline=True).run("Do you connect our CRM and accounting tools?")
    assert result.tools_called == ["search_services"]
    assert "Source: https://advantageaisolutions.pro/services#pipeline-orchestration" in result.answer


def test_eval_harness_passes_offline(tmp_path, monkeypatch):
    monkeypatch.setenv("LEADS_FILE", str(tmp_path / "leads.jsonl"))
    spec = importlib.util.spec_from_file_location("run_evals", ROOT / "evals" / "run_evals.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main(["--min-pass", "1.0"]) == 0


def test_multi_turn_case_counts_tool_calls_from_every_turn(tmp_path, monkeypatch):
    from agent.core import Agent
    from agent.llm import ScriptedClient, ToolCall, Turn
    from agent.tools import SYSTEM_PROMPT, TOOLS
    import agent as agent_pkg

    monkeypatch.setenv("LEADS_FILE", str(tmp_path / "leads.jsonl"))
    script = [
        Turn(tool_calls=[ToolCall("a", "qualify_lead", {"need": "training", "timeline": "exploring"})]),
        Turn(content="Happy to follow up once you're ready."),
        Turn(tool_calls=[ToolCall("b", "save_lead", {"email": "kim@example.com", "need": "training",
                                                     "timeline": "exploring", "consent_to_contact": True})]),
        Turn(content="Saved. The team will follow up."),
    ]
    monkeypatch.setattr(agent_pkg, "build_agent", lambda **kw: Agent(ScriptedClient(list(script)), TOOLS, SYSTEM_PROMPT))
    spec = importlib.util.spec_from_file_location("run_evals_mt", ROOT / "evals" / "run_evals.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "build_agent", agent_pkg.build_agent)
    cases = tmp_path / "cases.json"
    import json
    case = next(c for c in json.loads((ROOT / "evals" / "cases.json").read_text()) if c["id"] == "lead-multi-turn")
    cases.write_text(json.dumps([case]))
    assert module.main(["--live", "--cases", str(cases), "--min-pass", "1.0"]) == 0
