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
