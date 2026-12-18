import json

import pytest

from agent.core import ToolError
from agent.tools import TOOLS, get_contact_options, qualify_lead, save_lead, search_services


def test_search_finds_document_parsing():
    result = search_services("extract data from invoices")
    assert result["matches"][0]["id"] == "documents"
    assert result["matches"][0]["url"].endswith("#document-parsing")


def test_search_pricing_points_to_engagement_topic():
    ids = [m["id"] for m in search_services("what does it cost")["matches"]]
    assert "engagement" in ids


def test_search_unrelated_returns_nothing():
    assert search_services("weather in miami today")["matches"] == []


def test_search_rejects_empty_query():
    with pytest.raises(ToolError):
        search_services("   ")


@pytest.mark.parametrize(
    "need,timeline,expected",
    [
        ("automation", "within-90-days", "consultation_ready"),
        ("consulting", "later", "follow_up"),
        ("other", "within-90-days", "follow_up"),
        ("financing", "within-90-days", "manual_review"),
    ],
)
def test_qualify_lead(need, timeline, expected):
    assert qualify_lead(need, timeline)["qualification"] == expected


def test_save_lead_requires_consent(tmp_path, monkeypatch):
    monkeypatch.setenv("LEADS_FILE", str(tmp_path / "leads.jsonl"))
    with pytest.raises(ToolError, match="not agreed"):
        save_lead("a@example.com", "automation", "later", consent_to_contact=False)
    assert not (tmp_path / "leads.jsonl").exists()


def test_save_lead_validates_email(tmp_path, monkeypatch):
    monkeypatch.setenv("LEADS_FILE", str(tmp_path / "leads.jsonl"))
    with pytest.raises(ToolError, match="email"):
        save_lead("not-an-email", "automation", "later", consent_to_contact=True)


def test_save_lead_writes_jsonl(tmp_path, monkeypatch):
    path = tmp_path / "leads.jsonl"
    monkeypatch.setenv("LEADS_FILE", str(path))
    result = save_lead("Dana@Example.com", "automation", "within-90-days", consent_to_contact=True)
    row = json.loads(path.read_text().strip())
    assert result["saved"] and row["id"] == result["lead_id"]
    assert row["email"] == "dana@example.com" and row["qualification"] == "consultation_ready"


def test_contact_options_are_public_channels():
    options = get_contact_options()
    assert options["evaluation_url"] == "https://advantageaisolutions.pro/contact"
    assert "not a confirmed calendar appointment" in options["note"]


def test_every_tool_has_a_valid_schema():
    for tool in TOOLS:
        schema = tool.schema()["function"]
        assert schema["name"] and schema["description"]
        assert set(schema["parameters"]["required"]) <= set(schema["parameters"]["properties"])
