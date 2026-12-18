"""A deterministic, keyless stand-in for the LLM.

It reads the same messages and emits the same tool calls a model would, using
keyword rules. It exists so CI, the evaluation harness smoke test and the demo
run without an API key. It is not a substitute for the model: set
``GROQ_API_KEY`` (or ``OPENAI_API_KEY``) to run the real agent.
"""
from __future__ import annotations

import json
import re
from typing import Any

from .llm import ToolCall, Turn

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
NO_CONSENT = re.compile(r"\b(don'?t|do not|no)\s+(contact|email|call|reach)", re.I)
CONSENT = re.compile(r"\b(yes|you can|ok(ay)?|sure|agree|please)\b.*\b(contact|email|call|reach|follow up)\b|"
                     r"\b(contact|email|call|reach out to) me\b", re.I)
NEED_WORDS = [
    ("financing", r"financ|loan|fund"),
    ("training", r"train"),
    ("app-development", r"\bapp\b|mobile app|application"),
    ("implementation", r"implement"),
    ("consulting", r"consult|advice|strategy"),
    ("automation", r"automat|workflow|invoice|pipeline|integrat|extract|forecast"),
]
TIMELINE_WORDS = [
    ("exploring", r"explor|just looking|research|curious"),
    ("later", r"next year|later|6 months|six months|someday"),
    ("within-90-days", r"90 days|this quarter|next month|asap|soon|right away|weeks|this month"),
]
CONTACT = re.compile(r"\b(contact|phone|call|email you|reach|book|schedule|appointment|evaluation|talk to)\b", re.I)


def _match(table: list[tuple[str, str]], text: str) -> str | None:
    return next((label for label, pattern in table if re.search(pattern, text, re.I)), None)


class OfflinePlanner:
    name = "offline-planner"

    def __init__(self) -> None:
        self._n = 0

    def _call(self, name: str, **arguments: Any) -> ToolCall:
        self._n += 1
        return ToolCall(id=f"call_{self._n}", name=name, arguments=arguments)

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Turn:
        if messages[-1]["role"] == "tool":
            return Turn(content=self._compose(messages))
        user_texts = [m["content"] for m in messages if m["role"] == "user"]
        latest, everything = user_texts[-1], " ".join(user_texts)
        email_match = EMAIL.search(everything)
        need = _match(NEED_WORDS, everything)
        timeline = _match(TIMELINE_WORDS, everything)
        consent = bool(CONSENT.search(latest)) and not NO_CONSENT.search(latest)

        calls: list[ToolCall] = []
        wants_lead = email_match or re.search(r"\b(we|i|our)\b.*\b(need|want|looking|start)\b", latest, re.I)
        if need and wants_lead and (timeline or email_match):
            timeline = timeline or "exploring"
            calls.append(self._call("qualify_lead", need=need, timeline=timeline))
            if email_match and consent:
                calls.append(self._call("save_lead", email=email_match.group(0), need=need, timeline=timeline,
                                        consent_to_contact=True, notes=latest[:200]))
        elif CONTACT.search(latest) and not re.search(r"\b(price|cost|quote|privacy|nda)\b", latest, re.I):
            calls.append(self._call("get_contact_options"))
        else:
            calls.append(self._call("search_services", query=latest))
        return Turn(tool_calls=calls)

    @staticmethod
    def _compose(messages: list[dict[str, Any]]) -> str:
        results: list[tuple[str, dict[str, Any]]] = []
        names = {}
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                for c in m["tool_calls"]:
                    names[c["id"]] = c["function"]["name"]
        last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
        for m in messages[last_user:]:
            if m["role"] == "tool":
                results.append((names.get(m["tool_call_id"], "?"), json.loads(m["content"])))

        parts: list[str] = []
        for name, result in results:
            if "error" in result:
                parts.append(f"I couldn't complete that step: {result['error']}")
            elif name == "search_services":
                if not result["matches"]:
                    parts.append("I don't have verified Advantage information that answers that. "
                                 "You can request a Systems Evaluation at https://advantageaisolutions.pro/contact.")
                for match in result["matches"]:
                    parts.append(f"{match['answer']}\nSource: {match['url']}")
            elif name == "qualify_lead":
                parts.append({
                    "consultation_ready": "Your project looks ready for a consultation.",
                    "manual_review": "Financing requests are reviewed by a person on the team.",
                    "follow_up": "The team can follow up when you're ready to start.",
                }[result["qualification"]])
            elif name == "save_lead":
                parts.append(f"I saved your inquiry (reference {result['lead_id']}). The team will reach out by email.")
            elif name == "get_contact_options":
                parts.append(f"Request a Systems Evaluation at {result['evaluation_url']}, email {result['email']} "
                             f"or call {result['phone']}. {result['response_time']} {result['note']}")
        if any(n == "qualify_lead" for n, _ in results) and not any(n == "save_lead" for n, _ in results):
            parts.append("If you'd like a follow-up, share your email and say it's OK to contact you.")
        return "\n\n".join(parts)
