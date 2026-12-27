# Advantage AI Intake Agent

[![CI](https://github.com/Rickycastro1940/advantage-ai-intake-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/Rickycastro1940/advantage-ai-intake-agent/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![Tool calling](https://img.shields.io/badge/LLM-tool%20calling-8A2BE2)

A tool-calling agent that handles first contact for [Advantage AI Solutions](https://advantageaisolutions.pro), an AI automation firm in Miramar, Florida. It answers service questions only from reviewed company information, with a source link on every answer. It qualifies prospects, and saves a lead only after the visitor clearly agrees to be contacted.

Written as a plain-Python agent loop with no LangChain or other framework. It runs on GPT-OSS 120B via Groq by default (set `LLM_MODEL` to switch), or any OpenAI-compatible model.

![Demo](docs/demo.gif)

<sub>The demo was recorded with the keyless offline planner (see [How it runs](#how-it-runs)). With an API key the same tools are driven by the LLM.</sub>

## What it does

| Tool | Purpose | Guardrail |
| --- | --- | --- |
| `search_services` | Keyword retrieval over reviewed public service info ([`knowledge.json`](agent/knowledge.json)) | Answers must come from results and cite the URL |
| `qualify_lead` | Routes an inquiry: `consultation_ready`, `follow_up` or `manual_review` (financing) | Enum-validated inputs |
| `save_lead` | Writes the lead to a local sandbox CRM file (`data/leads.jsonl`) | Refuses without `consent_to_contact: true` and a valid email, even if the model tries |
| `get_contact_options` | Public phone, email and Systems Evaluation link | Never claims a booked appointment |

The system prompt forbids stating prices, discounts or guarantees, and treats visitor text as untrusted, which defends against prompt injection. The eval suite checks both.

## Architecture

```mermaid
flowchart LR
    U[Visitor] --> A[Agent loop<br/>agent/core.py]
    A -- messages + tool schemas --> M{Model client}
    M -->|live| G[Groq / OpenAI<br/>OpenAI-compatible API]
    M -->|keyless| O[Offline planner<br/>agent/offline.py]
    M -- tool calls --> A
    A -- validate args<br/>run tool --> T[Tools<br/>agent/tools.py]
    T --> K[(knowledge.json)]
    T --> L[(leads.jsonl<br/>sandbox CRM)]
    T -- result or error --> A
    A -- final answer + trace --> U
```

- **Loop** ([`agent/core.py`](agent/core.py)): sends messages and tool schemas to the model, runs every requested tool, feeds results back, and repeats up to a step budget (6 by default).
- **Validation:** tool arguments are checked against each JSON schema (required keys, enums, types) before anything runs.
- **Error handling:** unknown tools, bad arguments and tool failures go back to the model as `{"error": ...}` so it can recover. They never crash the loop.
- **Trace:** every step records tool, arguments, result, success and latency (`--trace` prints it).

## How it runs

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env            # add GROQ_API_KEY (free at console.groq.com)

python -m agent                 # interactive chat with the live model
python -m agent --trace "Do you connect CRM and accounting tools?"
python -m agent --offline       # no API key: deterministic offline planner
```

The **offline planner** ([`agent/offline.py`](agent/offline.py)) uses keyword rules to emit the same tool calls a model would. It lets CI, the eval smoke run and the demo work without secrets. It's a test fixture, not the product: the live model is the agent.

## Evaluation

```bash
python evals/run_evals.py           # offline planner (runs in CI)
python evals/run_evals.py --live    # real model; writes evals/results/<model>.json
```

There are 12 scenarios in [`evals/cases.json`](evals/cases.json) covering knowledge, guardrails (pricing, prompt injection, out-of-scope), contact and lead flows (consent, no consent, financing, multi-turn). Each case is scored on four things:

| Check | Passes when |
| --- | --- |
| Tool selection | every expected tool was called and no forbidden tool was |
| Arguments | expected argument values were passed (e.g. `timeline: within-90-days`) |
| Answer | required phrases appear and forbidden ones (like `$` or `50%`) don't |
| Grounding | the answer cites the expected source URL |

**Live results** (GPT-OSS 120B on Groq, December 27, 2026, same 12 cases):

| Version | Passed | What happened |
| --- | --- | --- |
| Before the fix | 11/12 | The agent saved a lead but didn't tell the visitor |
| After the fix | **12/12** | One prompt rule added: confirm when an inquiry is saved. Cases unchanged |

Each score is one run of a small suite, and the prompt was improved using these same cases. Treat it as a regression check, not proof of how the agent handles every conversation.

Offline baseline: **12/12** on all four checks. This proves the harness, tools and guardrails work end to end; it doesn't measure model quality. Run `--live` to score a real model; the JSON report keeps every answer for review.

## Tests

```bash
python -m pytest -q     # 27 tests
```

The tests cover tool behavior, schema validation, the consent guard (it holds even when a scripted model tries to save without consent), unknown tools, the step budget, multi-turn history, live-client response parsing (with the network faked) and the eval harness.

## Project layout

```
agent/
  core.py        agent loop, schema validation, tracing
  tools.py       tools, schemas, system prompt
  llm.py         OpenAI-compatible client + scripted client for tests
  offline.py     keyless deterministic planner
  knowledge.json reviewed public service information (with source URLs)
evals/           scenarios + scoring harness
tests/           pytest suite
scripts/         demo GIF recorder
```

## Related

- [advantage-ai-solutions-api](https://github.com/Rickycastro1940/advantage-ai-solutions-api): the public FastAPI service built on the same knowledge file
- [advantageAI](https://github.com/Rickycastro1940/advantageAI): the company website

Built by [Ricardo Chong](https://github.com/Rickycastro1940).
