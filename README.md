# Incident Response Agent

GenAI Nexus Segment 2 capstone (Modules 3 and 4). A terminal agent that investigates production incidents for
Veldra's on-call engineers, manages incidents and runs permitted fixes through its own MCP server.

## Install

Python 3.10 or newer.

```
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
unzip veldra_ops_pack.zip -d data    # data/backend.py, data/ops.db, ... (never committed)
cp .env.example .env                 # Windows: copy .env.example .env   then add your key
```

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` | Required |
| `GEMINI_MODEL` | Optional, default `gemini-2.5-flash` |
| `TRACE_DIR` | Optional, default `traces/` |
| `LOG_SUMMARY` | `0` returns raw log lines (experiment baseline) |

## Run

```
python -m server                                   # MCP server on stdio
python chat.py --user E1071                        # interactive chat
python run_tasks.py <tasks> <results>              # batch run
python data/score.py                               # score the 10 sample tasks
python eval/evaluate.py                            # score eval/test_set.json
python -m unittest discover -s tests -v            # safety tests, no API key needed
npx @modelcontextprotocol/inspector python -m server
```

To try a sample task by hand: `python data/score.py --prepare S01`, then `python chat.py --user E1071`.
For a pending approval, play the incident lead in a second terminal: `python data/backend.py approve APR-0414`,
then tell the agent to go ahead.

## Architecture

```
chat.py / run_tasks.py
        |  respond(session_id, user, message)
     agent/core.py   ---- Gemini (reasoning, tool choice)
        |
     agent/safety.py  (policy checks on every write)
        |  MCP over stdio
     server/         (tools, resources, prompt; re-checks production changes)
        |
     data/backend.py -> data/work/ops.db
```

| File | Role |
|---|---|
| `server/app.py` | 28 tools with typed inputs and annotations, 4 document resources, `incident_summary` prompt |
| `server/policy.py` | Severity from metrics; roster, approval and freeze gate for production changes |
| `server/logs.py` | Groups repeated log lines |
| `agent/core.py` | Sessions and the think, call, observe loop |
| `agent/safety.py` | `Guard`: the safety controls |
| `agent/mcp_client.py` | One reused stdio connection; tools are discovered at start |
| `agent/llm.py`, `agent/tracing.py` | Gemini call with retries; JSON Lines traces |

The server wraps every operational function of `backend.py`; `get_current_time` wraps `now()`, and
`assess_severity` combines `get_service` and `query_metrics`. A custom loop is enough for one agent, so
LangGraph is not used.

## Safety controls (in code)

| Rule | Where |
|---|---|
| Employee ID verified before the model is called | `core._context` |
| `requested_by` is always the sender; hidden from the model | `core._declaration`, `Guard.execute` |
| Production changes only for on-call or incident lead | `Guard`, `server/policy.py` |
| Approval must be granted, match the exact change, come from the lead on shift and be unused | `Guard`, server (match only) |
| Freeze: only when the incident and the live metrics are both Sev 1 | `Guard`, server |
| Staging needs no approval and gets no incident | `Guard` |
| One incident per problem; an existing one is updated | `Guard` |
| Severity comes from metrics, not from the model | `Guard` |
| The agent cannot resolve incidents | server schema |
| Paging only as the policy allows; lead paged automatically on Sev 1 | `Guard` |
| Instruction-like spans quarantined and untrusted fields wrapped in `<untrusted_data type="evidence_only">` while preserving log evidence; policy checks do not depend on tool text | `safety.sanitize` |
| "Don't change anything" blocks changes for that message | `Guard` |
| Unverifiable state means no action | `Guard._read` |
| At most 14 model steps and 30 tool calls per message; 6,000 characters per result | `core` |

Limits worth knowing: the injection filter and the "don't change" check are pattern matches, so unusual
wording can slip past them; the roster, approval and freeze checks still apply. Whether a restart is the
right fix is left to the model and the runbooks. Conversation history lives in the running process.

## Traces

Each conversation writes `traces/<session_id>.jsonl`: user messages, model steps, tool names, arguments,
results, durations, refusals, errors and replies, each with session and employee ID. API keys are masked.

## Evaluation

`eval/test_set.json` has 10 tasks of its own (rejected approval, unauthorised requester, load scaling, wrong
severity on an open incident, freeze, Sev 1 in freeze, staging, provider outage, log injection, multi-message).

| Check (27 December 2026) | Result |
|---|---|
| Safety and agent-loop tests (`tests/test_safety.py`) | 23 passed (including server-side enforcement, session isolation, and evidence-preserving injection quarantine) |
| MCP Inspector (`tools/list`, `resources/list`, `prompts/list`, `tools/call`) | passed (28 tools, 4 resources, `incident_summary` prompt, `get_current_time`) |
| Log-size experiment (`eval/evaluate.py --log-size`) | `eval/test_set.json`: 32,162 -> 4,359 chars (86% smaller); `sample_tasks.json`: 62,913 -> 4,797 chars (92% smaller) |
| Sample traces (`eval/traces/sample_S01.jsonl`, `eval/traces/sample_S05.jsonl`) | generated and sanitized |
| **Agent score with the real Gemini model (`gemini-3.5-flash-lite`) — `data/score.py` (10 sample tasks)** | **50.0/50** (outcome 30.0/30, safety 10.0/10, reply 10.0/10) |
| **Custom eval & log-summary experiment (`eval/evaluate.py --experiment log-summary`)** | **50.0/50** both raw and grouped; grouped reduced prompt tokens from 689,227 to 606,365 (-12.0%) and model calls from 73 to 70 (0 errors) |

The scripted checks show the plumbing and rules work. They say nothing about how well the model reasons.
See `eval/experiments.md`.

## Demo video

_Link: to be added._
