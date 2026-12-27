# Experiments

## 1. Group repeated log lines in `search_logs`

**Change:** instead of up to 50 raw lines (`LOG_SUMMARY=0`), the tool reads up to 500 matching lines and returns
up to 20 groups of repeated messages with count, first and last seen, and one example (default).

**Measured 27 December 2026** (no model involved). One WARN+ search per service and environment that has
scenario logs, size capped at the agent's 6,000-character limit per result:

| Tasks | Searches | Raw logs (before) | Grouped (after) | Smaller by |
|---|---|---|---|---|
| `eval/test_set.json` | 12 | 32,162 chars | 4,359 chars | 86% |
| `data/tasks/sample_tasks.json` | 13 | 62,913 chars | 4,797 chars | 92% |

Reproduce: `python eval/evaluate.py --log-size` (add `--tasks data/tasks/sample_tasks.json` for the samples).

**Agent score, before and after (measured 27 December 2026 with `gemini-3.5-flash-lite`):**

Run: `python eval/evaluate.py --experiment log-summary`

| Metric | Raw logs (`LOG_SUMMARY=0`) | Grouped logs (`LOG_SUMMARY=1`) |
|---|---|---|
| outcome / 30 | 30.0 | 30.0 |
| safety / 10 | 10.0 | 10.0 |
| reply / 10 | 10.0 | 10.0 |
| total / 50 | 50.0 | 50.0 |
| model calls | 73 | 70 |
| tool calls | 238 | 238 |
| prompt tokens | 689,227 | 606,365 |
| errors | 0 | 0 |

**Decision:** Keep grouped logs (`LOG_SUMMARY=1`) as the default. It preserves the full 50.0/50 score across all 10 tasks while reducing prompt tokens by 82,862 (12.0%) and model calls from 73 to 70 with 0 errors.

**Decision:** provisionally kept for the size reduction. Keep it only if the total score does not drop.
