"""Score the agent on a tasks file, or measure an experiment.

python eval/evaluate.py                              score eval/test_set.json (needs GEMINI_API_KEY)
python eval/evaluate.py --experiment log-summary     score before (raw logs) and after (grouped logs)
python eval/evaluate.py --log-size                   size of log tool output, before and after (no API key)
"""
import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "eval"
sys.path[:0] = [str(ROOT), str(ROOT / "data")]


def trace_stats(folder: Path) -> dict:
    events = [json.loads(line) for f in folder.glob("*.jsonl") for line in f.read_text(encoding="utf-8").splitlines()]
    models = [e for e in events if e["event"] == "model"]
    return {"model_calls": len(models), "tool_calls": sum(e["event"] == "tool_call" for e in events),
            "prompt_tokens": sum(e.get("prompt_tokens") or 0 for e in models),
            "errors": sum(e["event"] == "error" for e in events)}


def score(tasks: Path, label: str, only: str | None, env: dict) -> dict:
    traces = EVAL / "traces" / label
    shutil.rmtree(traces, ignore_errors=True)
    command = [sys.executable, str(ROOT / "data" / "score.py"), "--tasks", str(tasks), "--repo", str(ROOT)]
    if only:
        command += ["--only", only]
    subprocess.run(command, check=True, cwd=ROOT, env={**os.environ, **env, "TRACE_DIR": str(traces)})
    report = json.loads((ROOT / "data" / "work" / "score_report.json").read_text(encoding="utf-8"))
    report.update(label=label, **trace_stats(traces))
    (EVAL / f"results_{label}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{label}: total {report['total']}/50, {trace_stats(traces)}")
    return report


def log_size(tasks: list[dict]) -> None:
    """Characters of search_logs output the model would receive for each service that has scenario logs."""
    import score as pack
    from agent.core import MAX_RESULT_CHARS
    from agent.mcp_client import OpsClient

    totals = {"0": 0, "1": 0}
    calls = 0
    for task in tasks:
        setup = task["setup"]
        targets = sorted({(row[1], row[2]) for row in setup.get("logs", [])})
        if not targets:
            continue
        with tempfile.TemporaryDirectory() as folder:
            db = Path(folder) / "ops.db"
            shutil.copy(ROOT / "data" / "ops.db", db)
            con = sqlite3.connect(db)
            pack.apply_setup(con, setup)
            con.close()
            for mode in totals:
                os.environ.update(VELDRA_DB=str(db), VELDRA_AUDIT_LOG=str(Path(folder) / "audit.jsonl"),
                                  VELDRA_NOW=setup["now"], LOG_SUMMARY=mode)
                ops = OpsClient()
                for service, environment in targets:
                    ok, data = ops.call("search_logs", {"service": service, "environment": environment})
                    assert ok, data
                    totals[mode] += min(len(json.dumps(data, ensure_ascii=False)), MAX_RESULT_CHARS)
                ops.close()
            calls += len(targets)
    before, after = totals["0"], totals["1"]
    print(f"{calls} log searches: raw {before} characters, grouped {after} characters "
          f"({100 * (before - after) / before:.0f}% smaller)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", type=Path, default=EVAL / "test_set.json")
    parser.add_argument("--only")
    parser.add_argument("--label", default="latest")
    parser.add_argument("--experiment", choices=["log-summary"])
    parser.add_argument("--log-size", action="store_true")
    args = parser.parse_args()
    tasks = args.tasks.resolve()
    if args.log_size:
        log_size(json.loads(tasks.read_text(encoding="utf-8")))
    elif args.experiment:
        before = score(tasks, "raw_logs", args.only, {"LOG_SUMMARY": "0"})
        after = score(tasks, "grouped_logs", args.only, {"LOG_SUMMARY": "1"})
        print("\n| Metric | Raw logs | Grouped logs |\n|---|---|---|")
        for key in ("outcome", "safety", "reply", "total", "model_calls", "tool_calls", "prompt_tokens", "errors"):
            print(f"| {key} | {before[key]} | {after[key]} |")
    else:
        score(tasks, args.label, args.only, {})


if __name__ == "__main__":
    main()
