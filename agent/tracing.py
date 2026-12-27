"""Append one JSON line per event to traces/<session>.jsonl."""
import datetime as dt
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_SECRET = re.compile(r"AIza[0-9A-Za-z_-]{20,}")


class Tracer:
    def __init__(self, session_id: str) -> None:
        folder = Path(os.environ.get("TRACE_DIR") or ROOT / "traces")
        folder.mkdir(parents=True, exist_ok=True)
        self.session_id = session_id
        self.path = folder / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', session_id)}.jsonl"

    def log(self, event: str, user: str, **fields) -> None:
        record = {"time": dt.datetime.now(dt.timezone.utc).isoformat(), "session_id": self.session_id,
                  "employee_id": user, "event": event, **fields}
        line = _SECRET.sub("[secret]", json.dumps(record, ensure_ascii=False, default=str))
        key = os.environ.get("GEMINI_API_KEY")
        if key:
            line = line.replace(key, "[secret]")
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
