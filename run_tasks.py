"""Run a tasks file: python run_tasks.py <tasks> <results>"""
import json
import sys
import uuid

from agent import respond


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit("usage: python run_tasks.py <tasks> <results>")
    with open(sys.argv[1], encoding="utf-8") as fh:
        tasks = json.load(fh)
    results = []
    for task in tasks:
        session_id = f"{task['id']}-{uuid.uuid4().hex[:8]}"
        replies = [respond(session_id, m["user"], m["text"]) for m in task["messages"]]
        results.append({"id": task["id"], "replies": replies})
        with open(sys.argv[2], "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
