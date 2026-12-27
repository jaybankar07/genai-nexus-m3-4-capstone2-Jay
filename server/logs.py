"""Condense raw log lines so that repeated messages cost the model very little."""
import re

_VARIABLE = re.compile(r"\b(?:[A-Za-z]{1,4}-)?\d[\d.-]*\b")
_RANK = {"ERROR": 0, "WARN": 1, "INFO": 2}


def summarize(lines: list[dict], max_groups: int = 20) -> dict:
    """Group lines (newest first) that differ only in numbers or IDs; errors are listed first."""
    groups: dict[tuple, dict] = {}
    for line in lines:
        key = (line["service"], line["level"], _VARIABLE.sub("#", line["message"]))
        group = groups.get(key)
        if group is None:
            groups[key] = {"service": line["service"], "level": line["level"], "count": 1,
                           "first_seen": line["ts"], "last_seen": line["ts"], "example": line["message"][:300]}
        else:
            group["count"] += 1
            group["first_seen"] = line["ts"]
    ordered = sorted(groups.values(), key=lambda g: (_RANK.get(g["level"], 3), -g["count"]))
    return {"lines_matched": len(lines), "distinct_messages": len(ordered), "groups": ordered[:max_groups]}
