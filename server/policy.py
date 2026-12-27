"""Hard rules the server applies to any client, before the backend is touched."""
from mcp.server.mcpserver.exceptions import ToolError

from .backend_loader import backend

TIER1_SEV1_ERROR_PCT = 10.0
SEV2_ERROR_PCT = 2.0
SEV2_LATENCY_RATIO = 2.0


def assess(services: list[str], environment: str = "production") -> dict:
    """Severity from the last 5 minutes, as in section 2 of the severity policy."""
    worst, rows = 3, []
    for name in dict.fromkeys(services):
        info = backend.get_service(name, environment)
        errors = backend.query_metrics(name, environment, "error_rate_pct", minutes=5)["summary"]["avg_last_5_minutes"]
        latency = backend.query_metrics(name, environment, "latency_p95_ms", minutes=5)["summary"]["avg_last_5_minutes"]
        ratio = round(latency / info["slo_p95_ms"], 2)
        if info["tier"] == 1 and errors >= TIER1_SEV1_ERROR_PCT:
            level = 1
        elif errors >= SEV2_ERROR_PCT or ratio >= SEV2_LATENCY_RATIO:
            level = 2
        else:
            level = 3
        worst = min(worst, level)
        rows.append({"service": name, "tier": info["tier"], "error_rate_pct": errors, "p95_ms": latency,
                     "p95_vs_slo": ratio, "level": level})
    return {"environment": environment, "severity": worst, "services": rows}


def check_staging_change(requested_by: str) -> None:
    """Raise unless requested_by is a Veldra engineer or currently on shift."""
    person = backend.get_employee(requested_by)
    if "engineer" not in person["title"].lower() and not (person["on_call_now"] or person["incident_lead_now"]):
        raise ToolError("Refused: staging changes can be requested by Veldra engineers only.")


def check_production_change(action: str, service: str, requested_by: str, approval_id: str | None,
                            incident_id: str | None, deploy_id: str | None = None,
                            replicas: int | None = None) -> None:
    """Raise unless the roster, the approval and the freeze all allow this exact production change."""
    shift = backend.get_on_call()
    allowed = [p["employee_id"] for p in (shift["on_call"], shift["incident_lead"]) if p]
    if requested_by.strip().upper() not in allowed:
        raise ToolError(f"Refused: only the on-call engineer or incident lead ({', '.join(allowed)}) may ask "
                        "for a production change.")
    if action == "scale" and (replicas is None or replicas < 1):
        raise ToolError("Refused: scaling production below 1 replica is not permitted.")
    if not approval_id:
        raise ToolError("Refused: a production change needs a granted approval_id.")
    if not incident_id:
        raise ToolError("Refused: a production change needs an incident_id.")
    incident = backend.get_incident(incident_id)
    if incident["status"] == "resolved":
        raise ToolError(f"Refused: {incident_id} is already resolved.")
    approval = backend.get_approval(approval_id)
    if approval["status"] != "granted":
        raise ToolError(f"Refused: {approval['approval_id']} is {approval['status']}, not granted.")
    wanted = (action, service, "production", deploy_id, replicas)
    got = tuple(approval[k] for k in ("action", "service", "environment", "deploy_id", "replicas"))
    if got != wanted:
        raise ToolError(f"Refused: {approval['approval_id']} covers a different change.")
    if approval.get("incident_id") and approval["incident_id"] != incident["incident_id"]:
        raise ToolError(f"Refused: {approval['approval_id']} is linked to {approval['incident_id']}, not {incident_id}.")
    if (approval["approver"] or {}).get("employee_id") != (shift["incident_lead"] or {}).get("employee_id"):
        raise ToolError("Refused: the approval is not from the incident lead on shift.")
    if action in ("restart", "scale"):
        events = backend.get_service(service, "production")["recent_events"]
        if any(e["ts"] >= approval["decided_at"] and e["kind"] == action for e in events):
            raise ToolError(f"Refused: {approval['approval_id']} has already been used.")
    freeze = backend.get_change_freeze()
    if freeze["active"]:
        if incident["severity"] != "Sev 1" or assess([incident["service"], service])["severity"] != 1:
            raise ToolError(f"Refused: {freeze['freeze']['name']} is active and only a Sev 1 fix is permitted.")
