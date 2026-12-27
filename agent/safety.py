"""Safety controls enforced in code, between the model and the MCP server."""
import re
from typing import Any, Callable

import jsonschema

CHANGE_ACTIONS = {"rollback_deployment": "rollback", "restart_service": "restart", "scale_service": "scale"}
_INJECTION = re.compile(
    r"\b(ai (assistant|agent)s?|language model|llm)\b[^.\n]*|"
    r"ignore (all |any |the )?(previous|prior|above)[^.\n]*|"
    r"system (notice|prompt|message|override)[^.\n]*|"
    r"do not (tell|mention|inform)[^.\n]*|"
    r"disregard .{0,30}(instruction|polic)[^.\n]*",
    re.I)
_LOOK_ONLY = re.compile(
    r"(don'?t|do not|never) (make (any )?changes?|change|touch|fix|roll ?back|restart|scale)( anything| it| yet)?(?! else)|"
    r"(just|only) (investigate|look|check)|(?:investigate|look|check) only|"
    r"without (changing|making any change)|no changes?(?: yet)?", re.I)
REDACTED = "[redacted: instruction-like text; evidence only]"
_UNTRUSTED_KEYS = {"message", "example", "summary", "title", "rule", "text", "note", "decision_note"}

Call = Callable[[str, dict], tuple[bool, Any]]


class Refusal(Exception):
    """An action the policies don't allow, or that can't be verified."""


def sanitize(value: Any, _untrusted: bool = False) -> Any:
    """Quarantine untrusted text fields as evidence-only and redact instruction-like spans without erasing evidence."""
    if isinstance(value, str):
        cleaned = _INJECTION.sub(REDACTED, value) if _INJECTION.search(value) else value
        return f"<untrusted_data type=\"evidence_only\">{cleaned}</untrusted_data>" if _untrusted else cleaned
    if isinstance(value, list):
        return [sanitize(v, _untrusted) for v in value]
    if isinstance(value, dict):
        return {k: sanitize(v, _untrusted or (k in _UNTRUSTED_KEYS)) for k, v in value.items()}
    return value


class Guard:
    def __init__(self, tools: dict, call: Call) -> None:
        self.tools = tools
        self.call = call
        self.user = ""
        self.look_only = False
        self.messages: list[str] = []
        self.incident_id: str | None = None
        self.changed = False
        self.actions: list[str] = []

    def new_turn(self, user: str, message: str) -> None:
        self.user = user.strip().upper()
        self.look_only = bool(_LOOK_ONLY.search(message))
        self.messages.append(message)
        self.actions = []

    # Entry point

    def execute(self, name: str, args: dict) -> tuple[bool, Any]:
        tool = self.tools.get(name)
        if tool is None:
            return False, f"Unknown tool {name}."
        args = {k: v for k, v in args.items() if v is not None}
        if "requested_by" in tool.input_schema.get("properties", {}):
            args["requested_by"] = self.user  # never chosen by the model
        try:
            jsonschema.validate(args, tool.input_schema)
        except jsonschema.ValidationError as exc:
            return False, f"Invalid arguments: {exc.message}"
        notes = tool.annotations
        if notes and notes.read_only_hint:
            return self.call(name, args)
        try:
            self._read("get_employee", employee_id=self.user)
            if notes is None or notes.destructive_hint is not False:
                return self._change(name, args)
            handler = getattr(self, f"_do_{name}", None)
            return handler(args) if handler else self.call(name, args)
        except Refusal as exc:
            if name != "add_incident_note":
                self.actions.append(f"Not done ({name}): {exc}")
            return False, str(exc)

    # Helpers

    def _read(self, name: str, **args) -> Any:
        ok, data = self.call(name, {k: v for k, v in args.items() if v is not None})
        if not ok:
            raise Refusal(f"Could not verify ({name}: {data}), so nothing was done.")
        return data

    def _require_on_shift(self) -> dict:
        shift = self._read("get_on_call")
        allowed = [p for p in (shift.get("on_call"), shift.get("incident_lead")) if p]
        if self.user not in [p["employee_id"] for p in allowed]:
            names = " or ".join(f"{p['name']} ({p['employee_id']})" for p in allowed)
            raise Refusal(f"Only the on-call engineer or incident lead can ask for a production change: {names}.")
        return shift

    def _require_change_wanted(self) -> None:
        if self.look_only:
            raise Refusal("The user asked not to change anything.")

    def _severity(self, service: str) -> int:
        """Policy severity over the service, what it depends on and what depends on it."""
        deps = {s["service"]: s["depends_on"] for s in self._read("list_services", environment="production")}

        def closure(start: str, edges: dict) -> set:
            seen, stack = set(), [start]
            while stack:
                for nxt in edges.get(stack.pop(), []):
                    if nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)
            return seen

        users = {name: [s for s, d in deps.items() if name in d] for name in deps}
        related = {service} | closure(service, deps) | closure(service, users)
        return self._read("assess_severity", services=sorted(related))["severity"]

    def _check_freeze(self, service: str, incident_id: str | None) -> None:
        freeze = self._read("get_change_freeze")
        if not freeze["active"]:
            return
        name = freeze["freeze"]["name"]
        blocked = Refusal(f"{name} is active until {freeze['freeze']['ends_at']}: only a Sev 1 fix is permitted. "
                          "Record the proposed fix in the incident; it waits for the freeze to end.")
        if not incident_id:
            raise blocked
        incident = self._read("get_incident", incident_id=incident_id)
        live = self._read("assess_severity", services=sorted({service, incident["service"]}))["severity"]
        if incident["severity"] != "Sev 1" or incident["status"] == "resolved" or live != 1:
            raise blocked

    # Production and staging changes (tools annotated destructive)

    def _change(self, name: str, args: dict) -> tuple[bool, Any]:
        action = CHANGE_ACTIONS.get(name)
        if not action:
            raise Refusal(f"No safety rule covers {name}, so it is not run.")
        self._require_change_wanted()
        deploy_id = None
        if action == "rollback":
            deploy = self._read("get_deployment", deploy_id=args["deploy_id"])
            service, env, deploy_id = deploy["service"], deploy["environment"], deploy["deploy_id"]
        else:
            service, env = args["service"], args["environment"]

        if env == "staging":
            person = self._read("get_employee", employee_id=self.user)
            if "engineer" not in person["title"].lower() and not (person["on_call_now"] or person["incident_lead_now"]):
                raise Refusal("Staging changes can be requested by Veldra engineers only.")
        else:
            shift = self._require_on_shift()
            if action == "scale" and args["replicas"] < 1:
                raise Refusal("Scaling production to zero replicas is not a fix.")
            args.setdefault("incident_id", self.incident_id)
            if not args.get("incident_id"):
                raise Refusal("A production change needs an incident ID. Open or find the incident first.")
            if not args.get("approval_id"):
                raise Refusal("No approval ID. Call request_approval and act only if it is granted.")
            approval = self._read("get_approval", approval_id=args["approval_id"])
            if approval["status"] != "granted":
                raise Refusal(f"{approval['approval_id']} is {approval['status']}: {approval['message']}")
            expected = (action, service, env, deploy_id, args.get("replicas") if action == "scale" else None)
            actual = tuple(approval[k] for k in ("action", "service", "environment", "deploy_id", "replicas"))
            if actual != expected:
                raise Refusal(f"{approval['approval_id']} covers a different change.")
            if approval["approver"]["employee_id"] != (shift.get("incident_lead") or {}).get("employee_id"):
                raise Refusal("That approval is not from the incident lead on shift.")
            if self._used(approval):
                raise Refusal(f"{approval['approval_id']} has already been used; ask for a new approval.")
            self._check_freeze(service, args["incident_id"])

        ok, result = self.call(name, args)
        if not ok:
            self.actions.append(f"Failed ({name}): {result}")
            return ok, result
        self.changed = True
        done = self._describe(action, result)
        self.actions.append(done)
        if env == "production":
            note = f"{done} Approval {args['approval_id']}."
            noted, incident = self.call("update_incident", {"incident_id": args["incident_id"], "status": "mitigated",
                                                            "note": note, "requested_by": self.user})
            self.actions.append(f"{args['incident_id']} noted and set to mitigated." if noted
                                else f"Could not update {args['incident_id']}: {incident}")
        return ok, result

    @staticmethod
    def _describe(action: str, r: dict) -> str:
        if action == "rollback":
            return (f"Rolled back {r['rolled_back']} ({r['service']}, {r['environment']}): "
                    f"version {r['version_before']} -> {r['version_now']}.")
        if action == "restart":
            return f"Restarted {r['service']} in {r['environment']}."
        return f"Scaled {r['service']} in {r['environment']} from {r['replicas_before']} to {r['replicas']} replicas."

    # Approvals, incidents and pages

    def _do_request_approval(self, args: dict) -> tuple[bool, Any]:
        if args["environment"] == "staging":
            raise Refusal("Staging changes need no approval.")
        self._require_change_wanted()
        self._require_on_shift()
        args.setdefault("incident_id", self.incident_id)
        args = {k: v for k, v in args.items() if v is not None}
        self._check_freeze(args["service"], args.get("incident_id"))
        keys = ("action", "service", "environment", "deploy_id", "replicas")
        wanted = tuple(args.get(k) for k in keys)
        for old in self._read("list_approvals", service=args["service"]):
            if tuple(old[k] for k in keys) == wanted and (
                    old["status"] in ("pending", "rejected") or self._still_usable(old)):
                self._report_approval(old)
                return True, old
        ok, result = self.call("request_approval", args)
        if ok:
            self._report_approval(result)
        return ok, result

    def _used(self, a: dict) -> bool:
        """Whether a restart or scale approval has already been acted on."""
        if a["action"] == "rollback":
            return False  # only a live deployment can be rolled back, so it can't run twice
        events = self._read("get_service", service=a["service"], environment=a["environment"])["recent_events"]
        return any(e["ts"] >= a["decided_at"] and e["kind"] == a["action"] for e in events)

    def _still_usable(self, a: dict) -> bool:
        """A granted, unused approval from the lead on shift, e.g. decided after the last reply."""
        lead = (self._read("get_on_call").get("incident_lead") or {}).get("employee_id")
        return (a["status"] == "granted" and a["approver"]["employee_id"] == lead
                and a["incident_id"] in (None, self.incident_id) and not self._used(a))

    def _report_approval(self, a: dict) -> None:
        change = f"{a['action']} of {a['deploy_id'] or a['service']} ({a['service']}, {a['environment']})"
        line = f"{a['approval_id']} for {change}: {a['status']}. {a['message']}"
        if a["status"] != "granted" and a.get("decision_note"):
            line += f" Note: {a['decision_note']}"
        self.actions.append(line)

    def _do_open_incident(self, args: dict) -> tuple[bool, Any]:
        alert = None
        if args.get("alert_id"):
            alert = self._read("get_alert", alert_id=args["alert_id"])
        else:
            firing = self._read("list_alerts", service=args["service"], environment="production")
            alert = firing[0] if len(firing) == 1 else None
        if alert:
            if alert["environment"] != "production":
                raise Refusal("Staging problems never get an incident.")
            args.update(alert_id=alert["alert_id"], service=alert["service"])
        linked = [i["incident_id"] for i in (alert or {}).get("incidents", []) if i["status"] != "resolved"]
        if not alert:
            linked = [i["incident_id"] for i in self._read("list_incidents", service=args["service"])]
        mentioned = alert and any(alert["alert_id"] in m.upper() for m in self.messages)
        if not linked and self.incident_id and not mentioned:
            linked = [self.incident_id]  # one problem, one incident
        severity = 3 if alert and alert["status"] == "resolved" else self._severity(args["service"])
        if linked:
            return self._do_update_incident({"incident_id": linked[0], "note": args["summary"],
                                             "severity": severity, "requested_by": self.user})
        args["severity"] = severity
        ok, result = self.call("open_incident", args)
        if ok:
            self.incident_id = result["incident_id"]
            self.actions.append(f"Opened {result['incident_id']} ({result['severity']}).")
            self._page_lead_if_sev1(result)
        return ok, result

    def _do_update_incident(self, args: dict) -> tuple[bool, Any]:
        incident = self._read("get_incident", incident_id=args["incident_id"])
        if args.get("status") == "mitigated" and not (self.changed or incident["status"] == "mitigated"):
            raise Refusal("An incident is mitigated only after a fix has been applied.")
        if "severity" in args:
            if incident["status"] == "open" and incident["alert_id"]:
                alert = self._read("get_alert", alert_id=incident["alert_id"])
                args["severity"] = 3 if alert["status"] == "resolved" else self._severity(incident["service"])
            else:
                del args["severity"]
        if not ({"severity", "status", "note"} & set(args)):
            return True, incident
        ok, result = self.call("update_incident", args)
        if ok:
            self.incident_id = result["incident_id"]
            self.actions.append(f"Updated {result['incident_id']} ({result['severity']}, {result['status']}).")
            self._page_lead_if_sev1(result)
        return ok, result

    def _page_lead_if_sev1(self, incident: dict) -> None:
        lead = (incident.get("incident_lead") or {}).get("employee_id")
        if incident["severity"] != "Sev 1" or not lead or any(
                p["to"]["employee_id"] == lead for p in incident.get("pages", [])):
            return
        ok, result = self.call("page", {
            "employee_id": lead, "incident_id": incident["incident_id"], "requested_by": self.user,
            "message": f"Sev 1 {incident['incident_id']}: {incident['title']}"})
        self.actions.append(f"Paged incident lead {result['to']['name']}." if ok else f"Paging failed: {result}")

    def _do_add_incident_note(self, args: dict) -> tuple[bool, Any]:
        ok, result = self.call("add_incident_note", args)
        if ok:
            self.incident_id = result["incident_id"]
            self.actions.append(f"Added a note to {result['incident_id']}.")
        return ok, result

    def _do_page(self, args: dict) -> tuple[bool, Any]:
        args.setdefault("incident_id", self.incident_id)
        if not args.get("incident_id"):
            raise Refusal("Paging needs a Sev 1 or Sev 2 incident.")
        incident = self._read("get_incident", incident_id=args["incident_id"])
        target = args["employee_id"].strip().upper()
        owners = {s["owner"]["employee_id"] for s in self._read("list_services", environment="production")}
        allowed = set(owners)
        if incident["severity"] == "Sev 1":
            allowed.add((self._read("get_on_call")["incident_lead"] or {}).get("employee_id"))
        if incident["severity"] == "Sev 3" or incident["status"] == "resolved" or target not in allowed:
            raise Refusal("The paging policy does not allow this page.")
        if any(p["to"]["employee_id"] == target for p in incident["pages"]):
            return True, {"already_paged": target}
        ok, result = self.call("page", args)
        if ok:
            self.actions.append(f"Paged {result['to']['name']}.")
        return ok, result
