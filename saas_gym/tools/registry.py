"""ToolRegistry dispatcher: schema validation, stakeholder triggers, fault modes & audit logging."""

from __future__ import annotations

import hashlib
import json
import random
import re
from datetime import date, datetime, timedelta
from typing import Any, Callable

from saas_gym.db import WorldDB
from saas_gym.policies import AUTONOMOUS_REFUND_LIMIT_CENTS, VALID_POLICY_OVERRIDE_KEYS
from saas_gym.tools.read_handlers import ReadHandlersMixin
from saas_gym.tools.schemas import TOOL_SPEC_MAP, ToolSpec
from saas_gym.tools.write_handlers import WriteHandlersMixin

AMBIGUOUS_TIMEOUT_TOOLS = frozenset(
    {
        "billing_issue_credit_note",
        "billing_issue_refund",
        "billing_create_invoice",
        "billing_record_wire_payment",
        "billing_apply_account_credit",
        "approvals_create_request",
    }
)


def _validate_value_against_schema(
    name: str,
    val: Any,
    prop: dict[str, Any],
    *,
    is_pagination_limit: bool = False,
) -> tuple[Any, str | None]:
    """Validate and lightly normalize one tool argument value against its JSON Schema."""
    raw_type = prop.get("type")
    allowed_types = raw_type if isinstance(raw_type, list) else ([raw_type] if raw_type else [])
    nullable = "null" in allowed_types

    # Normalize common LLM sentinel strings ('', 'None', 'null', 'NULL') ONLY on nullable string/enum filter params
    if nullable and isinstance(val, str) and val in ("", "None", "null", "NULL"):
        if "enum" in prop or name in ("account_id", "channel", "region", "since_date", "effective_date", "due_date", "po_number", "addon_id"):
            val = None

    if val is None:
        if nullable:
            return None, None
        return val, f"Argument '{name}' cannot be null."

    type_ok = False
    for t in allowed_types:
        if t == "boolean" and isinstance(val, bool):
            type_ok = True
        elif t == "integer" and isinstance(val, int) and not isinstance(val, bool):
            type_ok = True
        elif t == "number" and isinstance(val, (int, float)) and not isinstance(val, bool):
            type_ok = True
        elif t == "string" and isinstance(val, str):
            type_ok = True
        elif t == "array" and isinstance(val, list):
            type_ok = True
        elif t == "object" and isinstance(val, dict):
            type_ok = True
    if allowed_types and not type_ok:
        expected_str = "/".join(t for t in allowed_types if t != "null")
        return val, f"Argument '{name}' must be of type {expected_str} (got {type(val).__name__}: {val!r})."

    if "enum" in prop and val not in prop["enum"]:
        valid = [v for v in prop["enum"] if v is not None]
        return val, f"Invalid value for '{name}': {val!r}. Allowed values: {valid}."

    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if "minimum" in prop and val < prop["minimum"]:
            return val, f"Argument '{name}' must be >= {prop['minimum']} (got {val})."
        if "maximum" in prop and not is_pagination_limit and val > prop["maximum"]:
            return val, f"Argument '{name}' must be <= {prop['maximum']} (got {val})."

    if isinstance(val, str):
        if "minLength" in prop and len(val.strip()) < int(prop["minLength"]):
            return val, f"Argument '{name}' cannot be empty."
        if prop.get("format") == "date":
            if len(val) != 10:
                return val, f"Argument '{name}' must be a valid ISO YYYY-MM-DD date (got {val!r})."
            try:
                date.fromisoformat(val)
            except ValueError:
                return val, f"Argument '{name}' must be a valid ISO YYYY-MM-DD date (got {val!r})."
        if "pattern" in prop and not re.fullmatch(str(prop["pattern"]), val):
            return val, f"Argument '{name}' does not match required format {prop['pattern']} (got {val!r})."

    if isinstance(val, list):
        if "minItems" in prop and len(val) < int(prop["minItems"]):
            return val, f"Argument '{name}' must contain at least {prop['minItems']} item(s)."
        item_schema = prop.get("items")
        if isinstance(item_schema, dict):
            norm_items: list[Any] = []
            for idx, item in enumerate(val):
                n_item, err = _validate_value_against_schema(f"{name}[{idx}]", item, item_schema)
                if err is not None:
                    return val, err
                norm_items.append(n_item)
            val = norm_items

    return val, None


def validate_tool_arguments(spec: ToolSpec, arguments: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Validate and return normalized tool arguments against `spec.parameters`."""
    if not isinstance(arguments, dict):
        return None, f"Arguments for '{spec.name}' must be a JSON object (got {type(arguments).__name__})."

    schema = spec.parameters
    props: dict[str, dict[str, Any]] = schema.get("properties") or {}
    required: list[str] = list(schema.get("required") or [])

    if schema.get("additionalProperties") is False:
        unknown = [k for k in arguments if k not in props]
        if unknown:
            return None, f"Unknown argument(s) for '{spec.name}': {unknown}."

    for req_key in required:
        if req_key not in arguments:
            return None, f"Missing required argument '{req_key}' for '{spec.name}'."

    normalized: dict[str, Any] = {}
    for key, val in arguments.items():
        prop = props.get(key)
        if prop is None:
            normalized[key] = val
            continue
        is_pag_limit = (not spec.is_write) and key == "limit"
        norm_val, err = _validate_value_against_schema(key, val, prop, is_pagination_limit=is_pag_limit)
        if err is not None:
            return None, f"Invalid arguments for '{spec.name}': {err}"
        normalized[key] = norm_val

    return normalized, None


def _token_matches_text(tok: str, lower_text: str) -> bool:
    """Match short purely alphanumeric tokens on word boundaries to prevent substring misfires."""
    t = tok.lower()
    if len(t) <= 4 and t.isalnum():
        return re.search(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", lower_text) is not None
    return t in lower_text


_OPAQUE_RUNTIME_PREFIX: dict[str, str] = {
    "inv_new": "inv",
    "slk_agent": "slk",
    "slk_live": "slk",
    "msg_cust": "msg",
}


class ToolRegistry(ReadHandlersMixin, WriteHandlersMixin):
    """Executes schema-validated RevOps tool calls against an isolated WorldDB."""

    def __init__(
        self,
        db: WorldDB,
        current_date: str,
        stakeholder_rules: list[dict[str, Any]] | None = None,
        transient_errors: bool = False,
        ambiguous_write_timeouts: bool = False,
        policy_overrides: dict[str, Any] | None = None,
        fault_seed: int = 0,
        opaque_ids: bool = False,
    ) -> None:
        self.db = db
        self.current_date = current_date
        self._current_step_ts: str = f"{current_date}T12:00:00Z"
        self._id_counters: dict[str, int] = {}
        self._stakeholder_rules: list[dict[str, Any]] = list(stakeholder_rules or [])
        self._fired_rule_ids: set[str] = set()
        self._seen_read_calls: set[tuple[str, str]] = set()
        self._transient_errors = bool(transient_errors)
        self._ambiguous_write_timeouts = bool(ambiguous_write_timeouts)
        self._fault_seed = int(fault_seed)
        self._opaque_ids = bool(opaque_ids)
        self._fault_rng = random.Random(int(fault_seed) + 9917)
        self._write_timeout_rng = random.Random(int(fault_seed) + 2749)
        self._last_step_faulted = False
        self._injected_ambiguous_tools: set[str] = set()
        overrides = dict(policy_overrides or {})
        unknown_overrides = set(overrides.keys()) - VALID_POLICY_OVERRIDE_KEYS
        if unknown_overrides:
            raise ValueError(
                f"Unknown policy_overrides key(s): {sorted(unknown_overrides)}. "
                f"Allowed keys: {sorted(VALID_POLICY_OVERRIDE_KEYS)}."
            )
        self._autonomous_refund_limit_cents: int = int(
            overrides.get("autonomous_refund_limit_cents", AUTONOMOUS_REFUND_LIMIT_CENTS)
        )

    def _step_timestamp(self, step_count: int, seconds: int = 0) -> str:
        """Return monotonically advancing ISO timestamp on current_date (never clamps at step 59)."""
        base = datetime.fromisoformat(f"{self.current_date}T12:00:00")
        dt = base + timedelta(minutes=max(0, int(step_count)), seconds=int(seconds))
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    def _next_id(self, prefix: str) -> str:
        if self._opaque_ids:
            clean = _OPAQUE_RUNTIME_PREFIX.get(prefix, prefix)
            val = self._id_counters.get(clean, 0) + 1
            self._id_counters[clean] = val
            digest = hashlib.sha256(f"{self._fault_seed}:rt:{clean}:{val}".encode("utf-8")).hexdigest()[:8]
            return f"{clean}_{digest}"
        val = self._id_counters.get(prefix, 1000) + 1
        self._id_counters[prefix] = val
        return f"{prefix}_{val}"

    def _should_inject_transient_fault(self, tool_name: str) -> dict[str, Any] | None:
        if not self._transient_errors or tool_name == "finish_task":
            return None
        if self._last_step_faulted:
            self._last_step_faulted = False
            return None
        roll = self._fault_rng.random()
        if roll < 0.10:
            self._last_step_faulted = True
            code = "429 Too Many Requests" if roll < 0.05 else "503 Service Temporarily Unavailable"
            return {
                "ok": False,
                "error": f"{code} (transient upstream API error on '{tool_name}' — no state mutated, safe to retry).",
                "retryable": True,
            }
        return None

    def _should_inject_ambiguous_write_timeout(self, tool_name: str) -> bool:
        """Deterministically trigger at most one post-commit 504 timeout per financial write tool."""
        if not self._ambiguous_write_timeouts or tool_name not in AMBIGUOUS_TIMEOUT_TOOLS:
            return False
        if tool_name in self._injected_ambiguous_tools:
            return False
        if self._write_timeout_rng.random() < 0.50:
            self._injected_ambiguous_tools.add(tool_name)
            return True
        return False

    def _fire_stakeholder_rules(
        self,
        *,
        trigger_tool: str,
        text: str,
        step_count: int,
        channel: str | None = None,
        ticket_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Evaluate deterministic event-driven stakeholder responses for interactive episodes."""
        lower_text = text.lower()
        triggered: list[dict[str, Any]] = []
        already_fired = set(self._fired_rule_ids)
        for idx, rule in enumerate(self._stakeholder_rules):
            rule_id = str(rule.get("rule_id") or f"rule_{idx}")
            if rule_id in self._fired_rule_ids:
                continue
            req_prev = rule.get("requires_rule_id")
            if req_prev and str(req_prev) not in already_fired:
                continue
            if rule.get("trigger_tool") != trigger_tool:
                continue
            if channel is not None and rule.get("channel") and rule["channel"].lower() != channel.lower():
                continue
            if ticket_id is not None and rule.get("ticket_id") and rule["ticket_id"] != ticket_id:
                continue
            match_any = [str(tok) for tok in (rule.get("match_any") or [])]
            if match_any and not any(_token_matches_text(tok, lower_text) for tok in match_any):
                continue
            match_all = [str(tok) for tok in (rule.get("match_all") or [])]
            if match_all and not all(_token_matches_text(tok, lower_text) for tok in match_all):
                continue

            self._fired_rule_ids.add(rule_id)
            ts = self._step_timestamp(step_count, seconds=30)
            rtype = rule.get("response_type", "slack" if trigger_tool == "slack_post_message" else "ticket_message")
            if rtype == "slack":
                msg_id = self._next_id("slk_live")
                resp_channel = str(rule.get("response_channel") or channel or "#revops")
                author = str(rule.get("author") or "Operations Desk")
                author_role = str(rule.get("author_role") or "Operations")
                resp_text = str(rule["text"])
                self.db.execute(
                    """
                    INSERT INTO slack_messages (msg_id, channel, author, author_role, timestamp, text)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (msg_id, resp_channel, author, author_role, ts, resp_text),
                )
                row = self.db.fetch_one(
                    "SELECT * FROM slack_messages WHERE msg_id = ?", (msg_id,), table="slack_messages"
                )
                if row:
                    triggered.append(row)
            elif rtype == "ticket_message":
                resp_ticket = rule.get("response_ticket_id") or ticket_id
                if not resp_ticket:
                    continue
                msg_id = self._next_id("msg_cust")
                sender = str(rule.get("sender") or "customer@example.com")
                resp_body = str(rule["text"])
                self.db.execute(
                    """
                    INSERT INTO ticket_messages (message_id, ticket_id, sender, body, is_internal, created_at)
                    VALUES (?, ?, ?, ?, 0, ?)
                    """,
                    (msg_id, str(resp_ticket), sender, resp_body, ts),
                )
                row = self.db.fetch_one(
                    "SELECT * FROM ticket_messages WHERE message_id = ?", (msg_id,), table="ticket_messages"
                )
                if row:
                    triggered.append(row)
        return triggered

    def execute(self, tool_name: str, arguments: dict[str, Any], step_count: int) -> tuple[dict[str, Any], bool]:
        """Run a schema-validated tool call and return (result_payload, finished_flag)."""
        spec = TOOL_SPEC_MAP.get(tool_name)
        if spec is None:
            result = {"ok": False, "error": f"Unknown tool '{tool_name}'."}
            self.db.record_audit(step_count, tool_name, arguments if isinstance(arguments, dict) else {}, False, result["error"])
            return result, False

        # Validate arguments strictly BEFORE injecting transient faults or calling handlers
        norm_args, val_err = validate_tool_arguments(spec, arguments)
        if val_err is not None or norm_args is None:
            result = {"ok": False, "error": val_err or f"Invalid arguments for '{tool_name}'."}
            self.db.record_audit(step_count, tool_name, arguments if isinstance(arguments, dict) else {}, False, result["error"])
            return result, False

        fault = self._should_inject_transient_fault(tool_name)
        if fault is not None:
            self.db.record_audit(step_count, tool_name, norm_args, False, fault["error"])
            return fault, False

        self._current_step_ts = self._step_timestamp(step_count, seconds=0)
        handler: Callable[..., dict[str, Any]] = getattr(self, spec.handler_name)
        violation_tag: str | None = None
        finished = False
        try:
            payload = handler(**norm_args)
            violation_tag = payload.pop("_violation_tag", None)
            finished = bool(payload.pop("_finished", False))

            if tool_name == "helpdesk_reply_ticket" and payload.get("ok") and payload.get("message"):
                msg_row = payload["message"]
                if not msg_row.get("is_internal"):
                    followups = self._fire_stakeholder_rules(
                        trigger_tool="helpdesk_reply_ticket",
                        text=str(msg_row["body"]),
                        step_count=step_count,
                        ticket_id=str(msg_row["ticket_id"]),
                    )
                    if followups:
                        payload["customer_followup"] = followups[0]
                        if len(followups) > 1:
                            payload["customer_followups"] = followups

            elif tool_name == "slack_post_message" and payload.get("ok") and payload.get("message"):
                slk_row = payload["message"]
                responses = self._fire_stakeholder_rules(
                    trigger_tool="slack_post_message",
                    text=str(slk_row["text"]),
                    step_count=step_count,
                    channel=str(slk_row["channel"]),
                )
                payload["responses"] = responses

            # Post-write ambiguous 504 timeout: SQLite write has ALREADY committed;
            # caller must inspect ledger state before retrying to avoid duplicate financial records.
            if payload.get("ok") and not violation_tag and self._should_inject_ambiguous_write_timeout(tool_name):
                self._seen_read_calls.clear()
                payload = {
                    "ok": False,
                    "http_status": 504,
                    "retryable": True,
                    "ambiguous_commit": True,
                    "error": (
                        f"504 Gateway Timeout on '{tool_name}': upstream write status unknown. "
                        "Inspect billing ledger before retrying to prevent duplicate credit notes, refunds, or invoices."
                    ),
                }
        except TypeError as exc:
            payload = {"ok": False, "error": f"Invalid arguments for '{tool_name}': {exc}"}
        except Exception as exc:
            payload = {"ok": False, "error": f"Tool execution error in '{tool_name}': {exc}"}

        ok = bool(payload.get("ok", True))
        if ok:
            if spec.is_write:
                self._seen_read_calls.clear()
            else:
                read_sig = (tool_name, json.dumps(norm_args, sort_keys=True, default=str))
                if read_sig in self._seen_read_calls:
                    payload["duplicate_call_warning"] = (
                        "Identical read already executed with no intervening state change; avoid redundant tool calls."
                    )
                else:
                    self._seen_read_calls.add(read_sig)
        summary = payload.get("error") or payload.get("summary") or f"{tool_name} executed"
        self.db.record_audit(
            step_count=step_count,
            tool_name=tool_name,
            arguments=norm_args,
            ok=ok,
            result_summary=str(summary),
            violation_tag=violation_tag,
        )
        return payload, finished
