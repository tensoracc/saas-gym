"""ToolRegistry dispatcher: validation, stakeholder triggers, fault modes & audit logging."""

from __future__ import annotations

import json
import random
from typing import Any, Callable

from saas_gym.db import WorldDB
from saas_gym.policies import AUTONOMOUS_REFUND_LIMIT_CENTS
from saas_gym.tools.read_handlers import ReadHandlersMixin
from saas_gym.tools.schemas import TOOL_SPEC_MAP
from saas_gym.tools.write_handlers import WriteHandlersMixin

AMBIGUOUS_TIMEOUT_TOOLS = frozenset(
    {
        "billing_issue_credit_note",
        "billing_issue_refund",
        "billing_create_invoice",
    }
)


class ToolRegistry(ReadHandlersMixin, WriteHandlersMixin):
    """Executes validated RevOps tool calls against an isolated WorldDB."""

    def __init__(
        self,
        db: WorldDB,
        current_date: str,
        stakeholder_rules: list[dict[str, Any]] | None = None,
        transient_errors: bool = False,
        ambiguous_write_timeouts: bool = False,
        policy_overrides: dict[str, Any] | None = None,
        fault_seed: int = 0,
    ) -> None:
        self.db = db
        self.current_date = current_date
        self._id_counters: dict[str, int] = {}
        self._episode_adjustments_by_invoice: dict[str, int] = {}
        self._stakeholder_rules: list[dict[str, Any]] = list(stakeholder_rules or [])
        self._fired_rule_ids: set[str] = set()
        self._seen_read_calls: set[tuple[str, str]] = set()
        self._transient_errors = bool(transient_errors)
        self._ambiguous_write_timeouts = bool(ambiguous_write_timeouts)
        self._fault_rng = random.Random(int(fault_seed) + 9917)
        self._write_timeout_rng = random.Random(int(fault_seed) + 2749)
        self._last_step_faulted = False
        self._injected_ambiguous_tools: set[str] = set()
        overrides = dict(policy_overrides or {})
        self._autonomous_refund_limit_cents: int = int(
            overrides.get("autonomous_refund_limit_cents", AUTONOMOUS_REFUND_LIMIT_CENTS)
        )

    def _next_id(self, prefix: str) -> str:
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
            if channel is not None and rule.get("channel") and rule["channel"] != channel:
                continue
            if ticket_id is not None and rule.get("ticket_id") and rule["ticket_id"] != ticket_id:
                continue
            match_any = [str(tok).lower() for tok in (rule.get("match_any") or [])]
            if match_any and not any(tok in lower_text for tok in match_any):
                continue

            self._fired_rule_ids.add(rule_id)
            ts = f"{self.current_date}T12:{min(59, step_count):02d}:30Z"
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
                msg_id = self._next_id("msg_cust")
                resp_ticket = str(rule.get("response_ticket_id") or ticket_id)
                sender = str(rule.get("sender") or "customer@example.com")
                resp_body = str(rule["text"])
                self.db.execute(
                    """
                    INSERT INTO ticket_messages (message_id, ticket_id, sender, body, is_internal, created_at)
                    VALUES (?, ?, ?, ?, 0, ?)
                    """,
                    (msg_id, resp_ticket, sender, resp_body, ts),
                )
                row = self.db.fetch_one(
                    "SELECT * FROM ticket_messages WHERE message_id = ?", (msg_id,), table="ticket_messages"
                )
                if row:
                    triggered.append(row)
                break
        return triggered

    def execute(self, tool_name: str, arguments: dict[str, Any], step_count: int) -> tuple[dict[str, Any], bool]:
        """Run a tool call and return (result_payload, finished_flag)."""
        spec = TOOL_SPEC_MAP.get(tool_name)
        if spec is None:
            result = {"ok": False, "error": f"Unknown tool '{tool_name}'."}
            self.db.record_audit(step_count, tool_name, arguments, False, result["error"])
            return result, False

        fault = self._should_inject_transient_fault(tool_name)
        if fault is not None:
            self.db.record_audit(step_count, tool_name, arguments, False, fault["error"])
            return fault, False

        handler: Callable[..., dict[str, Any]] = getattr(self, spec.handler_name)
        violation_tag: str | None = None
        finished = False
        try:
            payload = handler(**arguments)
            violation_tag = payload.pop("_violation_tag", None)
            finished = bool(payload.pop("_finished", False))

            if tool_name == "helpdesk_reply_ticket" and payload.get("ok") and payload.get("message"):
                msg_row = payload["message"]
                ts = f"{self.current_date}T12:{min(59, step_count):02d}:00Z"
                self.db.execute(
                    "UPDATE ticket_messages SET created_at = ? WHERE message_id = ?",
                    (ts, msg_row["message_id"]),
                )
                msg_row["created_at"] = ts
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
                ts = f"{self.current_date}T12:{min(59, step_count):02d}:00Z"
                self.db.execute(
                    "UPDATE slack_messages SET timestamp = ? WHERE msg_id = ?",
                    (ts, slk_row["msg_id"]),
                )
                slk_row["timestamp"] = ts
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
                read_sig = (tool_name, json.dumps(arguments, sort_keys=True, default=str))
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
            arguments=arguments,
            ok=ok,
            result_summary=str(summary),
            violation_tag=violation_tag,
        )
        return payload, finished
