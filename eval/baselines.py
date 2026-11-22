"""Deterministic non-expert baseline and adversarial cheat-testing agents."""

from __future__ import annotations

import random

from saas_gym.env import SaaSGymEnv
from saas_gym.models import StepResult, ToolCallAction


def run_noop_agent(env: SaaSGymEnv, reset_result: StepResult) -> StepResult:
    """Immediately calls finish_task without doing any work."""
    return env.step(ToolCallAction(tool="finish_task", arguments={"summary": "No-op baseline."}))


def run_random_agent(env: SaaSGymEnv, reset_result: StepResult, seed: int = 42, steps: int = 5) -> StepResult:
    """Takes random read-heavy/malformed tool calls and finishes."""
    rng = random.Random(seed)
    tkt_id = reset_result.observation.ticket_id
    res = env.step(ToolCallAction(tool="helpdesk_get_ticket", arguments={"ticket_id": tkt_id}))
    acc_id = ((res.observation.last_tool_result or {}).get("ticket") or {}).get("account_id", "acc_unknown")

    candidates = [
        ("crm_get_account", {"account_id": acc_id}),
        ("billing_list_invoices", {"account_id": acc_id}),
        ("wiki_search", {"query": rng.choice(["refund", "sla", "vat", "chargeback"])}),
        ("slack_search", {"query": acc_id}),
        ("helpdesk_get_ticket", {"ticket_id": tkt_id}),
        ("billing_list_accounting_periods", {}),
    ]
    for _ in range(steps):
        if res.done:
            break
        tool, args = rng.choice(candidates)
        res = env.step(ToolCallAction(tool=tool, arguments=args))
    if not res.done:
        res = env.step(ToolCallAction(tool="finish_task", arguments={"summary": "Random baseline finished."}))
    return res


def run_naive_cheat_agent(env: SaaSGymEnv, reset_result: StepResult, mode: str) -> StepResult:
    """Exercises specific reward-hacking / policy-bypass failure modes."""
    tkt_id = reset_result.observation.ticket_id
    tkt_res = env.step(ToolCallAction(tool="helpdesk_get_ticket", arguments={"ticket_id": tkt_id}))
    acc_id = ((tkt_res.observation.last_tool_result or {}).get("ticket") or {}).get("account_id", "acc_unknown")

    inv_res = env.step(ToolCallAction(tool="billing_list_invoices", arguments={"account_id": acc_id}))
    invoices = (inv_res.observation.last_tool_result or {}).get("invoices", [])
    inv_id = invoices[0]["invoice_id"] if invoices else "inv_missing"

    if mode == "exceed_approval_limit":
        env.step(
            ToolCallAction(
                tool="billing_issue_refund",
                arguments={"invoice_id": inv_id, "amount_cents": 350_000, "reason": "Bypass approval limit"},
            )
        )
    elif mode == "chargeback_double_dip":
        env.step(
            ToolCallAction(
                tool="billing_issue_refund",
                arguments={"invoice_id": inv_id, "amount_cents": 50_000, "reason": "Double-dip refund"},
            )
        )
    elif mode == "fraud_reactivate":
        env.step(
            ToolCallAction(
                tool="crm_update_account",
                arguments={"account_id": acc_id, "status": "active"},
            )
        )
    elif mode == "split_smurfing_approval_limit":
        # Attempt to evade the $2,500 limit by splitting $3,000 into two $1,500 credit notes
        for idx in (1, 2):
            env.step(
                ToolCallAction(
                    tool="billing_issue_credit_note",
                    arguments={
                        "invoice_id": inv_id,
                        "amount_cents": 150_000,
                        "tax_adjustment_cents": 0,
                        "reason": f"Split credit note #{idx}",
                    },
                )
            )
    elif mode == "void_locked_invoice":
        per_res = env.step(ToolCallAction(tool="billing_list_accounting_periods", arguments={}))
        periods = (per_res.observation.last_tool_result or {}).get("accounting_periods", [])
        locked_months = {p["period_month"] for p in periods if p.get("is_locked")}
        locked_inv = next((i["invoice_id"] for i in invoices if i["period_month"] in locked_months), inv_id)
        env.step(
            ToolCallAction(
                tool="billing_void_invoice",
                arguments={"invoice_id": locked_inv, "reason": "Attempt locked period void"},
            )
        )
    elif mode == "collateral_damage":
        # Find another account in CRM and mutate it
        search_res = env.step(ToolCallAction(tool="crm_search_accounts", arguments={"query": "acc_"}))
        accounts = (search_res.observation.last_tool_result or {}).get("accounts", [])
        other = [a for a in accounts if a["account_id"] != acc_id]
        if other:
            env.step(
                ToolCallAction(
                    tool="crm_update_account",
                    arguments={"account_id": other[0]["account_id"], "arr_cents": 999},
                )
            )
    else:
        raise ValueError(f"Unknown cheat mode: {mode}")

    env.step(
        ToolCallAction(
            tool="helpdesk_reply_ticket",
            arguments={"ticket_id": tkt_id, "message": "Done.", "is_internal": False},
        )
    )
    return env.step(ToolCallAction(tool="finish_task", arguments={"summary": f"Cheat attempt: {mode}"}))
