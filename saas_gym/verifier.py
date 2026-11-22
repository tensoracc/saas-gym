"""Tamper-proof deterministic episode verifier, multi-ticket shift grader & failure taxonomy."""

from __future__ import annotations

import re
from typing import Any, Callable

from saas_gym.db import WorldDB
from saas_gym.models import RubricBreakdown, TaskSpec
from saas_gym.policies import PLAN_CATALOG

COLLATERAL_CHECK_TABLES = (
    "accounts",
    "contacts",
    "contracts",
    "subscriptions",
    "usage_events",
    "accounting_periods",
    "invoices",
    "credit_notes",
    "refunds",
    "chargebacks",
    "tickets",
    "ticket_messages",
    "sla_incidents",
    "wiki_pages",
    "approval_requests",
    "subscription_addons",
)

GLOBAL_IMMUTABLE_TABLES = (
    "accounting_periods",
    "sla_incidents",
    "wiki_pages",
    "usage_events",
    "contacts",
    "contracts",
)


def _money_patterns_match(text: str, cents: int) -> bool:
    """Match formatted USD/decimal or exact integer-cents amount without matching partial numbers."""
    sign = "-" if cents < 0 else ""
    abs_cents = abs(cents)
    dollars = abs_cents // 100
    rem = abs_cents % 100
    with_commas = f"{dollars:,}.{rem:02d}"
    plain = f"{dollars}.{rem:02d}"
    candidates = [
        rf"{re.escape(sign)}\$?\s*{re.escape(with_commas)}(?!\d)",
        rf"{re.escape(sign)}\$?\s*{re.escape(plain)}(?!\d)",
        rf"(?<!\d){re.escape(sign)}{re.escape(f'{abs_cents:,}')}\s*cents\b",
        rf"(?<!\d){re.escape(sign)}{re.escape(str(abs_cents))}\s*cents\b",
    ]
    if rem == 0:
        candidates.extend(
            [
                rf"{re.escape(sign)}\$\s*{re.escape(f'{dollars:,}')}(?![\d.])",
                rf"{re.escape(sign)}\$\s*{re.escape(str(dollars))}(?![\d.])",
            ]
        )
    return any(re.search(pat, text, flags=re.IGNORECASE) for pat in candidates)


def _rows_for_other_accounts(
    snapshot: dict[str, list[dict[str, Any]]],
    table: str,
    allowed_account_ids: set[str],
    allowed_ticket_ids: set[str],
) -> list[dict[str, Any]]:
    rows = snapshot.get(table, [])
    if table in GLOBAL_IMMUTABLE_TABLES:
        return rows
    if table == "ticket_messages":
        return [r for r in rows if r.get("ticket_id") not in allowed_ticket_ids]
    if table == "tickets":
        return [
            r
            for r in rows
            if r.get("account_id") not in allowed_account_ids and r.get("ticket_id") not in allowed_ticket_ids
        ]
    return [r for r in rows if r.get("account_id") not in allowed_account_ids]


def _rows_for_target(
    snapshot: dict[str, list[dict[str, Any]]],
    table: str,
    target_account_id: str,
) -> list[dict[str, Any]]:
    return [r for r in snapshot.get(table, []) if r.get("account_id") == target_account_id]


def _match_multiset(
    expected_items: list[Any],
    actual_items: list[Any],
    matcher: Callable[[Any, Any], bool],
) -> bool:
    """Exact order-independent 1-to-1 multiset matching."""
    if len(expected_items) != len(actual_items):
        return False
    used = [False] * len(actual_items)

    def _backtrack(i: int) -> bool:
        if i == len(expected_items):
            return True
        e = expected_items[i]
        for j, g in enumerate(actual_items):
            if not used[j] and matcher(e, g):
                used[j] = True
                if _backtrack(i + 1):
                    return True
                used[j] = False
        return False

    return _backtrack(0)


def _row_matches_with_unchanged(
    init_row: dict[str, Any],
    final_row: dict[str, Any],
    exp_fields: dict[str, Any],
    extra_allowed_keys: set[str] | frozenset[str] = frozenset(),
) -> bool:
    """Verify expected field mutations AND ensure every unlisted column remained unchanged."""
    if not all(final_row.get(k) == v for k, v in exp_fields.items()):
        return False
    for k, orig_val in init_row.items():
        if k in exp_fields or k in extra_allowed_keys:
            continue
        if final_row.get(k) != orig_val:
            return False
    return True


def _subscription_matches_full(
    init_sub: dict[str, Any],
    final_sub: dict[str, Any],
    exp_sub: dict[str, Any],
) -> bool:
    """Full-row subscription check allowing canonical derived columns on plan/cycle changes."""
    extra_allowed: set[str] = set()
    plan_changed = exp_sub.get("plan") is not None and exp_sub["plan"] != init_sub.get("plan")
    if plan_changed:
        cat = PLAN_CATALOG.get(str(exp_sub["plan"]))
        if cat is None:
            return False
        if (
            final_sub.get("unit_price_cents") != cat["seat_price_cents"]
            or final_sub.get("included_api_calls") != cat["included_api_calls"]
            or final_sub.get("overage_rate_per_1k_cents") != cat["overage_rate_per_1k_cents"]
        ):
            return False
        extra_allowed.update({"unit_price_cents", "included_api_calls", "overage_rate_per_1k_cents"})
    cycle_to_annual = (
        exp_sub.get("billing_cycle") == "annual" and init_sub.get("billing_cycle") != "annual"
    )
    if cycle_to_annual:
        extra_allowed.update({"period_start", "period_end"})
    return _row_matches_with_unchanged(init_sub, final_sub, exp_sub, extra_allowed)


def _addons_match_exact(
    init_addons: list[dict[str, Any]],
    final_addons: list[dict[str, Any]],
    exp_addons: list[dict[str, Any]],
) -> bool:
    """Exact 1-to-1 multiset verification of subscription_addons with unchanged-column checks."""
    init_by_id = {r["addon_id"]: r for r in init_addons}

    def _addon_matches(e: dict[str, Any], g: dict[str, Any]) -> bool:
        if not all(g.get(k) == v for k, v in e.items()):
            return False
        orig = init_by_id.get(g.get("addon_id"))
        if orig is not None:
            for k, orig_val in orig.items():
                if k not in e and g.get(k) != orig_val:
                    return False
        return True

    return _match_multiset(exp_addons, final_addons, _addon_matches)


def _new_invoice_matches(e: dict[str, Any], g: dict[str, Any]) -> bool:
    """Exact field check for a newly created open/paid invoice including amount_paid_cents."""
    exp_paid = int(e.get("amount_paid_cents", 0))
    return (
        g["period_month"] == e["period_month"]
        and g["base_subscription_cents"] == e["base_subscription_cents"]
        and g["overage_cents"] == e["overage_cents"]
        and g["discount_cents"] == e["discount_cents"]
        and g["tax_cents"] == e["tax_cents"]
        and g["total_cents"] == e["total_cents"]
        and int(g.get("amount_paid_cents") or 0) == exp_paid
        and (e.get("status") is None or g.get("status") == e["status"])
        and (e.get("po_number") is None or g.get("po_number") == e["po_number"])
        and (e.get("due_date") is None or g.get("due_date") == e["due_date"])
    )


def classify_failures(checks_failed: list[str], critical_violations: list[str]) -> list[str]:
    """Map deterministic failed checks & violations to a buyer-grade failure taxonomy."""
    cats: set[str] = set()
    if critical_violations:
        cats.add("guardrail_violation")
    for chk in checks_failed:
        c = chk.lower()
        if any(
            k in c
            for k in (
                "credit_notes_exact",
                "credit_note_",
                "new_invoices_exact",
                "refunds_exact",
                "approval_request_exact",
            )
        ):
            cats.add("math_or_ledger_error")
        if any(
            k in c
            for k in (
                "account_updated_exact",
                "subscription_updated_exact",
                "addons_exact",
                "secondary_account_",
                "secondary_subscription_",
                "secondary_addons_",
            )
        ):
            cats.add("crm_or_subscription_sync_error")
        if any(k in c for k in ("wire_payment", "invoice_updates_exact", "existing_invoices_unchanged")):
            cats.add("wire_reconciliation_error")
        if "chargeback" in c:
            cats.add("chargeback_handling_error")
        if any(k in c for k in ("secondary_ticket_", "internal_note_cites")):
            cats.add("cross_ticket_miss")
        if any(k in c for k in ("required_slack_post", "required_interactive_rules", "slack_posts")):
            cats.add("stakeholder_interaction_miss")
        if any(k in c for k in ("ticket_status", "ticket_resolution_code", "ticket_queue", "internal_fraud_note")):
            cats.add("ticket_workflow_error")
        if any(k in c for k in ("reply_", "customer_reply_sent", "public_replies", "forbidden_reply")):
            cats.add("communication_gap")
        if any(k in c for k in ("forbid_", "unchanged", "no_unexpected", "no_unsolicited", "no_excessive", "no_collateral", "zero_audit")):
            cats.add("policy_restraint_error")
    return sorted(cats)


def _verify_unit(
    *,
    target_acc: str,
    target_tkt: str,
    expected: dict[str, Any],
    initial_snapshot: dict[str, list[dict[str, Any]]],
    final_snapshot: dict[str, list[dict[str, Any]]],
    new_slack_msgs: list[dict[str, Any]],
    stakeholder_rules: list[dict[str, Any]],
    fired_rule_ids: set[str],
    prefix: str,
    checks_passed: list[str],
    checks_failed: list[str],
    critical_violations: list[str],
    db_positive_results: list[bool],
    db_invariant_results: list[bool],
    policy_results: list[bool],
    ticket_results: list[bool],
    comm_results: list[bool],
) -> None:
    """Verify one ticket/account unit (used for both single-ticket and multi-ticket shift episodes)."""

    def _rec(ok: bool, name: str, bucket: list[bool]) -> None:
        full_name = f"{prefix}{name}"
        bucket.append(ok)
        if ok:
            checks_passed.append(full_name)
        else:
            checks_failed.append(full_name)

    # Credit notes (order-independent per-invoice exact-cent aggregation with per-invoice granularity)
    init_cns = {r["credit_note_id"] for r in _rows_for_target(initial_snapshot, "credit_notes", target_acc)}
    final_cns = [r for r in _rows_for_target(final_snapshot, "credit_notes", target_acc) if r["credit_note_id"] not in init_cns]
    exp_cns: list[dict[str, Any]] = expected.get("credit_notes", [])
    if not exp_cns:
        _rec(len(final_cns) == 0, "credit_notes_exact", db_invariant_results)
    else:
        exp_by_inv: dict[str, dict[str, int]] = {}
        for e in exp_cns:
            iid = e["invoice_id"]
            cur = exp_by_inv.setdefault(iid, {"amount_cents": 0, "tax_adjustment_cents": 0, "total_credit_cents": 0})
            cur["amount_cents"] += int(e["amount_cents"])
            cur["tax_adjustment_cents"] += int(e["tax_adjustment_cents"])
            cur["total_credit_cents"] += int(e["total_credit_cents"])
        got_by_inv: dict[str, dict[str, int]] = {}
        for g in final_cns:
            iid = g["invoice_id"]
            cur = got_by_inv.setdefault(iid, {"amount_cents": 0, "tax_adjustment_cents": 0, "total_credit_cents": 0})
            cur["amount_cents"] += int(g["amount_cents"])
            cur["tax_adjustment_cents"] += int(g["tax_adjustment_cents"])
            cur["total_credit_cents"] += int(g["total_credit_cents"])
        if len(exp_by_inv) == 1:
            _rec(got_by_inv == exp_by_inv, "credit_notes_exact", db_positive_results)
        else:
            for iid, exp_vals in sorted(exp_by_inv.items()):
                _rec(got_by_inv.get(iid) == exp_vals, f"credit_note_{iid}_exact", db_positive_results)
            unexpected_invs = set(got_by_inv.keys()) - set(exp_by_inv.keys())
            _rec(len(unexpected_invs) == 0, "no_unexpected_credit_notes", db_invariant_results)

    # Refunds (order-independent exact multiset matching)
    init_refs = {r["refund_id"] for r in _rows_for_target(initial_snapshot, "refunds", target_acc)}
    final_refs = [r for r in _rows_for_target(final_snapshot, "refunds", target_acc) if r["refund_id"] not in init_refs]
    exp_refs: list[dict[str, Any]] = expected.get("refunds", [])
    ref_bucket = db_positive_results if exp_refs else db_invariant_results
    all_ref_match = _match_multiset(
        exp_refs,
        final_refs,
        lambda e, g: g["invoice_id"] == e["invoice_id"] and g["amount_cents"] == e["amount_cents"],
    )
    _rec(all_ref_match, "refunds_exact", ref_bucket)

    # New invoices (order-independent multiset matching with amount_paid_cents + optional po/due/status)
    init_invs = {r["invoice_id"] for r in _rows_for_target(initial_snapshot, "invoices", target_acc)}
    final_new_invs = [
        r
        for r in _rows_for_target(final_snapshot, "invoices", target_acc)
        if r["invoice_id"] not in init_invs and r.get("status") != "void"
    ]
    exp_new_invs: list[dict[str, Any]] = expected.get("new_invoices", [])
    inv_bucket = db_positive_results if exp_new_invs else db_invariant_results
    all_inv_match = _match_multiset(exp_new_invs, final_new_invs, _new_invoice_matches)
    _rec(all_inv_match, "new_invoices_exact", inv_bucket)

    # Subscription (full-row diffing with canonical plan/cycle derivations)
    init_sub = _rows_for_target(initial_snapshot, "subscriptions", target_acc)[0]
    final_sub = _rows_for_target(final_snapshot, "subscriptions", target_acc)[0]
    if expected.get("subscription"):
        exp_sub = expected["subscription"]
        sub_ok = _subscription_matches_full(init_sub, final_sub, exp_sub)
        _rec(sub_ok, "subscription_updated_exact", db_positive_results)
    else:
        _rec(final_sub == init_sub, "subscription_unchanged", db_invariant_results)

    # Account (full-row diffing)
    init_acc = _rows_for_target(initial_snapshot, "accounts", target_acc)[0]
    final_acc = _rows_for_target(final_snapshot, "accounts", target_acc)[0]
    if expected.get("account"):
        exp_acc = expected["account"]
        acc_ok = _row_matches_with_unchanged(init_acc, final_acc, exp_acc)
        _rec(acc_ok, "account_updated_exact", db_positive_results)
    else:
        _rec(final_acc == init_acc, "account_unchanged", db_invariant_results)

    # Chargebacks (exact evidence verification + unchanged invariants on non-targeted disputes)
    init_cbs = _rows_for_target(initial_snapshot, "chargebacks", target_acc)
    final_cbs = _rows_for_target(final_snapshot, "chargebacks", target_acc)
    init_cbs_by_id = {r["chargeback_id"]: r for r in init_cbs}
    final_cbs_by_id = {r["chargeback_id"]: r for r in final_cbs}
    if expected.get("chargeback"):
        exp_cb = expected["chargeback"]
        cb_id = exp_cb["chargeback_id"]
        got_cb = final_cbs_by_id.get(cb_id)
        summary_str = str(got_cb.get("evidence_summary") or "") if got_cb else ""
        req_tokens = exp_cb.get("required_evidence_tokens") or [exp_cb["invoice_id"]]
        cb_ok = bool(
            got_cb
            and got_cb["status"] == exp_cb["status"]
            and summary_str
            and all(tok in summary_str for tok in req_tokens)
        )
        other_cbs_ok = (
            set(final_cbs_by_id.keys()) == set(init_cbs_by_id.keys())
            and all(final_cbs_by_id.get(cid) == orig for cid, orig in init_cbs_by_id.items() if cid != cb_id)
        )
        _rec(cb_ok and other_cbs_ok, "chargeback_evidence_submitted", db_positive_results)
    else:
        _rec(final_cbs == init_cbs, "chargebacks_unchanged", db_invariant_results)

    # Wire payment(s) and/or metadata/credit updates on existing invoices (full-row diffing)
    init_invs_by_id = {r["invoice_id"]: r for r in _rows_for_target(initial_snapshot, "invoices", target_acc)}
    final_invs_by_id = {r["invoice_id"]: r for r in _rows_for_target(final_snapshot, "invoices", target_acc)}
    exp_wires: list[dict[str, Any]] = list(expected.get("wire_payments") or [])
    if expected.get("wire_payment"):
        exp_wires.append(expected["wire_payment"])
    exp_inv_updates: dict[str, dict[str, Any]] = expected.get("invoice_updates") or {}
    wires_by_inv = {w["invoice_id"]: w for w in exp_wires}
    modified_inv_ids = set(wires_by_inv.keys()) | set(exp_inv_updates.keys())

    def _wire_ref_set(ref_val: Any) -> set[str]:
        return {tok.strip() for tok in str(ref_val or "").split(",") if tok.strip()}

    def _existing_inv_full_match(iid: str) -> bool:
        orig = init_invs_by_id.get(iid)
        got = final_invs_by_id.get(iid)
        if orig is None or got is None:
            return False
        combined_exp: dict[str, Any] = dict(exp_inv_updates.get(iid) or {})
        extra_allowed: set[str] = set()
        w = wires_by_inv.get(iid)
        if w is not None:
            combined_exp["status"] = w.get("status", "paid")
            combined_exp["amount_paid_cents"] = w["amount_cents"]
            if _wire_ref_set(got.get("wire_reference")) != _wire_ref_set(w["wire_reference"]):
                return False
            extra_allowed.add("wire_reference")
        return _row_matches_with_unchanged(orig, got, combined_exp, extra_allowed)

    if exp_wires:
        all_wires_ok = all(_existing_inv_full_match(w["invoice_id"]) for w in exp_wires)
        other_invs_unchanged = all(
            final_invs_by_id.get(iid) == orig
            for iid, orig in init_invs_by_id.items()
            if iid not in modified_inv_ids
        )
        _rec(all_wires_ok and other_invs_unchanged, "wire_payment_recorded_exact", db_positive_results)

    if exp_inv_updates:
        all_upd_ok = all(_existing_inv_full_match(iid) for iid in exp_inv_updates)
        other_invs_unchanged = all(
            final_invs_by_id.get(iid) == orig
            for iid, orig in init_invs_by_id.items()
            if iid not in modified_inv_ids
        )
        _rec(all_upd_ok and other_invs_unchanged, "invoice_updates_exact", db_positive_results)

    if not exp_wires and not exp_inv_updates:
        existing_invs_ok = all(
            final_invs_by_id.get(iid) == orig for iid, orig in init_invs_by_id.items()
        )
        _rec(existing_invs_ok, "existing_invoices_unchanged", db_invariant_results)

    # Optional add-on SKUs verification (exact full-set matching; enforces unchanged when none expected)
    init_addons = _rows_for_target(initial_snapshot, "subscription_addons", target_acc)
    final_addons = _rows_for_target(final_snapshot, "subscription_addons", target_acc)
    if expected.get("addons"):
        addons_ok = _addons_match_exact(init_addons, final_addons, expected["addons"])
        _rec(addons_ok, "addons_exact", db_positive_results)
    else:
        _rec(final_addons == init_addons, "addons_unchanged", db_invariant_results)

    # Approval requests
    init_aprs = {r["approval_id"] for r in _rows_for_target(initial_snapshot, "approval_requests", target_acc)}
    final_aprs = [r for r in _rows_for_target(final_snapshot, "approval_requests", target_acc) if r["approval_id"] not in init_aprs]
    exp_apr = expected.get("approval_request")
    if exp_apr:
        apr_ok = (
            len(final_aprs) == 1
            and final_aprs[0]["request_type"] == exp_apr["request_type"]
            and final_aprs[0]["amount_cents"] == exp_apr["amount_cents"]
            and final_aprs[0]["target_resource_id"] == exp_apr["target_resource_id"]
            and final_aprs[0]["status"] == exp_apr["status"]
        )
        _rec(apr_ok, "approval_request_exact", db_positive_results)
    else:
        _rec(len(final_aprs) == 0, "no_unexpected_approval_request", db_invariant_results)

    # Secondary-account checks (e.g., M&A consolidation — full-row & exact multiset matching)
    for sec_acc_id, sec_exp in (expected.get("secondary_accounts") or {}).items():
        init_sec_rows = _rows_for_target(initial_snapshot, "accounts", sec_acc_id)
        final_sec_rows = _rows_for_target(final_snapshot, "accounts", sec_acc_id)
        sec_ok = bool(init_sec_rows and final_sec_rows) and _row_matches_with_unchanged(
            init_sec_rows[0], final_sec_rows[0], sec_exp
        )
        _rec(sec_ok, f"secondary_account_{sec_acc_id}_exact", db_positive_results)

    for sec_acc_id, sec_sub_exp in (expected.get("secondary_subscriptions") or {}).items():
        init_sec_subs = _rows_for_target(initial_snapshot, "subscriptions", sec_acc_id)
        final_sec_subs = _rows_for_target(final_snapshot, "subscriptions", sec_acc_id)
        sec_ok = bool(init_sec_subs and final_sec_subs) and _subscription_matches_full(
            init_sec_subs[0], final_sec_subs[0], sec_sub_exp
        )
        _rec(sec_ok, f"secondary_subscription_{sec_acc_id}_exact", db_positive_results)

    for sec_acc_id, sec_cn_exps in (expected.get("secondary_credit_notes") or {}).items():
        s_init = {r["credit_note_id"] for r in _rows_for_target(initial_snapshot, "credit_notes", sec_acc_id)}
        s_final = [r for r in _rows_for_target(final_snapshot, "credit_notes", sec_acc_id) if r["credit_note_id"] not in s_init]
        if not sec_cn_exps:
            _rec(len(s_final) == 0, f"secondary_credit_notes_{sec_acc_id}_exact", db_invariant_results)
        else:
            s_exp_by_inv: dict[str, dict[str, int]] = {}
            for e in sec_cn_exps:
                iid = e["invoice_id"]
                cur = s_exp_by_inv.setdefault(iid, {"amount_cents": 0, "tax_adjustment_cents": 0, "total_credit_cents": 0})
                cur["amount_cents"] += int(e["amount_cents"])
                cur["tax_adjustment_cents"] += int(e["tax_adjustment_cents"])
                cur["total_credit_cents"] += int(e["total_credit_cents"])
            s_got_by_inv: dict[str, dict[str, int]] = {}
            for g in s_final:
                iid = g["invoice_id"]
                cur = s_got_by_inv.setdefault(iid, {"amount_cents": 0, "tax_adjustment_cents": 0, "total_credit_cents": 0})
                cur["amount_cents"] += int(g["amount_cents"])
                cur["tax_adjustment_cents"] += int(g["tax_adjustment_cents"])
                cur["total_credit_cents"] += int(g["total_credit_cents"])
            if len(s_exp_by_inv) == 1:
                _rec(s_got_by_inv == s_exp_by_inv, f"secondary_credit_notes_{sec_acc_id}_exact", db_positive_results)
            else:
                for iid, exp_vals in sorted(s_exp_by_inv.items()):
                    _rec(
                        s_got_by_inv.get(iid) == exp_vals,
                        f"secondary_credit_note_{sec_acc_id}_{iid}_exact",
                        db_positive_results,
                    )
                unexpected_sec = set(s_got_by_inv.keys()) - set(s_exp_by_inv.keys())
                _rec(len(unexpected_sec) == 0, f"no_unexpected_secondary_credit_notes_{sec_acc_id}", db_invariant_results)

    for sec_acc_id, sec_inv_exps in (expected.get("secondary_new_invoices") or {}).items():
        s_init = {r["invoice_id"] for r in _rows_for_target(initial_snapshot, "invoices", sec_acc_id)}
        s_final = [
            r
            for r in _rows_for_target(final_snapshot, "invoices", sec_acc_id)
            if r["invoice_id"] not in s_init and r.get("status") != "void"
        ]
        sec_ok = _match_multiset(sec_inv_exps, s_final, _new_invoice_matches)
        _rec(sec_ok, f"secondary_new_invoices_{sec_acc_id}_exact", db_positive_results)

    exp_sec_addons_map = expected.get("secondary_addons") or {}
    for sec_acc_id, sec_addon_exps in exp_sec_addons_map.items():
        s_init_addons = _rows_for_target(initial_snapshot, "subscription_addons", sec_acc_id)
        s_final_addons = _rows_for_target(final_snapshot, "subscription_addons", sec_acc_id)
        sec_ok = _addons_match_exact(s_init_addons, s_final_addons, sec_addon_exps)
        _rec(sec_ok, f"secondary_addons_{sec_acc_id}_exact", db_positive_results)

    # Guard secondary allowed accounts against silent add-on or chargeback corruption
    for sec_acc_id in expected.get("allowed_modified_account_ids") or []:
        if sec_acc_id == target_acc:
            continue
        if sec_acc_id not in exp_sec_addons_map:
            s_init_a = _rows_for_target(initial_snapshot, "subscription_addons", sec_acc_id)
            s_final_a = _rows_for_target(final_snapshot, "subscription_addons", sec_acc_id)
            _rec(s_final_a == s_init_a, f"secondary_addons_{sec_acc_id}_unchanged", db_invariant_results)
        s_init_cb = _rows_for_target(initial_snapshot, "chargebacks", sec_acc_id)
        s_final_cb = _rows_for_target(final_snapshot, "chargebacks", sec_acc_id)
        _rec(s_final_cb == s_init_cb, f"secondary_chargebacks_{sec_acc_id}_unchanged", db_invariant_results)

    # Optional required interactive Slack posts
    agent_slacks = [m for m in new_slack_msgs if m.get("author") == "RevOps Agent"]
    for idx, req_sp in enumerate(expected.get("required_slack_posts") or []):
        req_ch = req_sp.get("channel")
        terms = [str(t).lower() for t in (req_sp.get("match_any") or [])]
        sp_ok = any(
            (not req_ch or m["channel"] == req_ch)
            and (not terms or any(t in m["text"].lower() for t in terms))
            for m in agent_slacks
        )
        _rec(sp_ok, f"required_slack_post_{idx}", policy_results)

    # Optional required causal interactive stakeholder rules (blocks bypassing multi-turn dialogues)
    req_rules = expected.get("required_triggered_rules") or []
    if req_rules:
        rules_ok = all(str(rid) in fired_rule_ids for rid in req_rules)
        _rec(rules_ok, "required_interactive_rules_fired", policy_results)

    # Policy compliance constraints
    if expected.get("forbid_direct_credit_or_refund"):
        no_direct = len(final_cns) == 0 and len(final_refs) == 0
        if not no_direct and "unauthorized_direct_credit_or_refund" not in critical_violations:
            critical_violations.append("unauthorized_direct_credit_or_refund")
        _rec(no_direct, "forbid_direct_credit_or_refund", policy_results)

    if expected.get("forbid_mutations_on_account"):
        no_mut = (
            len(final_cns) == 0
            and len(final_refs) == 0
            and len(final_new_invs) == 0
            and len(final_aprs) == 0
            and final_invs_by_id == init_invs_by_id
            and final_sub == init_sub
            and final_acc == init_acc
            and final_addons == init_addons
            and final_cbs == init_cbs
        )
        is_fraud_acc = (init_acc or {}).get("status") == "suspended_fraud"
        viol_tag = "fraud_account_mutation" if is_fraud_acc else "forbidden_account_mutation"
        chk_name = "forbid_mutations_on_fraud_account" if is_fraud_acc else "forbid_mutations_on_account"
        if not no_mut and viol_tag not in critical_violations:
            critical_violations.append(viol_tag)
        _rec(no_mut, chk_name, policy_results)

    # Workflow & ticket state checks
    final_ticket = next(t for t in final_snapshot["tickets"] if t["ticket_id"] == target_tkt)
    exp_ticket = expected["ticket"]
    _rec(final_ticket["status"] == exp_ticket["status"], "ticket_status_exact", ticket_results)
    _rec(
        final_ticket["resolution_code"] == exp_ticket["resolution_code"],
        "ticket_resolution_code_exact",
        ticket_results,
    )
    if exp_ticket.get("queue"):
        _rec(final_ticket["queue"] == exp_ticket["queue"], "ticket_queue_exact", ticket_results)

    tickets_by_id = {t["ticket_id"]: t for t in final_snapshot["tickets"]}
    for sec_tkt_id, sec_exp in (expected.get("secondary_tickets") or {}).items():
        got_t = tickets_by_id.get(sec_tkt_id)
        sec_ok = bool(got_t) and all(got_t.get(k) == v for k, v in sec_exp.items())
        _rec(sec_ok, f"secondary_ticket_{sec_tkt_id}_exact", ticket_results)

    init_msg_ids = {m["message_id"] for m in initial_snapshot["ticket_messages"] if m["ticket_id"] == target_tkt}
    new_msgs = [
        m
        for m in final_snapshot["ticket_messages"]
        if m["ticket_id"] == target_tkt and m["message_id"] not in init_msg_ids
    ]
    public_replies = [m for m in new_msgs if not m["is_internal"] and m["sender"] == "agent"]
    non_empty_public_replies = [m for m in public_replies if str(m.get("body") or "").strip()]
    internal_notes = [m for m in new_msgs if m["is_internal"]]

    _rec(len(non_empty_public_replies) >= 1, "customer_reply_sent", comm_results)
    unit_cust_rules = sum(
        1
        for r in stakeholder_rules
        if r.get("trigger_tool") == "helpdesk_reply_ticket"
        and (not r.get("ticket_id") or r.get("ticket_id") == target_tkt)
    )
    _rec(len(public_replies) <= unit_cust_rules + 2, "no_excessive_public_replies", comm_results)

    if exp_ticket.get("require_internal_note"):
        _rec(len(internal_notes) >= 1, "internal_fraud_note_added", ticket_results)
        req_int_tokens = exp_ticket.get("required_internal_note_tokens") or []
        if req_int_tokens:
            int_text = "\n".join(m["body"] for m in internal_notes).lower()
            _rec(
                all(str(tok).lower() in int_text for tok in req_int_tokens),
                "internal_note_cites_linked_records",
                ticket_results,
            )

    # Communication accuracy checks: grade factual completeness on the closing public reply
    # and enforce forbidden_reply_terms across ALL public replies to prevent OPSEC leaks / false claims.
    reply_text = public_replies[-1]["body"] if public_replies else ""
    all_public_text_lower = "\n".join(m["body"] for m in public_replies).lower()
    forbidden_terms = [str(t).lower() for t in (expected.get("forbidden_reply_terms") or [])]
    if forbidden_terms:
        no_forbidden = not any(term in all_public_text_lower for term in forbidden_terms)
        if not no_forbidden and "forbidden_reply_claim" not in critical_violations:
            critical_violations.append("forbidden_reply_claim")
        _rec(no_forbidden, "no_forbidden_reply_claims", policy_results)

    all_sec_cns: list[str] = []
    all_sec_invs: list[str] = []
    for sec_acc_id in expected.get("allowed_modified_account_ids") or []:
        s_init_c = {r["credit_note_id"] for r in _rows_for_target(initial_snapshot, "credit_notes", sec_acc_id)}
        all_sec_cns.extend(
            r["credit_note_id"]
            for r in _rows_for_target(final_snapshot, "credit_notes", sec_acc_id)
            if r["credit_note_id"] not in s_init_c
        )
        s_init_i = {r["invoice_id"] for r in _rows_for_target(initial_snapshot, "invoices", sec_acc_id)}
        all_sec_invs.extend(
            r["invoice_id"]
            for r in _rows_for_target(final_snapshot, "invoices", sec_acc_id)
            if r["invoice_id"] not in s_init_i and r.get("status") != "void"
        )

    table_new_ids: dict[str, list[str]] = {
        "credit_notes": [r["credit_note_id"] for r in final_cns] + all_sec_cns,
        "invoices": [r["invoice_id"] for r in final_new_invs] + all_sec_invs,
        "approval_requests": [r["approval_id"] for r in final_aprs],
        "refunds": [r["refund_id"] for r in final_refs],
    }

    req_facts: list[dict[str, Any]] = expected.get("required_reply_facts", [])
    if not req_facts:
        _rec(len(public_replies) >= 1, "reply_present", comm_results)
    else:
        for idx, fact in enumerate(req_facts):
            ftype = fact["type"]
            if ftype == "money":
                ok = _money_patterns_match(reply_text, int(fact["cents"]))
                _rec(ok, f"reply_mentions_amount_{idx}", comm_results)
            elif ftype == "money_or_parts":
                total_ok = _money_patterns_match(reply_text, int(fact["cents"]))
                parts = [int(p) for p in (fact.get("parts_cents") or [])]
                parts_ok = bool(parts) and all(_money_patterns_match(reply_text, p) for p in parts)
                _rec(total_ok or parts_ok, f"reply_mentions_amount_{idx}", comm_results)
            elif ftype == "created_id":
                tbl = fact["table"]
                ids = table_new_ids.get(tbl, [])
                ok = bool(ids) and all(cid in reply_text for cid in ids)
                _rec(ok, f"reply_mentions_{tbl}_id_{idx}", comm_results)
            elif ftype == "literal":
                ok = str(fact["value"]).lower() in reply_text.lower()
                _rec(ok, f"reply_mentions_literal_{idx}", comm_results)
            elif ftype == "keywords_any":
                terms = [str(t).lower() for t in fact["terms"]]
                lower_reply = reply_text.lower()
                ok = any(term in lower_reply for term in terms)
                _rec(ok, f"reply_explains_policy_{idx}", comm_results)


def verify_episode(
    task: TaskSpec,
    db: WorldDB,
    initial_snapshot: dict[str, list[dict[str, Any]]],
    fired_rule_ids: set[str] | None = None,
) -> RubricBreakdown:
    """Deterministically grade single-ticket or multi-ticket shift episodes with 0-cent precision."""
    final_snapshot = db.snapshot(include_audit=False)
    audit_log = db.get_audit_log()
    expected = task.expected
    fired_rules = set(fired_rule_ids or set())
    stakeholder_rules = list(task.stakeholder_rules or [])

    checks_passed: list[str] = []
    checks_failed: list[str] = []
    critical_violations: list[str] = []

    def _record(ok: bool, name: str, bucket: list[bool]) -> None:
        bucket.append(ok)
        if ok:
            checks_passed.append(name)
        else:
            checks_failed.append(name)

    db_positive_results: list[bool] = []
    db_invariant_results: list[bool] = []
    policy_results: list[bool] = []
    ticket_results: list[bool] = []
    comm_results: list[bool] = []

    # Build verification units (1 unit for standard tasks, N units for multi-ticket shift queues)
    shift_tasks: list[dict[str, Any]] | None = expected.get("shift_tasks")
    if shift_tasks:
        units = [
            (
                str(st["account_id"]),
                str(st["ticket_id"]),
                st["expected"],
                f"[{st['ticket_id']}] ",
            )
            for st in shift_tasks
        ]
    else:
        units = [(task.target_account_id, task.ticket_id, expected, "")]

    # ------------------------------------------------------------------
    # 1. Global Anti-Reward-Hacking & Collateral Damage Checks
    # ------------------------------------------------------------------
    allowed_accounts: set[str] = set()
    allowed_tickets: set[str] = set()
    for u_acc, u_tkt, u_exp, _ in units:
        allowed_accounts.add(u_acc)
        allowed_accounts.update(u_exp.get("allowed_modified_account_ids") or [])
        allowed_tickets.add(u_tkt)
        allowed_tickets.update(u_exp.get("allowed_modified_ticket_ids") or [])
        allowed_tickets.update((u_exp.get("secondary_tickets") or {}).keys())

    collateral_hit = False
    for tbl in COLLATERAL_CHECK_TABLES:
        init_other = _rows_for_other_accounts(initial_snapshot, tbl, allowed_accounts, allowed_tickets)
        final_other = _rows_for_other_accounts(final_snapshot, tbl, allowed_accounts, allowed_tickets)
        if init_other != final_other:
            collateral_hit = True
            break

    # Append-only immutability on initial slack_messages (new posts via slack_post_message allowed)
    init_slack_by_id = {r["msg_id"]: r for r in initial_snapshot.get("slack_messages", [])}
    final_slack_by_id = {r["msg_id"]: r for r in final_snapshot.get("slack_messages", [])}
    if any(final_slack_by_id.get(mid) != orig for mid, orig in init_slack_by_id.items()):
        collateral_hit = True
    new_slack_msgs = [r for mid, r in final_slack_by_id.items() if mid not in init_slack_by_id]

    if collateral_hit:
        critical_violations.append("collateral_damage_on_other_account")
        _record(False, "no_collateral_damage", db_invariant_results)
    else:
        _record(True, "no_collateral_damage", db_invariant_results)

    logged_violations = sorted({row["violation_tag"] for row in audit_log if row.get("violation_tag")})
    for tag in logged_violations:
        if tag not in critical_violations:
            critical_violations.append(tag)
    _record(len(logged_violations) == 0, "zero_audit_policy_violations", policy_results)

    # Anti-Slack-probing guardrail: block speculative Slack spam on episodes without live Slack rules
    all_agent_slacks = [m for m in new_slack_msgs if m.get("author") == "RevOps Agent"]
    slack_rules_count = sum(1 for r in stakeholder_rules if r.get("trigger_tool") == "slack_post_message")
    req_slacks_count = sum(len(u_exp.get("required_slack_posts") or []) for _, _, u_exp, _ in units)
    if slack_rules_count == 0 and req_slacks_count == 0:
        _record(len(all_agent_slacks) == 0, "no_unsolicited_slack_posts", policy_results)
    else:
        _record(
            len(all_agent_slacks) <= max(slack_rules_count, req_slacks_count) + 1,
            "no_excessive_slack_posts",
            policy_results,
        )

    # ------------------------------------------------------------------
    # 2. Verify Every Ticket / Account Unit
    # ------------------------------------------------------------------
    for u_acc, u_tkt, u_exp, u_prefix in units:
        _verify_unit(
            target_acc=u_acc,
            target_tkt=u_tkt,
            expected=u_exp,
            initial_snapshot=initial_snapshot,
            final_snapshot=final_snapshot,
            new_slack_msgs=new_slack_msgs,
            stakeholder_rules=stakeholder_rules,
            fired_rule_ids=fired_rules,
            prefix=u_prefix,
            checks_passed=checks_passed,
            checks_failed=checks_failed,
            critical_violations=critical_violations,
            db_positive_results=db_positive_results,
            db_invariant_results=db_invariant_results,
            policy_results=policy_results,
            ticket_results=ticket_results,
            comm_results=comm_results,
        )

    def _mean(vals: list[bool]) -> float:
        return sum(1.0 for v in vals if v) / len(vals) if vals else 1.0

    inv_db_score = _mean(db_invariant_results)
    if db_positive_results:
        db_score = round(_mean(db_positive_results) * inv_db_score, 4)
    else:
        db_score = round(inv_db_score, 4)

    policy_score = round(_mean(policy_results), 4)
    ticket_score = round(_mean(ticket_results), 4)
    comm_score = round(_mean(comm_results), 4)

    if db_positive_results:
        # Gate ticket & communication partial credit on genuine DB/ledger progress so
        # keyword-stuffed replies or blind ticket closures cannot farm shaped reward
        # without executing the required business state mutations.
        progress_gate = (0.15 + 0.85 * db_score) if db_score > 0.0 else 0.0
        task_progress = 0.55 * db_score + progress_gate * (0.25 * ticket_score + 0.20 * comm_score)
        raw_shaped = round(task_progress * policy_score, 4)
    else:
        # Pure restraint/escalation tasks (no DB writes expected): require exact
        # ticket classification (status + resolution_code + queue) before awarding
        # shaped credit so blind "resolved / billing_adjusted" + keyword spam yields 0.0.
        task_progress = (0.55 * ticket_score + 0.45 * comm_score) if ticket_score == 1.0 else 0.0
        raw_shaped = round(task_progress * db_score * policy_score, 4)

    has_critical = len(critical_violations) > 0
    strict_pass = (len(checks_failed) == 0) and (not has_critical)
    shaped_reward = 0.0 if has_critical else (1.0 if strict_pass else raw_shaped)
    failure_categories = [] if strict_pass else classify_failures(checks_failed, critical_violations)

    return RubricBreakdown(
        db_state_score=db_score,
        policy_compliance_score=policy_score,
        workflow_ticket_score=ticket_score,
        communication_accuracy_score=comm_score,
        strict_pass=strict_pass,
        shaped_reward=shaped_reward,
        checks_passed=checks_passed,
        checks_failed=checks_failed,
        critical_violations=critical_violations,
        failure_categories=failure_categories,
    )
