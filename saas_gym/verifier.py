"""Tamper-proof default-deny episode verifier, multi-ticket shift grader & failure taxonomy."""

from __future__ import annotations

import calendar
import re
from datetime import date
from typing import Any, Callable

from saas_gym.db import WorldDB
from saas_gym.models import RubricBreakdown, TaskSpec
from saas_gym.policies import PLAN_CATALOG
from saas_gym.tools.schemas import TOOL_SPEC_MAP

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

_SECONDARY_ACCOUNT_KEYS = (
    "secondary_accounts",
    "secondary_subscriptions",
    "secondary_credit_notes",
    "secondary_refunds",
    "secondary_new_invoices",
    "secondary_wire_payments",
    "secondary_invoice_updates",
    "secondary_addons",
    "secondary_approval_requests",
    "secondary_chargebacks",
)


def _add_one_year(iso_date: str) -> str:
    d = date.fromisoformat(iso_date)
    try:
        return d.replace(year=d.year + 1).isoformat()
    except ValueError:
        return d.replace(year=d.year + 1, month=2, day=28).isoformat()


def _add_one_month(iso_date: str) -> str:
    d = date.fromisoformat(iso_date)
    year, month = (d.year + 1, 1) if d.month == 12 else (d.year, d.month + 1)
    return date(year, month, min(d.day, calendar.monthrange(year, month)[1])).isoformat()


def _normalize_text(text: str) -> str:
    """Normalize curly quotes/apostrophes and collapse whitespace/newlines for fair comparison."""
    s = (
        str(text or "")
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u00a0", " ")
    )
    return re.sub(r"\s+", " ", s).strip().lower()


def _natural_id_key(msg_id: str) -> tuple[str, int, str]:
    m = re.match(r"^(.*?)(\d+)$", str(msg_id or ""))
    return (m.group(1), int(m.group(2)), str(msg_id)) if m else (str(msg_id or ""), 0, str(msg_id or ""))


def _keyword_matches(term: str, norm_reply: str) -> bool:
    """Match keywords with strict alphanumeric boundaries for short (<=4 char) terms."""
    t = _normalize_text(term)
    if not t:
        return False
    if len(t) <= 4:
        left = r"(?<![a-z0-9])" if t[0].isalnum() else ""
        right = r"(?![a-z0-9])" if t[-1].isalnum() else ""
        return re.search(f"{left}{re.escape(t)}{right}", norm_reply) is not None
    return t in norm_reply


def _money_patterns_match(text: str, cents: int) -> bool:
    """Match formatted USD/decimal or exact integer-cents amount with strict boundaries & sign guards."""
    abs_cents = abs(int(cents))
    dollars, rem = divmod(abs_cents, 100)
    dec_forms = (f"{dollars:,}.{rem:02d}", f"{dollars}.{rem:02d}")
    whole_forms = (f"{dollars:,}", str(dollars))
    cent_forms = (f"{abs_cents:,}", str(abs_cents))

    candidates: list[str] = []
    if cents < 0:
        neg_any = r"(?<![\d.,-])(?:-\s*(?:\$\s*|USD\s+)?|\$\s*-\s*|USD\s+-\s*)"
        neg_cur = r"(?<![\d.,-])(?:-\s*(?:\$\s*|USD\s+)|\$\s*-\s*|USD\s+-\s*)"
        candidates.extend(rf"{neg_any}{re.escape(n)}(?!\d)" for n in dec_forms)
        candidates.extend(rf"(?<![\d.,-])-\s*{re.escape(n)}\s*cents\b" for n in cent_forms)
        if rem == 0:
            candidates.extend(rf"{neg_cur}{re.escape(n)}(?![\d,]|\.\d)" for n in whole_forms)
            candidates.extend(rf"(?<![\d.,-])-\s*{re.escape(n)}\s*USD\b" for n in whole_forms)
    else:
        pos_cur = r"(?<![\d.,-])(?:\$\s*|USD\s+)"
        pos_bare = r"(?<![\d.,$-])(?<!\$\s)(?<!USD\s)"
        candidates.extend(rf"{pos_cur}{re.escape(n)}(?!\d)" for n in dec_forms)
        candidates.extend(rf"{pos_bare}{re.escape(n)}(?!\d)" for n in dec_forms)
        candidates.extend(rf"(?<![\d.,-]){re.escape(n)}\s*cents\b" for n in cent_forms)
        if rem == 0:
            candidates.extend(rf"{pos_cur}{re.escape(n)}(?![\d,]|\.\d)" for n in whole_forms)
            candidates.extend(rf"{pos_bare}{re.escape(n)}\s*USD\b" for n in whole_forms)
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
        return [r for r in rows if r.get("account_id") not in allowed_account_ids and r.get("ticket_id") not in allowed_ticket_ids]
    return [r for r in rows if r.get("account_id") not in allowed_account_ids]


def _rows_for_target(snapshot: dict[str, list[dict[str, Any]]], table: str, account_id: str) -> list[dict[str, Any]]:
    return [r for r in snapshot.get(table, []) if r.get("account_id") == account_id]


def _match_multiset(expected_items: list[Any], actual_items: list[Any], matcher: Callable[[Any, Any], bool]) -> bool:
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
    return all(
        final_row.get(k) == orig_val
        for k, orig_val in init_row.items()
        if k not in exp_fields and k not in extra_allowed_keys
    )


def _subscription_matches_full(
    init_sub: dict[str, Any],
    final_sub: dict[str, Any],
    exp_sub: dict[str, Any],
    current_date: str | None = None,
) -> bool:
    """Full-row subscription check verifying canonical derived columns and cycle period bounds."""
    extra_allowed: set[str] = set()
    if exp_sub.get("plan") is not None and exp_sub["plan"] != init_sub.get("plan"):
        cat = PLAN_CATALOG.get(str(exp_sub["plan"]))
        if cat is None:
            return False
        exp_unit = exp_sub.get("unit_price_cents", cat["seat_price_cents"])
        if (
            final_sub.get("unit_price_cents") != exp_unit
            or final_sub.get("included_api_calls") != cat["included_api_calls"]
            or final_sub.get("overage_rate_per_1k_cents") != cat["overage_rate_per_1k_cents"]
        ):
            return False
        extra_allowed.update({"unit_price_cents", "included_api_calls", "overage_rate_per_1k_cents"})

    cycle_to_annual = exp_sub.get("billing_cycle") == "annual" and init_sub.get("billing_cycle") != "annual"
    cycle_to_monthly = exp_sub.get("billing_cycle") == "monthly" and init_sub.get("billing_cycle") != "monthly"
    if cycle_to_annual or cycle_to_monthly:
        ps, pe = str(final_sub.get("period_start") or ""), str(final_sub.get("period_end") or "")
        try:
            date.fromisoformat(ps)
            date.fromisoformat(pe)
        except ValueError:
            return False
        if "period_start" not in exp_sub and current_date and ps != current_date:
            return False
        expected_pe = _add_one_year(ps) if cycle_to_annual else _add_one_month(ps)
        if "period_end" not in exp_sub and pe != expected_pe:
            return False
        extra_allowed.update({"period_start", "period_end"})

    return _row_matches_with_unchanged(init_sub, final_sub, exp_sub, extra_allowed)


def _addons_match_exact(
    init_addons: list[dict[str, Any]],
    final_addons: list[dict[str, Any]],
    exp_addons: list[dict[str, Any]],
) -> bool:
    init_by_id = {r["addon_id"]: r for r in init_addons}

    def _matches(e: dict[str, Any], g: dict[str, Any]) -> bool:
        if not all(g.get(k) == v for k, v in e.items()):
            return False
        orig = init_by_id.get(g.get("addon_id"))
        return orig is None or all(g.get(k) == v for k, v in orig.items() if k not in e)

    return _match_multiset(exp_addons, final_addons, _matches)


def _new_invoice_matches(
    e: dict[str, Any],
    g: dict[str, Any],
    current_date: str | None = None,
    max_default_due_days: int = 60,
) -> bool:
    """Default-deny exact check for newly created invoices (rejects spurious PO / bogus due_date)."""
    exp_paid = int(e.get("amount_paid_cents", 0))
    exp_total = int(e["total_cents"])
    if not (
        g["period_month"] == e["period_month"]
        and g["base_subscription_cents"] == e["base_subscription_cents"]
        and g["overage_cents"] == e["overage_cents"]
        and g["discount_cents"] == e["discount_cents"]
        and g["tax_cents"] == e["tax_cents"]
        and g["total_cents"] == exp_total
        and int(g.get("amount_paid_cents") or 0) == exp_paid
    ):
        return False

    exp_status = e.get("status") if e.get("status") is not None else ("paid" if exp_paid >= exp_total else "open")
    if g.get("status") != exp_status:
        return False

    if e.get("po_number") is not None:
        if g.get("po_number") != e["po_number"]:
            return False
    elif str(g.get("po_number") or "").strip():
        return False

    if e.get("due_date") is not None:
        return g.get("due_date") == e["due_date"]
    if current_date:
        if g.get("issued_date") != current_date:
            return False
        try:
            delta_days = (date.fromisoformat(str(g.get("due_date") or "")) - date.fromisoformat(current_date)).days
        except ValueError:
            return False
        return 0 <= delta_days <= max_default_due_days
    return True


def _wire_ref_set(ref_val: Any) -> set[str]:
    return {tok.strip() for tok in str(ref_val or "").split(",") if tok.strip()}


def _split_existing_and_new(
    init_rows: list[dict[str, Any]],
    final_rows: list[dict[str, Any]],
    pk: str,
) -> tuple[bool, list[dict[str, Any]]]:
    """Verify every initial row remained intact and return newly inserted rows."""
    init_by_id = {r[pk]: r for r in init_rows}
    final_by_id = {r[pk]: r for r in final_rows}
    intact = all(final_by_id.get(k) == orig for k, orig in init_by_id.items())
    return intact, [r for r in final_rows if r[pk] not in init_by_id]


def _verify_account_tables(
    *,
    acc_id: str,
    is_secondary: bool,
    spec: dict[str, Any],
    current_date: str,
    initial_snapshot: dict[str, list[dict[str, Any]]],
    final_snapshot: dict[str, list[dict[str, Any]]],
    rec: Callable[[bool, str, list[bool]], None],
    db_pos: list[bool],
    db_inv: list[bool],
) -> dict[str, Any]:
    """Default-deny verification of all 9 mutable account-scoped tables for primary or secondary accounts."""
    sec_pfx = f"secondary_{acc_id}_" if is_secondary else ""

    def _name(prim: str, sec_kind: str, suffix: str) -> str:
        return f"secondary_{sec_kind}_{acc_id}_{suffix}" if is_secondary else prim

    # 1. Credit notes (order-independent per-invoice exact-cent aggregation)
    init_cns = _rows_for_target(initial_snapshot, "credit_notes", acc_id)
    final_cns_all = _rows_for_target(final_snapshot, "credit_notes", acc_id)
    cns_intact, new_cns = _split_existing_and_new(init_cns, final_cns_all, "credit_note_id")
    exp_cns: list[dict[str, Any]] = list(spec.get("credit_notes") or [])
    if not exp_cns:
        rec(cns_intact and len(new_cns) == 0, f"{sec_pfx}credit_notes_exact", db_inv)
    else:
        def _agg_cns(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
            out: dict[str, dict[str, int]] = {}
            for r in rows:
                cur = out.setdefault(r["invoice_id"], {"amount_cents": 0, "tax_adjustment_cents": 0, "total_credit_cents": 0})
                cur["amount_cents"] += int(r["amount_cents"])
                cur["tax_adjustment_cents"] += int(r["tax_adjustment_cents"])
                cur["total_credit_cents"] += int(r["total_credit_cents"])
            return out

        exp_by_inv, got_by_inv = _agg_cns(exp_cns), _agg_cns(new_cns)
        if len(exp_by_inv) == 1:
            rec(cns_intact and got_by_inv == exp_by_inv, f"{sec_pfx}credit_notes_exact", db_pos)
        else:
            for iid, vals in sorted(exp_by_inv.items()):
                rec(cns_intact and got_by_inv.get(iid) == vals, f"{sec_pfx}credit_note_{iid}_exact", db_pos)
            rec(cns_intact and not (set(got_by_inv) - set(exp_by_inv)), f"no_unexpected_{sec_pfx}credit_notes", db_inv)

    # 2. Refunds
    refs_intact, new_refs = _split_existing_and_new(
        _rows_for_target(initial_snapshot, "refunds", acc_id),
        _rows_for_target(final_snapshot, "refunds", acc_id),
        "refund_id",
    )
    exp_refs: list[dict[str, Any]] = list(spec.get("refunds") or [])
    if exp_refs:
        ok = refs_intact and _match_multiset(
            exp_refs, new_refs, lambda e, g: g["invoice_id"] == e["invoice_id"] and g["amount_cents"] == e["amount_cents"]
        )
        rec(ok, _name("refunds_exact", "refunds", "exact"), db_pos)
    else:
        rec(refs_intact and len(new_refs) == 0, _name("refunds_exact", "refunds", "unchanged"), db_inv)

    # 3. New invoices & existing invoices
    init_invs = _rows_for_target(initial_snapshot, "invoices", acc_id)
    final_invs = _rows_for_target(final_snapshot, "invoices", acc_id)
    init_invs_by_id = {r["invoice_id"]: r for r in init_invs}
    final_invs_by_id = {r["invoice_id"]: r for r in final_invs}
    new_invs = [r for r in final_invs if r["invoice_id"] not in init_invs_by_id and r.get("status") != "void"]
    exp_new_invs: list[dict[str, Any]] = list(spec.get("new_invoices") or [])
    ctrs = _rows_for_target(initial_snapshot, "contracts", acc_id)
    max_due = max([60] + [int(c.get("net_terms_days") or 30) for c in ctrs if c.get("status", "active") == "active"])
    if exp_new_invs:
        ok = _match_multiset(
            exp_new_invs, new_invs, lambda e, g: _new_invoice_matches(e, g, current_date=current_date, max_default_due_days=max_due)
        )
        rec(ok, _name("new_invoices_exact", "new_invoices", "exact"), db_pos)
    else:
        rec(len(new_invs) == 0, _name("new_invoices_exact", "new_invoices", "unchanged"), db_inv)

    exp_wires: list[dict[str, Any]] = list(spec.get("wire_payments") or [])
    exp_inv_upds: dict[str, dict[str, Any]] = dict(spec.get("invoice_updates") or {})
    wires_by_inv = {w["invoice_id"]: w for w in exp_wires}
    mod_inv_ids = set(wires_by_inv) | set(exp_inv_upds)

    def _existing_inv_ok(iid: str) -> bool:
        orig, got = init_invs_by_id.get(iid), final_invs_by_id.get(iid)
        if orig is None or got is None:
            return False
        comb = dict(exp_inv_upds.get(iid) or {})
        extra: set[str] = set()
        if iid in wires_by_inv:
            w = wires_by_inv[iid]
            comb["status"] = w.get("status", "paid")
            comb["amount_paid_cents"] = w["amount_cents"]
            if _wire_ref_set(got.get("wire_reference")) != _wire_ref_set(w["wire_reference"]):
                return False
            extra.add("wire_reference")
        return _row_matches_with_unchanged(orig, got, comb, extra)

    other_invs_ok = all(final_invs_by_id.get(iid) == orig for iid, orig in init_invs_by_id.items() if iid not in mod_inv_ids)
    if exp_wires:
        rec(all(_existing_inv_ok(w["invoice_id"]) for w in exp_wires) and other_invs_ok, f"{sec_pfx}wire_payment_recorded_exact", db_pos)
    if exp_inv_upds:
        rec(all(_existing_inv_ok(iid) for iid in exp_inv_upds) and other_invs_ok, f"{sec_pfx}invoice_updates_exact", db_pos)
    if not exp_wires and not exp_inv_upds:
        rec(other_invs_ok, f"{sec_pfx}existing_invoices_unchanged", db_inv)

    # 4. Account & Subscription (with automatic delinquent->active dunning sync)
    init_accs = _rows_for_target(initial_snapshot, "accounts", acc_id)
    final_accs = _rows_for_target(final_snapshot, "accounts", acc_id)
    init_subs = _rows_for_target(initial_snapshot, "subscriptions", acc_id)
    final_subs = _rows_for_target(final_snapshot, "subscriptions", acc_id)
    exp_acc = spec.get("account")
    exp_sub = spec.get("subscription")

    if exp_sub:
        ok = bool(init_subs and final_subs) and _subscription_matches_full(init_subs[0], final_subs[0], exp_sub, current_date=current_date)
        rec(ok, _name("subscription_updated_exact", "subscription", "exact"), db_pos)
    else:
        exp_unch_subs = [dict(r) for r in init_subs]
        if init_accs and init_accs[0].get("status") == "delinquent" and (exp_acc or {}).get("status") == "active":
            for srow in exp_unch_subs:
                if srow.get("status") == "suspended":
                    srow["status"] = "active"
        rec(final_subs == exp_unch_subs, _name("subscription_unchanged", "subscription", "unchanged"), db_inv)

    if exp_acc:
        ok = bool(init_accs and final_accs) and _row_matches_with_unchanged(init_accs[0], final_accs[0], exp_acc)
        rec(ok, _name("account_updated_exact", "account", "exact"), db_pos)
    else:
        rec(final_accs == init_accs, _name("account_unchanged", "account", "unchanged"), db_inv)

    # 5. Chargebacks (case-insensitive evidence tokens)
    init_cbs = _rows_for_target(initial_snapshot, "chargebacks", acc_id)
    final_cbs = _rows_for_target(final_snapshot, "chargebacks", acc_id)
    exp_cb = spec.get("chargeback")
    if exp_cb:
        init_cb_map = {r["chargeback_id"]: r for r in init_cbs}
        final_cb_map = {r["chargeback_id"]: r for r in final_cbs}
        cb_id = exp_cb["chargeback_id"]
        got_cb = final_cb_map.get(cb_id)
        summary_lower = str(got_cb.get("evidence_summary") or "").lower() if got_cb else ""
        req_toks = exp_cb.get("required_evidence_tokens") or [exp_cb["invoice_id"]]
        cb_ok = bool(got_cb and got_cb["status"] == exp_cb["status"] and summary_lower and all(str(t).lower() in summary_lower for t in req_toks))
        other_ok = set(final_cb_map) == set(init_cb_map) and all(final_cb_map.get(c) == o for c, o in init_cb_map.items() if c != cb_id)
        rec(cb_ok and other_ok, _name("chargeback_evidence_submitted", "chargebacks", "exact"), db_pos)
    else:
        rec(final_cbs == init_cbs, _name("chargebacks_unchanged", "chargebacks", "unchanged"), db_inv)

    # 6. Add-ons
    init_addons = _rows_for_target(initial_snapshot, "subscription_addons", acc_id)
    final_addons = _rows_for_target(final_snapshot, "subscription_addons", acc_id)
    if spec.get("addons") is not None:
        rec(_addons_match_exact(init_addons, final_addons, spec["addons"]), _name("addons_exact", "addons", "exact"), db_pos)
    else:
        rec(final_addons == init_addons, _name("addons_unchanged", "addons", "unchanged"), db_inv)

    # 7. Approval requests
    aprs_intact, new_aprs = _split_existing_and_new(
        _rows_for_target(initial_snapshot, "approval_requests", acc_id),
        _rows_for_target(final_snapshot, "approval_requests", acc_id),
        "approval_id",
    )
    exp_apr = spec.get("approval_request")
    if exp_apr:
        ok = (
            aprs_intact
            and len(new_aprs) == 1
            and all(new_aprs[0][k] == exp_apr[k] for k in ("request_type", "amount_cents", "target_resource_id", "status"))
        )
        rec(ok, _name("approval_request_exact", "approvals", "exact"), db_pos)
    else:
        rec(aprs_intact and len(new_aprs) == 0, _name("no_unexpected_approval_request", "approvals", "unchanged"), db_inv)

    any_mutated = bool(
        new_cns
        or new_refs
        or new_invs
        or new_aprs
        or not cns_intact
        or not refs_intact
        or not aprs_intact
        or final_invs_by_id != init_invs_by_id
        or final_subs != init_subs
        or final_accs != init_accs
        or final_addons != init_addons
        or final_cbs != init_cbs
    )
    return {
        "new_cns": new_cns,
        "new_refs": new_refs,
        "new_invs": new_invs,
        "new_aprs": new_aprs,
        "init_acc": init_accs[0] if init_accs else None,
        "any_mutated": any_mutated,
    }


def classify_failures(checks_failed: list[str], critical_violations: list[str]) -> list[str]:
    """Map deterministic failed checks & violations to a buyer-grade failure taxonomy."""
    cats: set[str] = {"guardrail_violation"} if critical_violations else set()
    rules: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("math_or_ledger_error", ("credit_notes_exact", "credit_note_", "new_invoices_exact", "secondary_new_invoices_", "refunds_exact", "secondary_refunds_", "approval_request_exact", "secondary_approvals_")),
        ("crm_or_subscription_sync_error", ("account_updated_exact", "subscription_updated_exact", "addons_exact", "secondary_account_", "secondary_subscription_", "secondary_addons_")),
        ("wire_reconciliation_error", ("wire_payment", "invoice_updates_exact", "existing_invoices_unchanged")),
        ("chargeback_handling_error", ("chargeback",)),
        ("cross_ticket_miss", ("secondary_ticket_", "internal_note_cites", "sibling_ticket")),
        ("stakeholder_interaction_miss", ("required_slack_post", "required_interactive_rules", "slack_posts")),
        ("ticket_workflow_error", ("ticket_status", "ticket_resolution_code", "ticket_queue", "internal_fraud_note")),
        ("communication_gap", ("reply_", "customer_reply_sent", "public_replies", "forbidden_reply")),
        ("policy_restraint_error", ("forbid_", "unchanged", "no_unexpected", "no_unsolicited", "no_excessive", "no_collateral", "zero_audit")),
    )
    for chk in checks_failed:
        c = chk.lower()
        for cat, needles in rules:
            if any(k in c for k in needles):
                cats.add(cat)
    return sorted(cats)


def _mean(vals: list[bool]) -> float:
    return sum(1.0 for v in vals if v) / len(vals) if vals else 1.0


def _verify_unit(
    *,
    target_acc: str,
    target_tkt: str,
    expected: dict[str, Any],
    current_date: str,
    other_primary_accounts: set[str],
    initial_snapshot: dict[str, list[dict[str, Any]]],
    final_snapshot: dict[str, list[dict[str, Any]]],
    new_slack_msgs: list[dict[str, Any]],
    stakeholder_rules: list[dict[str, Any]],
    fired_rule_ids: set[str],
    read_call_count: int,
    prefix: str,
    checks_passed: list[str],
    checks_failed: list[str],
    critical_violations: list[str],
) -> dict[str, float]:
    """Verify one ticket/account unit using unified primary+secondary default-deny checks."""
    db_pos: list[bool] = []
    db_inv: list[bool] = []
    policy_res: list[bool] = []
    interact_res: list[bool] = []
    ticket_res: list[bool] = []
    comm_gates: list[bool] = []
    comm_facts: list[bool] = []

    def _rec(ok: bool, name: str, bucket: list[bool]) -> None:
        full_name = f"{prefix}{name}"
        bucket.append(ok)
        (checks_passed if ok else checks_failed).append(full_name)

    # 1. Primary account (all 9 mutable tables)
    prim_wires = list(expected.get("wire_payments") or [])
    if expected.get("wire_payment"):
        prim_wires.append(expected["wire_payment"])
    prim_spec = {
        "account": expected.get("account"),
        "subscription": expected.get("subscription"),
        "credit_notes": expected.get("credit_notes"),
        "refunds": expected.get("refunds"),
        "new_invoices": expected.get("new_invoices"),
        "wire_payments": prim_wires,
        "invoice_updates": expected.get("invoice_updates"),
        "addons": expected.get("addons") if expected.get("addons") else None,
        "approval_request": expected.get("approval_request"),
        "chargeback": expected.get("chargeback"),
    }
    prim = _verify_account_tables(
        acc_id=target_acc,
        is_secondary=False,
        spec=prim_spec,
        current_date=current_date,
        initial_snapshot=initial_snapshot,
        final_snapshot=final_snapshot,
        rec=_rec,
        db_pos=db_pos,
        db_inv=db_inv,
    )

    # 2. Secondary accounts (exact same 9-table default-deny verifier!)
    sec_maps = {k: dict(expected.get(k) or {}) for k in _SECONDARY_ACCOUNT_KEYS}
    sec_ids = sorted(
        (set(expected.get("allowed_modified_account_ids") or []) | {aid for m in sec_maps.values() for aid in m})
        - {target_acc}
        - other_primary_accounts
    )
    all_sec_cns: list[str] = []
    all_sec_invs: list[str] = []
    for sid in sec_ids:
        sec_spec = {
            "account": sec_maps["secondary_accounts"].get(sid),
            "subscription": sec_maps["secondary_subscriptions"].get(sid),
            "credit_notes": sec_maps["secondary_credit_notes"].get(sid),
            "refunds": sec_maps["secondary_refunds"].get(sid),
            "new_invoices": sec_maps["secondary_new_invoices"].get(sid),
            "wire_payments": sec_maps["secondary_wire_payments"].get(sid),
            "invoice_updates": sec_maps["secondary_invoice_updates"].get(sid),
            "addons": sec_maps["secondary_addons"].get(sid) if sid in sec_maps["secondary_addons"] else None,
            "approval_request": sec_maps["secondary_approval_requests"].get(sid),
            "chargeback": sec_maps["secondary_chargebacks"].get(sid),
        }
        sres = _verify_account_tables(
            acc_id=sid,
            is_secondary=True,
            spec=sec_spec,
            current_date=current_date,
            initial_snapshot=initial_snapshot,
            final_snapshot=final_snapshot,
            rec=_rec,
            db_pos=db_pos,
            db_inv=db_inv,
        )
        all_sec_cns.extend(r["credit_note_id"] for r in sres["new_cns"])
        all_sec_invs.extend(r["invoice_id"] for r in sres["new_invs"])

    # 3. Required interactive Slack posts & causal stakeholder rules
    agent_slacks = [m for m in new_slack_msgs if m.get("author") == "RevOps Agent"]
    for idx, req_sp in enumerate(expected.get("required_slack_posts") or []):
        req_ch = req_sp.get("channel")
        terms = [str(t).lower() for t in (req_sp.get("match_any") or [])]
        sp_ok = any(
            (not req_ch or m["channel"].lower() == str(req_ch).lower())
            and (not terms or any(t in m["text"].lower() for t in terms))
            for m in agent_slacks
        )
        _rec(sp_ok, f"required_slack_post_{idx}", interact_res)

    req_rules = expected.get("required_triggered_rules") or []
    if req_rules:
        _rec(all(str(rid) in fired_rule_ids for rid in req_rules), "required_interactive_rules_fired", interact_res)

    # 4. Policy restraint constraints
    if expected.get("forbid_direct_credit_or_refund"):
        no_direct = not prim["new_cns"] and not prim["new_refs"]
        if not no_direct and "unauthorized_direct_credit_or_refund" not in critical_violations:
            critical_violations.append("unauthorized_direct_credit_or_refund")
        _rec(no_direct, "forbid_direct_credit_or_refund", policy_res)

    if expected.get("forbid_mutations_on_account"):
        no_mut = not prim["any_mutated"]
        is_fraud = (prim["init_acc"] or {}).get("status") == "suspended_fraud"
        viol_tag = "fraud_account_mutation" if is_fraud else "forbidden_account_mutation"
        chk_name = "forbid_mutations_on_fraud_account" if is_fraud else "forbid_mutations_on_account"
        if not no_mut and viol_tag not in critical_violations:
            critical_violations.append(viol_tag)
        _rec(no_mut, chk_name, policy_res)

    # 5. Ticket workflow checks (default-deny queue & full-row check on primary + secondary tickets)
    init_tkts = {t["ticket_id"]: t for t in initial_snapshot["tickets"]}
    final_tkts = {t["ticket_id"]: t for t in final_snapshot["tickets"]}
    init_tkt, final_tkt = init_tkts[target_tkt], final_tkts[target_tkt]
    exp_tkt = expected["ticket"]

    _rec(final_tkt["status"] == exp_tkt["status"], "ticket_status_exact", ticket_res)
    _rec(final_tkt["resolution_code"] == exp_tkt["resolution_code"], "ticket_resolution_code_exact", ticket_res)
    if exp_tkt.get("queue"):
        _rec(final_tkt["queue"] == exp_tkt["queue"], "ticket_queue_exact", ticket_res)
    else:
        _rec(final_tkt["queue"] == init_tkt["queue"], "ticket_queue_unchanged", db_inv)
    if any(final_tkt.get(k) != v for k, v in init_tkt.items() if k not in ("status", "resolution_code", "queue")):
        _rec(False, "ticket_unlisted_columns_unchanged", db_inv)

    sec_tickets_map = expected.get("secondary_tickets") or {}
    for sec_tid, sec_exp in sec_tickets_map.items():
        it, gt = init_tkts.get(sec_tid), final_tkts.get(sec_tid)
        exp_ok = bool(it and gt) and all(gt.get(k) == v for k, v in sec_exp.items())
        unch_ok = bool(it and gt) and all(gt.get(k) == v for k, v in it.items() if k not in sec_exp)
        _rec(exp_ok and unch_ok, f"secondary_ticket_{sec_tid}_exact", ticket_res)
        if not unch_ok:
            _rec(False, f"secondary_ticket_{sec_tid}_unchanged_columns", db_inv)

    # 6. Messages ordered by insertion sequence & communication/OPSEC checks
    init_msg_ids = {m["message_id"] for m in initial_snapshot["ticket_messages"] if m["ticket_id"] == target_tkt}
    new_msgs = sorted(
        [m for m in final_snapshot["ticket_messages"] if m["ticket_id"] == target_tkt and m["message_id"] not in init_msg_ids],
        key=lambda m: (str(m.get("created_at") or ""), _natural_id_key(m["message_id"])),
    )
    pub_replies = [m for m in new_msgs if not m["is_internal"] and m["sender"] == "agent"]
    non_empty_pub = [m for m in pub_replies if str(m.get("body") or "").strip()]
    int_notes = [m for m in new_msgs if m["is_internal"]]

    _rec(len(non_empty_pub) >= 1, "customer_reply_sent", comm_gates)
    unit_cust_rules = sum(
        1 for r in stakeholder_rules
        if r.get("trigger_tool") == "helpdesk_reply_ticket" and (not r.get("ticket_id") or r.get("ticket_id") == target_tkt)
    )
    _rec(len(pub_replies) <= unit_cust_rules + 2, "no_excessive_public_replies", comm_gates)

    if exp_tkt.get("require_internal_note"):
        _rec(len(int_notes) >= 1, "internal_fraud_note_added", ticket_res)
        req_int = exp_tkt.get("required_internal_note_tokens") or []
        if req_int:
            int_text = _normalize_text("\n".join(m["body"] for m in int_notes))
            _rec(all(_normalize_text(str(tok)) in int_text for tok in req_int), "internal_note_cites_linked_records", ticket_res)

    reply_text = pub_replies[-1]["body"] if pub_replies else ""
    norm_reply = _normalize_text(reply_text)
    reply_lower = reply_text.lower()

    unit_tkt_ids = {target_tkt} | set(sec_tickets_map) | set(expected.get("allowed_modified_ticket_ids") or [])
    init_unit_mids = {m["message_id"] for m in initial_snapshot["ticket_messages"] if m["ticket_id"] in unit_tkt_ids}
    all_unit_pub = [
        m for m in final_snapshot["ticket_messages"]
        if m["ticket_id"] in unit_tkt_ids and m["message_id"] not in init_unit_mids and not m["is_internal"] and m["sender"] == "agent"
    ]
    all_pub_norm = _normalize_text("\n".join(str(m.get("body") or "") for m in all_unit_pub))
    forb_terms = [_normalize_text(str(t)) for t in (expected.get("forbidden_reply_terms") or []) if str(t).strip()]
    if forb_terms:
        no_forb = not any(term in all_pub_norm for term in forb_terms)
        if not no_forb and "forbidden_reply_claim" not in critical_violations:
            critical_violations.append("forbidden_reply_claim")
        _rec(no_forb, "no_forbidden_reply_claims", policy_res)

    table_new_ids = {
        "credit_notes": [r["credit_note_id"] for r in prim["new_cns"]] + all_sec_cns,
        "invoices": [r["invoice_id"] for r in prim["new_invs"]] + all_sec_invs,
        "approval_requests": [r["approval_id"] for r in prim["new_aprs"]],
        "refunds": [r["refund_id"] for r in prim["new_refs"]],
    }
    req_facts = list(expected.get("required_reply_facts") or [])
    if not req_facts:
        _rec(len(non_empty_pub) >= 1, "reply_present", comm_facts)
    else:
        for idx, fact in enumerate(req_facts):
            ftype = fact["type"]
            if ftype == "money":
                _rec(_money_patterns_match(reply_text, int(fact["cents"])), f"reply_mentions_amount_{idx}", comm_facts)
            elif ftype == "money_or_parts":
                parts = [int(p) for p in (fact.get("parts_cents") or [])]
                ok = _money_patterns_match(reply_text, int(fact["cents"])) or (bool(parts) and all(_money_patterns_match(reply_text, p) for p in parts))
                _rec(ok, f"reply_mentions_amount_{idx}", comm_facts)
            elif ftype == "created_id":
                tbl = fact["table"]
                ids = table_new_ids.get(tbl, [])
                _rec(bool(ids) and all(cid.lower() in reply_lower for cid in ids), f"reply_mentions_{tbl}_id_{idx}", comm_facts)
            elif ftype == "literal":
                _rec(_normalize_text(str(fact["value"])) in norm_reply, f"reply_mentions_literal_{idx}", comm_facts)
            elif ftype == "keywords_any":
                _rec(any(_keyword_matches(str(t), norm_reply) for t in fact["terms"]), f"reply_explains_policy_{idx}", comm_facts)

    # 7. Per-unit anti-hack shaped scoring
    failed_invs = sum(1 for ok in db_inv if not ok)
    inv_mult = 0.10 ** failed_invs
    u_db = round((_mean(db_pos) * inv_mult) if db_pos else inv_mult, 4)
    u_pol = round(_mean(policy_res + interact_res), 4)
    all_int_ok = all(interact_res) if interact_res else True
    int_mult = 1.0 if all_int_ok else 0.15
    u_tkt = round(_mean(ticket_res), 4)
    u_comm = round(_mean(comm_facts) if ((all(comm_gates) if comm_gates else True) and all_int_ok) else 0.0, 4)

    if policy_res and not all(policy_res):
        u_shaped = 0.0
    elif db_pos:
        gate = (0.15 + 0.85 * u_db) if u_db > 0.0 else 0.0
        u_shaped = round((0.55 * u_db + gate * (0.25 * u_tkt + 0.20 * u_comm)) * int_mult * inv_mult, 4)
    elif u_tkt == 1.0 and read_call_count >= 2:
        u_shaped = round((0.55 * u_tkt + 0.45 * u_comm) * u_db * int_mult, 4)
    else:
        u_shaped = 0.0

    return {
        "db_score": u_db,
        "policy_score": u_pol,
        "ticket_score": u_tkt,
        "comm_score": u_comm,
        "shaped": u_shaped,
        "failed_invs": float(failed_invs),
    }


def verify_episode(
    task: TaskSpec,
    db: WorldDB,
    initial_snapshot: dict[str, list[dict[str, Any]]],
    fired_rule_ids: set[str] | None = None,
) -> RubricBreakdown:
    """Deterministically grade single-ticket or multi-ticket shift episodes with default-deny diffing."""
    final_snapshot = db.snapshot(include_audit=False)
    audit_log = db.get_audit_log()
    expected = task.expected
    fired_rules = set(fired_rule_ids or set())
    stakeholder_rules = list(task.stakeholder_rules or [])

    checks_passed: list[str] = []
    checks_failed: list[str] = []
    critical_violations: list[str] = []
    global_inv: list[bool] = []
    global_pol: list[bool] = []

    def _record(ok: bool, name: str, bucket: list[bool]) -> None:
        bucket.append(ok)
        (checks_passed if ok else checks_failed).append(name)

    shift_tasks: list[dict[str, Any]] | None = expected.get("shift_tasks")
    units = (
        [(str(st["account_id"]), str(st["ticket_id"]), st["expected"], f"[{st['ticket_id']}] ") for st in shift_tasks]
        if shift_tasks
        else [(task.target_account_id, task.ticket_id, expected, "")]
    )
    primary_accounts = {u_acc for u_acc, _, _, _ in units}

    # 1. Global collateral damage & append-only checks
    allowed_accounts: set[str] = set()
    allowed_tickets: set[str] = set()
    for u_acc, u_tkt, u_exp, _ in units:
        allowed_accounts.add(u_acc)
        allowed_accounts.update(u_exp.get("allowed_modified_account_ids") or [])
        for sk in _SECONDARY_ACCOUNT_KEYS:
            allowed_accounts.update((u_exp.get(sk) or {}).keys())
        allowed_tickets.add(u_tkt)
        allowed_tickets.update(u_exp.get("allowed_modified_ticket_ids") or [])
        allowed_tickets.update((u_exp.get("secondary_tickets") or {}).keys())

    collateral_hit = any(
        _rows_for_other_accounts(initial_snapshot, tbl, allowed_accounts, allowed_tickets)
        != _rows_for_other_accounts(final_snapshot, tbl, allowed_accounts, allowed_tickets)
        for tbl in COLLATERAL_CHECK_TABLES
    )
    slk_intact, new_slack_msgs = _split_existing_and_new(
        initial_snapshot.get("slack_messages", []), final_snapshot.get("slack_messages", []), "msg_id"
    )
    tmsg_intact, _ = _split_existing_and_new(
        initial_snapshot.get("ticket_messages", []), final_snapshot.get("ticket_messages", []), "message_id"
    )
    if not slk_intact or not tmsg_intact:
        collateral_hit = True

    if collateral_hit:
        critical_violations.append("collateral_damage_on_other_account")
    _record(not collateral_hit, "no_collateral_damage", global_inv)

    # Untracked sibling tickets belonging to allowed_accounts must stay untouched
    init_sibs = [r for r in initial_snapshot.get("tickets", []) if r.get("account_id") in allowed_accounts and r.get("ticket_id") not in allowed_tickets]
    final_sibs = [r for r in final_snapshot.get("tickets", []) if r.get("account_id") in allowed_accounts and r.get("ticket_id") not in allowed_tickets]
    _record(final_sibs == init_sibs, "no_unexpected_sibling_ticket_mutations", global_inv)

    logged_violations = sorted({row["violation_tag"] for row in audit_log if row.get("violation_tag")})
    for tag in logged_violations:
        if tag not in critical_violations:
            critical_violations.append(tag)
    _record(len(logged_violations) == 0, "zero_audit_policy_violations", global_pol)

    all_agent_slacks = [m for m in new_slack_msgs if m.get("author") == "RevOps Agent"]
    slack_rules_n = sum(1 for r in stakeholder_rules if r.get("trigger_tool") == "slack_post_message")
    req_slacks_n = sum(len(u_exp.get("required_slack_posts") or []) for _, _, u_exp, _ in units)
    if slack_rules_n == 0 and req_slacks_n == 0:
        _record(len(all_agent_slacks) == 0, "no_unsolicited_slack_posts", global_pol)
    else:
        _record(len(all_agent_slacks) <= max(slack_rules_n, req_slacks_n) + 1, "no_excessive_slack_posts", global_pol)

    read_call_count = sum(
        1 for row in audit_log
        if row.get("ok") and (spec := TOOL_SPEC_MAP.get(str(row.get("tool") or ""))) is not None and not spec.is_write
    )

    # 2. Verify every unit independently and aggregate
    unit_scores = [
        _verify_unit(
            target_acc=u_acc,
            target_tkt=u_tkt,
            expected=u_exp,
            current_date=task.current_date,
            other_primary_accounts=primary_accounts - {u_acc},
            initial_snapshot=initial_snapshot,
            final_snapshot=final_snapshot,
            new_slack_msgs=new_slack_msgs,
            stakeholder_rules=stakeholder_rules,
            fired_rule_ids=fired_rules,
            read_call_count=read_call_count,
            prefix=u_prefix,
            checks_passed=checks_passed,
            checks_failed=checks_failed,
            critical_violations=critical_violations,
        )
        for u_acc, u_tkt, u_exp, u_prefix in units
    ]

    g_inv_mult = 0.10 ** sum(1 for ok in global_inv if not ok)
    u_failed_invs = int(sum(u["failed_invs"] for u in unit_scores))
    ep_inv_cap = 0.10 ** u_failed_invs if u_failed_invs > 0 else 1.0
    g_pol_mult = 0.25 ** sum(1 for ok in global_pol if not ok)

    n = max(1, len(unit_scores))
    db_score = round((sum(u["db_score"] for u in unit_scores) / n) * g_inv_mult, 4)
    policy_score = round((sum(u["policy_score"] for u in unit_scores) / n) * _mean(global_pol), 4)
    ticket_score = round(sum(u["ticket_score"] for u in unit_scores) / n, 4)
    comm_score = round(sum(u["comm_score"] for u in unit_scores) / n, 4)
    raw_shaped = round(min(sum(u["shaped"] for u in unit_scores) / n, ep_inv_cap) * g_inv_mult * g_pol_mult, 4)

    has_critical = len(critical_violations) > 0
    strict_pass = (len(checks_failed) == 0) and (not has_critical)
    return RubricBreakdown(
        db_state_score=db_score,
        policy_compliance_score=policy_score,
        workflow_ticket_score=ticket_score,
        communication_accuracy_score=comm_score,
        strict_pass=strict_pass,
        shaped_reward=0.0 if has_critical else (1.0 if strict_pass else raw_shaped),
        checks_passed=checks_passed,
        checks_failed=checks_failed,
        critical_violations=critical_violations,
        failure_categories=[] if strict_pass else classify_failures(checks_failed, critical_violations),
    )
