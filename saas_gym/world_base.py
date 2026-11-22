"""Event-driven 6-month B2B SaaS company simulator for a realistic living background WorldDB.

Simulates cohort acquisition, monthly/annual billing cycles, seat expansions & contractions,
weekly API traffic with real overages, involuntary dunning & bank wire recoveries, historical
credit notes, refunds, won/lost chargebacks, VP Finance approvals, humanized closed support
threads, and multi-author Slack conversations—all 100% clean-room original synthetic data.
"""

from __future__ import annotations

import atexit
import json
import random
import sqlite3
import threading
import weakref
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from saas_gym.policies import (
    ADDON_CATALOG,
    ANNUAL_DEFAULT_DISCOUNT_BPS,
    PLAN_CATALOG,
    calc_arr_cents,
    calc_invoice_totals,
    calc_overage_cents,
    calc_tax_cents,
    format_cents,
    get_default_wiki_pages,
)

COUNTRY_LEGAL_SUFFIX: dict[str, str] = {
    "US": "Inc.",
    "GB": "Ltd.",
    "DE": "GmbH",
    "FR": "SAS",
    "NL": "B.V.",
    "CA": "Corp.",
}

COUNTRY_DOMAIN_TLD: dict[str, str] = {
    "US": "com",
    "GB": "co.uk",
    "DE": "de",
    "FR": "fr",
    "NL": "nl",
    "CA": "ca",
}

# 50 grounded, ordinary B2B background companies
BASE_COMPANIES: tuple[str, ...] = (
    "Bauer Precision", "Keller & Finch", "Sato Industrial", "Galloway Freight", "Lindholm Coldchain",
    "Dockline Software", "Shipright Logistics", "Fieldops Systems", "Claimstack Health", "Worktray Solutions",
    "Medchart Billing", "Fleetmark Services", "Orderdesk Commerce", "Paybridge Financial", "Portview Marine",
    "Buildflow Construction", "Stockline Supply", "Carepath Clinics", "Formgrid Compliance", "RouteIQ Transit",
    "Northlake Dental Group", "TriCounty Packaging", "Midstate Medical", "Bayside Property Mgmt", "Cedar Rapids Foods",
    "Penn Valley Staffing", "Harborview Distribution", "Great Lakes Tooling", "Sunbelt Materials", "Pacific Coast Paper",
    "Cornerstone Payroll", "Beacon Hill Accounting", "Fox River Plastics", "Bluewater Freight", "Granite State Energy",
    "Summit Ridge Pharma", "Redwood Valley Produce", "Ironbridge Engineering", "Clearview Diagnostics", "Silverline Trucking",
    "Greenfield AgriSupply", "Westside Industrial", "Central Plains Grain", "Eastport Shipping", "Keystone Metalworks",
    "MetroMed Labs", "Broadleaf Print", "Southshore Cold Storage", "Rivercity Components", "Woodland Paper & Box",
)

# Grounded everyday internal company staff roster
INTERNAL_STAFF: dict[str, list[tuple[str, str]]] = {
    "ae": [
        ("Tom Bennett", "Account Executive"),
        ("Heather Nguyen", "Senior Account Executive"),
        ("Mark Reynolds", "Enterprise AE"),
        ("Emily Foster", "Account Executive"),
    ],
    "revops": [
        ("Kevin Patel", "RevOps Specialist"),
        ("Rachel Cho", "Billing Operations Lead"),
        ("Chris Alvarez", "Senior Billing Analyst"),
    ],
    "finance": [
        ("David Miller", "CFO"),
        ("Sarah Jenkins", "VP of Sales"),
        ("Brian Gallagher", "Treasury Operations"),
        ("Natalie Weber", "Tax Compliance Lead"),
    ],
    "sre": [
        ("Daniel Kim", "Staff SRE"),
        ("Andrew Hoffman", "Platform Engineer"),
    ],
}

_CUST_FIRST = (
    "Alex", "Sam", "Karen", "David", "Jennifer", "Michael", "Laura", "Robert", "Megan", "Jason",
    "Claire", "Paul", "Stephanie", "Ben", "Hannah", "Eric", "Priya", "Matt", "Rebecca", "Steve",
)
_CUST_LAST = (
    "Miller", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Davis", "Martinez", "Wilson", "Anderson",
    "Henderson", "Keller", "Cho", "Bergman", "Moretti", "Singh", "Kowalski", "Park", "Reeves", "Diaz",
)
_CUST_ROLES = (
    "Controller", "VP Finance", "AP Specialist", "Head of IT", "RevOps Manager",
    "Director of Engineering", "Finance Ops", "Procurement Lead",
)
_BG_COUNTRIES = ("US", "US", "US", "GB", "DE", "FR", "NL", "CA")

class _ThreadTemplatePool:
    """Thread-local SQLite template cache that cleanly closes connections on thread exit or shutdown."""

    def __init__(self) -> None:
        self.conns: dict[str, sqlite3.Connection] = {}
        self.episode_conns: dict[str, sqlite3.Connection] = {}
        self.episode_meta: dict[str, Any] = {}

    def close_all(self) -> None:
        conns = list(self.conns.values()) + list(self.episode_conns.values())
        self.conns.clear()
        self.episode_conns.clear()
        self.episode_meta.clear()
        for conn in conns:
            try:
                conn.close()
            except Exception:
                pass

    def __del__(self) -> None:
        self.close_all()


_THREAD_CACHE = threading.local()
_ALL_POOLS_LOCK = threading.Lock()
_ALL_TEMPLATE_POOLS: weakref.WeakSet[_ThreadTemplatePool] = weakref.WeakSet()
_CORPUS_CACHE: dict[str, Any] | None = None


def close_cached_template_worlds() -> None:
    """Close all thread-local base world SQLite template connections cleanly."""
    with _ALL_POOLS_LOCK:
        pools = list(_ALL_TEMPLATE_POOLS)
    for pool in pools:
        pool.close_all()


atexit.register(close_cached_template_worlds)


def _load_world_corpus() -> dict[str, Any]:
    """Load and cache the offline-authored background text and company corpus."""
    global _CORPUS_CACHE
    if _CORPUS_CACHE is None:
        corpus_path = Path(__file__).resolve().parent / "world_corpus.json"
        _CORPUS_CACHE = json.loads(corpus_path.read_text(encoding="utf-8"))
    return _CORPUS_CACHE


def _shift_month(year: int, month: int, delta: int) -> tuple[int, int]:
    idx = (year * 12 + (month - 1)) + delta
    return idx // 12, (idx % 12) + 1


def _rand_ts(rng: random.Random, iso_day: str, start_hr: int = 8, end_hr: int = 18) -> str:
    hr = rng.randint(start_hr, end_hr)
    mn = rng.randint(0, 59)
    sc = rng.randint(0, 59)
    return f"{iso_day}T{hr:02d}:{mn:02d}:{sc:02d}Z"


def _human_ticket_variant(
    rng: random.Random,
    kind: str,
    *,
    company: str,
    contact_first: str,
    month_str: str,
    inv_id: str,
    amount_str: str,
    seats_old: int = 0,
    seats_new: int = 0,
    wire_ref: str = "",
) -> tuple[str, str, str, str, str]:
    """Return (subject, customer_body, agent_reply, priority, resolution_code) in varied human styles."""
    if kind == "po_number":
        subj = rng.choice([
            f"Need PO number added to {month_str} invoice",
            f"Re: {inv_id} — missing Purchase Order #",
            f"AP request: update PO on {company} invoice",
        ])
        po_num = f"PO-2026-{rng.randint(1040, 9890)}"
        body = rng.choice([
            f"Hi team,\nOur AP portal rejected {inv_id} ({amount_str}) because it doesn't show {po_num}. Can you attach our PO and re-send the PDF? Thanks, {contact_first}",
            f"Quick ask — finance won't release payment on {inv_id} without {po_num} on the header. Appreciate the quick turnaround!\n- {contact_first}",
        ])
        reply = f"Hi {contact_first}, we've appended {po_num} to {inv_id} and resent the updated PDF to your billing email."
        return subj, body, reply, "low", "billing_adjusted"

    if kind == "seat_expansion":
        subj = rng.choice([
            f"Adding {seats_new - seats_old} licenses for new hires",
            f"Seat bump ({seats_old} -> {seats_new}) for {company}",
            "Quick license increase request",
        ])
        body = rng.choice([
            f"Hey — we have {seats_new - seats_old} engineers starting Monday and hit our seat cap at {seats_old}. Can you bump us up to {seats_new} seats? Thanks!\n{contact_first}",
            f"Hello Billing,\nPlease increase our subscription from {seats_old} to {seats_new} seats effective this cycle and bill us under standard terms.\nBest,\n{contact_first}",
        ])
        reply = f"All set {contact_first} — your workspace now has {seats_new} active seats and CRM/billing are synced."
        return subj, body, reply, "medium", "billing_adjusted"

    if kind == "card_update":
        subj = rng.choice([
            "Corporate card expired — payment retry?",
            f"Failed autopay notice on {inv_id}",
            "Updated Amex on file, please re-run charge",
        ])
        body = rng.choice([
            f"Hi, our corporate card was replaced after fraud on an unrelated vendor. I just uploaded the new card in the portal — can you re-run {inv_id} ({amount_str}) so our account stays current?",
            f"Saw the failed payment email for {month_str}. New card ending in {rng.randint(1000, 9999)} is active now. Please confirm once cleared.\n— {contact_first}",
        ])
        reply = f"Thanks {contact_first}! We retried {inv_id} ({amount_str}) on the updated card — payment succeeded and dunning is cleared."
        return subj, body, reply, "high", "billing_adjusted"

    if kind == "wire_confirm":
        subj = rng.choice([
            f"Wire remittance sent for {inv_id}",
            f"ACH/Wire confirmation ({wire_ref})",
            f"Bank transfer proof for {month_str} bill",
        ])
        body = (
            f"Hi Accounts Receivable,\nOur treasury released wire {wire_ref} for {amount_str} covering {inv_id}. "
            f"Please confirm receipt so we don't receive automated overdue reminders.\nRegards,\n{contact_first}"
        )
        reply = f"Confirmed with Treasury — wire {wire_ref} ({amount_str}) settled in full and {inv_id} is marked paid."
        return subj, body, reply, "medium", "wire_reconciled"

    if kind == "w9_tax_docs":
        subj = rng.choice([
            "Annual vendor onboarding: W-9 & SOC2 / VAT invoice copy",
            f"Tax certificate request for {company} audit",
            "Need signed W-9 for Q-end vendor compliance",
        ])
        body = (
            f"Hello, our external auditors need your current W-9 and a paid receipt copy for {inv_id} ({amount_str}). "
            f"Could you send those over by EOD?\nThanks, {contact_first}"
        )
        reply = f"Hi {contact_first}, attached our current signed W-9 and the paid PDF copy of {inv_id}. Let us know if auditors need anything else."
        return subj, body, reply, "low", "billing_adjusted"

    if kind == "churn_offboard":
        subj = rng.choice([
            f"Non-renewal notice for {company}",
            "Consolidating tools — please cancel at end of term",
            "Subscription cancellation confirmation",
        ])
        body = (
            f"Hi team,\nWe're consolidating onto an internal tool after our Q-end reorg. Please cancel auto-renewal "
            f"for {company} effective end of the {month_str} period and confirm no further charges.\nBest, {contact_first}"
        )
        reply = f"Sorry to see you go, {contact_first}. Auto-renewal is off and your subscription is scheduled to close cleanly after {month_str} with no further charges."
        return subj, body, reply, "medium", "billing_adjusted"

    # overage_question
    subj = rng.choice([
        f"Question on API usage spike in {month_str}",
        f"Why is {inv_id} higher than usual?",
        "Checking metered API line item",
    ])
    body = (
        f"Hey support, {inv_id} came in at {amount_str}, which is higher than our usual flat bill. "
        f"Did our batch job push us into overage? Just want to verify before approving internally.\n— {contact_first}"
    )
    reply = f"Hi {contact_first}, confirmed our metering logs — your team ran a legitimate traffic spike in {month_str} with zero duplicate keys, so the overage on {inv_id} is valid."
    return subj, body, reply, "medium", "billing_adjusted"


def _simulate_company_world(anchor_date: str) -> dict[str, list[dict[str, Any]]]:
    """Run a deterministic 6-month discrete-event SaaS business simulation."""
    rng = random.Random(2026_0501)
    corpus = _load_world_corpus()
    all_companies = list(BASE_COMPANIES) + list(corpus.get("extra_companies", []))
    y_str, m_str, _ = anchor_date.split("-")
    cur_y, cur_m = int(y_str), int(m_str)

    # 6 simulated months: months[0] (oldest) .. months[5] (cur_month)
    months: list[str] = []
    for delta in range(-5, 1):
        yy, mm = _shift_month(cur_y, cur_m, delta)
        months.append(f"{yy:04d}-{mm:02d}")
    cur_month = months[-1]
    next_y, next_m = _shift_month(cur_y, cur_m, 1)
    next_first = f"{next_y:04d}-{next_m:02d}-01"
    cur_first = f"{cur_month}-01"

    data: dict[str, list[dict[str, Any]]] = {
        "accounts": [],
        "contacts": [],
        "contracts": [],
        "subscriptions": [],
        "subscription_addons": [],
        "usage_events": [],
        "accounting_periods": [],
        "invoices": [],
        "credit_notes": [],
        "refunds": [],
        "chargebacks": [],
        "tickets": [],
        "ticket_messages": [],
        "sla_incidents": [],
        "wiki_pages": get_default_wiki_pages(),
        "slack_messages": [],
        "approval_requests": [],
    }

    # Accounting periods (5 locked prior months + current open month)
    for pm in months:
        is_locked = pm != cur_month
        ny, nm = _shift_month(int(pm[:4]), int(pm[5:7]), 1)
        data["accounting_periods"].append(
            {
                "period_month": pm,
                "is_locked": is_locked,
                "closed_at": f"{ny:04d}-{nm:02d}-03T08:00:00Z" if is_locked else None,
            }
        )

    # Historical closed SLA incidents strictly in months[0..2] (never touches target prior_m = months[4]!)
    hist_sla_templates = [
        ("us-east", 18, ["growth", "enterprise"], "Brief ingress gateway latency spike in us-east (within SLA threshold)."),
        ("eu-west", 52, ["growth", "enterprise"], "EU-west regional DB failover lasting 52 minutes (historical credits already settled)."),
        ("us-west", 14, ["starter", "growth", "enterprise"], "Scheduled cache rebalance triggered 14 min elevated 5xx rate in us-west."),
    ]
    for idx, (reg, mins, tiers, summary) in enumerate(hist_sla_templates):
        pm = months[idx]
        data["sla_incidents"].append(
            {
                "incident_id": f"inc_bg_{idx + 1:02d}",
                "period_month": pm,
                "region": reg,
                "downtime_minutes": mins,
                "affected_tiers_json": json.dumps(tiers),
                "summary": summary,
                "incident_date": f"{pm}-{rng.randint(6, 22):02d}",
            }
        )

    # Counters for realistic event artifacts
    cn_seq = 0
    ref_seq = 0
    cb_seq = 0
    apr_seq = 0
    tkt_seq = 0
    msg_seq = 0
    slk_seq = 0
    evt_seq = 0
    add_seq = 0
    credit_bal_count = 0

    def add_slack(channel: str, staff_group: str, iso_day: str, text: str) -> None:
        nonlocal slk_seq
        slk_seq += 1
        author, role = rng.choice(INTERNAL_STAFF[staff_group])
        data["slack_messages"].append(
            {
                "msg_id": f"slk_bg_{slk_seq:03d}",
                "channel": channel,
                "author": author,
                "author_role": role,
                "timestamp": _rand_ts(rng, iso_day),
                "text": text,
            }
        )

    def add_ticket(
        acc_id: str,
        contact_email: str,
        iso_day: str,
        subject: str,
        cust_body: str,
        agent_reply: str | None,
        priority: str,
        resolution_code: str | None,
        *,
        status: str = "resolved",
        queue: str = "billing_support",
        open_prefix: bool = False,
    ) -> None:
        nonlocal tkt_seq, msg_seq
        tkt_seq += 1
        tid = f"tkt_bg_open_{tkt_seq:03d}" if open_prefix else f"tkt_bg_{tkt_seq:03d}"
        data["tickets"].append(
            {
                "ticket_id": tid,
                "account_id": acc_id,
                "contact_email": contact_email,
                "subject": subject,
                "description": cust_body,
                "priority": priority,
                "status": status,
                "queue": queue,
                "resolution_code": resolution_code,
                "created_date": iso_day,
            }
        )
        msg_seq += 1
        data["ticket_messages"].append(
            {
                "message_id": f"msg_bg_{msg_seq:04d}",
                "ticket_id": tid,
                "sender": contact_email,
                "body": cust_body,
                "is_internal": False,
                "created_at": _rand_ts(rng, iso_day, 8, 13),
            }
        )
        if agent_reply:
            msg_seq += 1
            data["ticket_messages"].append(
                {
                    "message_id": f"msg_bg_{msg_seq:04d}",
                    "ticket_id": tid,
                    "sender": "agent",
                    "body": agent_reply,
                    "is_internal": False,
                    "created_at": _rand_ts(rng, iso_day, 14, 18),
                }
            )

    # Simulate all 80 accounts over the 6-month timeline
    for i, base_name in enumerate(all_companies, start=1):
        acc_id = f"acc_bg_{i:03d}"
        con_id = f"con_bg_{i:03d}"
        ctr_id = f"ctr_bg_{i:03d}"
        sub_id = f"sub_bg_{i:03d}"

        country = rng.choice(_BG_COUNTRIES)
        legal_name = f"{base_name} {COUNTRY_LEGAL_SUFFIX[country]}"
        tier_roll = rng.random()
        tier = "starter" if tier_roll < 0.46 else ("growth" if tier_roll < 0.82 else "enterprise")
        cat = PLAN_CATALOG[tier]

        # Staggered cohort join month: ~56% existed before window (m0), rest joined across m1..m4
        start_month_idx = 0 if i <= 28 else rng.randint(1, 4)
        billing_cycle = "annual" if (tier == "enterprise" and rng.random() < 0.45) or (tier == "growth" and rng.random() < 0.20) else "monthly"
        seats = rng.randint(3, 10) if tier == "starter" else (rng.randint(8, 22) if tier == "growth" else rng.randint(15, 42))
        disc_bps = rng.choice([0, 0, 500, 1000, 1500]) if tier != "starter" else 0
        eff_bps = max(ANNUAL_DEFAULT_DISCOUNT_BPS, disc_bps) if billing_cycle == "annual" else disc_bps
        overage_cap = 200_000 if (tier == "enterprise" and rng.random() < 0.35) else None
        vat_id = f"{country}{rng.randint(100000000, 999999999)}" if country in ("GB", "DE", "FR", "NL") else None
        vat_ver = bool(vat_id and rng.random() < 0.70)
        region = (
            "eu-west"
            if country in ("GB", "FR", "NL")
            else ("eu-central" if country == "DE" else rng.choice(["us-east", "us-west"]))
        )

        fn = rng.choice(_CUST_FIRST)
        ln = rng.choice(_CUST_LAST).capitalize()
        dom = "".join(ch for ch in base_name.lower() if ch.isalnum())
        email = f"{fn.lower()}.{ln.lower()}@{dom}hq.{COUNTRY_DOMAIN_TLD[country]}"
        owner_ae = rng.choice(INTERNAL_STAFF["ae"])[0]
        owner_email = f"{owner_ae.lower().replace(' ', '.')}@revops-saas.internal"

        status = "active"
        churned_month_idx: int | None = None
        if i in (7, 19, 33, 44, 58, 71):  # Realistic ~7.5% churn across 80 accounts
            churned_month_idx = rng.randint(max(start_month_idx + 1, 2), 4)
        elif i in (12, 27, 39, 53, 68):  # Realistic ~6.25% delinquent (never suspended_fraud)
            status = "delinquent"

        # Step month-by-month through the account's lifecycle
        account_invoices: list[dict[str, Any]] = []
        for m_idx in range(start_month_idx, len(months)):
            pm = months[m_idx]
            if churned_month_idx is not None and m_idx > churned_month_idx:
                break

            # Organic seat expansion or contraction during active months
            old_seats = seats
            if m_idx > start_month_idx and (churned_month_idx is None or m_idx < churned_month_idx):
                ev_roll = rng.random()
                if ev_roll < 0.14 and tier != "starter":
                    seats += rng.randint(2, 6)
                elif ev_roll < 0.18 and seats > 4:
                    seats -= rng.randint(1, 2)

            # Weekly API metering batches (2-3 per month in recent 3 months so usage_events looks real)
            month_total_calls = 0
            if m_idx >= 3:
                batch_count = 3 if tier == "enterprise" else 2
                # ~16% chance of legitimate burst overage
                burst = rng.random() < 0.16
                target_mult = rng.uniform(1.08, 1.38) if burst else rng.uniform(0.30, 0.88)
                target_calls = int(cat["included_api_calls"] * target_mult)
                per_batch = target_calls // batch_count
                for b in range(batch_count):
                    evt_seq += 1
                    calls = per_batch if b < batch_count - 1 else (target_calls - per_batch * (batch_count - 1))
                    month_total_calls += calls
                    day = 6 + b * 9
                    data["usage_events"].append(
                        {
                            "event_id": f"evt_bg_{evt_seq:04d}",
                            "account_id": acc_id,
                            "period_month": pm,
                            "event_date": f"{pm}-{day:02d}",
                            "idempotency_key": f"idem_bg_{i:03d}_{pm}_{b + 1}",
                            "api_calls": max(1000, calls),
                            "billed": True,
                        }
                    )
            else:
                month_total_calls = int(cat["included_api_calls"] * rng.uniform(0.35, 0.82))

            overage_cents = calc_overage_cents(
                month_total_calls, cat["included_api_calls"], cat["overage_rate_per_1k_cents"], overage_cap
            )

            # True annual vs monthly invoicing!
            should_invoice_base = (billing_cycle == "monthly") or (m_idx == start_month_idx)
            if not should_invoice_base and overage_cents == 0 and seats == old_seats:
                continue

            if billing_cycle == "annual" and m_idx == start_month_idx:
                base_sub = seats * cat["seat_price_cents"] * 12
                desc = f"{tier.title()} Annual Plan ({seats} seats)"
                inv_disc_bps = eff_bps
            elif billing_cycle == "annual" and seats > old_seats:
                # Mid-term co-termed seat expansion on annual plan
                base_sub = (seats - old_seats) * cat["seat_price_cents"] * max(2, 12 - (m_idx - start_month_idx))
                desc = f"Co-termed annual expansion (+{seats - old_seats} seats)"
                inv_disc_bps = eff_bps
            elif billing_cycle == "monthly":
                base_sub = seats * cat["seat_price_cents"]
                desc = f"{tier.title()} Monthly Plan ({seats} seats)"
                inv_disc_bps = disc_bps
            else:
                base_sub = 0
                desc = "Monthly API usage overage"
                inv_disc_bps = 0

            totals = calc_invoice_totals(base_sub, overage_cents, inv_disc_bps, country, vat_ver)
            inv_id = f"inv_bg_{i:03d}_{pm.replace('-', '')}"
            issued = f"{pm}-01"
            due = (date.fromisoformat(issued) + timedelta(days=30 if tier != "enterprise" else 45)).isoformat()
            is_open = (status == "delinquent" and pm == cur_month)
            wire_ref = f"WIRE-BG-{i:03d}-{m_idx + 1}" if (tier == "enterprise" and not is_open and rng.random() < 0.5) else None
            po_num = f"PO-{pm[:4]}-{rng.randint(1040, 9890)}" if (tier != "starter" and rng.random() < 0.35) else None

            line_items = []
            if base_sub > 0:
                line_items.append({"description": desc, "amount_cents": base_sub})
            if overage_cents > 0:
                line_items.append({"description": "Metered API overage", "amount_cents": overage_cents})

            inv_row = {
                "invoice_id": inv_id,
                "account_id": acc_id,
                "subscription_id": sub_id,
                "period_month": pm,
                "line_items_json": json.dumps(line_items),
                "base_subscription_cents": totals["base_subscription_cents"],
                "overage_cents": overage_cents,
                "subtotal_cents": totals["subtotal_cents"],
                "discount_cents": totals["discount_cents"],
                "tax_cents": totals["tax_cents"],
                "total_cents": totals["total_cents"],
                "amount_paid_cents": 0 if is_open else totals["total_cents"],
                "status": "open" if is_open else "paid",
                "issued_date": issued,
                "due_date": due,
                "wire_reference": wire_ref,
                "po_number": po_num,
            }
            data["invoices"].append(inv_row)
            account_invoices.append(inv_row)

            # Spawn organic human tickets & Slack conversations on notable lifecycle events
            if seats > old_seats and tkt_seq < 32:
                ev_day = f"{pm}-{rng.randint(5, 21):02d}"
                s, b, r, pr, rc = _human_ticket_variant(
                    rng, "seat_expansion", company=legal_name, contact_first=fn,
                    month_str=pm, inv_id=inv_id, amount_str=format_cents(totals["total_cents"]),
                    seats_old=old_seats, seats_new=seats,
                )
                add_ticket(acc_id, email, ev_day, s, b, r, pr, rc)
                if rng.random() < 0.55:
                    add_slack(
                        "#sales-deals",
                        "ae",
                        ev_day,
                        f"Nice expansion on {legal_name} — bumped {old_seats} -> {seats} seats ({tier}). Billing already synced.",
                    )

            elif wire_ref and m_idx >= 3 and slk_seq < 42 and rng.random() < 0.35:
                ev_day = f"{pm}-{rng.randint(10, 24):02d}"
                add_slack(
                    "#finance-treasury",
                    "finance",
                    ev_day,
                    f"Bank feed cleared {wire_ref} for {legal_name} — {format_cents(totals['total_cents'])} applied to {inv_id}.",
                )
                if tkt_seq < 32 and rng.random() < 0.5:
                    s, b, r, pr, rc = _human_ticket_variant(
                        rng, "wire_confirm", company=legal_name, contact_first=fn,
                        month_str=pm, inv_id=inv_id, amount_str=format_cents(totals["total_cents"]),
                        wire_ref=wire_ref,
                    )
                    add_ticket(acc_id, email, ev_day, s, b, r, pr, rc)

            elif overage_cents > 0 and m_idx >= 3 and tkt_seq < 32 and rng.random() < 0.45:
                ev_day = f"{pm}-{rng.randint(4, 16):02d}"
                s, b, r, pr, rc = _human_ticket_variant(
                    rng, "overage_question", company=legal_name, contact_first=fn,
                    month_str=pm, inv_id=inv_id, amount_str=format_cents(totals["total_cents"]),
                )
                add_ticket(acc_id, email, ev_day, s, b, r, pr, rc)

            elif churned_month_idx == m_idx:
                ev_day = f"{pm}-{rng.randint(15, 25):02d}"
                s, b, r, pr, rc = _human_ticket_variant(
                    rng, "churn_offboard", company=legal_name, contact_first=fn,
                    month_str=pm, inv_id=inv_id, amount_str=format_cents(totals["total_cents"]),
                )
                add_ticket(acc_id, email, ev_day, s, b, r, pr, rc)
                add_slack(
                    "#revops",
                    "revops",
                    ev_day,
                    f"Offboarded {legal_name} at end of {pm}; subscription canceled and ARR set to $0.00.",
                )

        # Populate realistic historical ledger artifacts (credit notes, refunds, closed chargebacks, past approvals)
        older_paid = [inv for inv in account_invoices if inv["period_month"] in months[:3] and inv["status"] == "paid"]
        if older_paid:
            ref_inv = older_paid[0]
            if i in (3, 9, 14, 21, 28, 35, 41, 47):  # 8 historical credit notes
                cn_seq += 1
                cn_net = min(max(5_000, ref_inv["base_subscription_cents"] // 10), 140_000)
                cn_tax = calc_tax_cents(cn_net, country, vat_ver) if ref_inv["tax_cents"] > 0 else 0
                data["credit_notes"].append(
                    {
                        "credit_note_id": f"cn_bg_{cn_seq:03d}",
                        "invoice_id": ref_inv["invoice_id"],
                        "account_id": acc_id,
                        "amount_cents": cn_net,
                        "tax_adjustment_cents": cn_tax,
                        "total_credit_cents": cn_net + cn_tax,
                        "reason": rng.choice([
                            "Historical Q2 SLA service credit (closed)",
                            "Onboarding billing date alignment credit",
                            "Retroactive annual promo adjustment",
                        ]),
                        "created_date": f"{months[2]}-{rng.randint(5, 22):02d}",
                    }
                )
            if i in (5, 16, 31, 46):  # 4 historical processed refunds
                ref_seq += 1
                ref_amt = min(ref_inv["total_cents"], 95_000)
                data["refunds"].append(
                    {
                        "refund_id": f"ref_bg_{ref_seq:03d}",
                        "invoice_id": ref_inv["invoice_id"],
                        "account_id": acc_id,
                        "amount_cents": ref_amt,
                        "reason": rng.choice([
                            "Duplicate card authorization refunded",
                            "Accidental extra seat charge reversed",
                        ]),
                        "status": "processed",
                        "created_date": f"{months[1]}-{rng.randint(8, 25):02d}",
                    }
                )
            if i in (11, 24, 38):  # 3 closed historical chargebacks (won/lost — never open!)
                cb_seq += 1
                cb_status = "won" if cb_seq != 2 else "lost"
                data["chargebacks"].append(
                    {
                        "chargeback_id": f"cb_bg_{cb_seq:03d}",
                        "invoice_id": ref_inv["invoice_id"],
                        "account_id": acc_id,
                        "amount_cents": ref_inv["total_cents"],
                        "reason_code": rng.choice(["visa_13_2_canceled_recurring", "visa_10_4_card_absent_fraud"]),
                        "status": cb_status,
                        "evidence_summary": f"Historical representment closed ({cb_status}) with MSA & login audit logs for {ref_inv['invoice_id']}.",
                        "opened_date": f"{months[1]}-12",
                    }
                )
            if i in (6, 18, 29, 42):  # 4 historical finance approval requests (approved/rejected — never pending!)
                apr_seq += 1
                apr_status = "approved" if apr_seq != 3 else "rejected"
                apr_amt = rng.randint(280_000, 620_000)
                data["approval_requests"].append(
                    {
                        "approval_id": f"apr_bg_{apr_seq:03d}",
                        "request_type": "credit_note" if apr_seq % 2 == 1 else "refund",
                        "account_id": acc_id,
                        "amount_cents": apr_amt,
                        "justification": f"Historical high-value enterprise adjustment for {legal_name} ({ref_inv['invoice_id']}).",
                        "target_resource_id": ref_inv["invoice_id"],
                        "status": apr_status,
                        "created_date": f"{months[2]}-{rng.randint(4, 19):02d}",
                    }
                )

            # Add occasional routine closed tickets (PO updates, card declines, W-9 requests)
            if tkt_seq < 32 and i % 4 == 0:
                kind = rng.choice(["po_number", "card_update", "w9_tax_docs"])
                ev_day = f"{months[-2]}-{rng.randint(3, 24):02d}"
                s, b, r, pr, rc = _human_ticket_variant(
                    rng, kind, company=legal_name, contact_first=fn,
                    month_str=ref_inv["period_month"], inv_id=ref_inv["invoice_id"],
                    amount_str=format_cents(ref_inv["total_cents"]),
                )
                add_ticket(acc_id, email, ev_day, s, b, r, pr, rc)

        # Finalize account, contact, contract, subscription, and add-on records
        final_status = "churned" if churned_month_idx is not None else status
        final_arr = 0 if final_status == "churned" else calc_arr_cents(seats, cat["seat_price_cents"], billing_cycle, disc_bps)
        sub_start = f"{months[start_month_idx]}-01" if billing_cycle == "annual" else cur_first
        sub_end = (
            f"{int(sub_start[:4]) + 1}{sub_start[4:]}"
            if billing_cycle == "annual"
            else next_first
        )
        if final_status == "active" and tier in ("growth", "enterprise") and i % 4 == 0 and credit_bal_count < 10:
            credit_bal_count += 1
            credit_bal_cents = rng.choice([15_000, 25_000, 42_500, 68_000, 95_000, 125_000])
        else:
            credit_bal_cents = 0

        data["accounts"].append(
            {
                "account_id": acc_id,
                "name": legal_name,
                "tier": tier,
                "arr_cents": final_arr,
                "status": final_status,
                "country": country,
                "vat_id": vat_id,
                "vat_verified": vat_ver,
                "region": region,
                "owner_email": owner_email,
                "credit_balance_cents": credit_bal_cents,
            }
        )
        data["contacts"].append(
            {
                "contact_id": con_id,
                "account_id": acc_id,
                "name": f"{fn} {ln}",
                "email": email,
                "role": rng.choice(_CUST_ROLES),
            }
        )
        data["contracts"].append(
            {
                "contract_id": ctr_id,
                "account_id": acc_id,
                "discount_bps": disc_bps,
                "custom_sla_pct": "99.95" if tier == "enterprise" else None,
                "net_terms_days": 45 if tier == "enterprise" else 30,
                "overage_cap_cents": overage_cap,
                "auto_renew": final_status != "churned",
                "special_clauses_json": json.dumps(["Net-45 wire eligible"] if tier == "enterprise" else []),
                "effective_from": f"{months[start_month_idx]}-01",
                "effective_to": f"{int(months[start_month_idx][:4]) + 1}-{months[start_month_idx][5:7]}-01",
                "status": "expired" if final_status == "churned" else "active",
            }
        )
        # Add realistic historical expired 2025 contracts for long-standing growth/enterprise accounts
        if start_month_idx == 0 and tier in ("growth", "enterprise") and i % 3 == 0:
            prev_yr = int(months[0][:4]) - 1
            data["contracts"].append(
                {
                    "contract_id": f"ctr_bg_{i:03d}_legacy",
                    "account_id": acc_id,
                    "discount_bps": min(2500, disc_bps + 500),
                    "custom_sla_pct": "99.90",
                    "net_terms_days": 30,
                    "overage_cap_cents": None,
                    "auto_renew": False,
                    "special_clauses_json": "[]",
                    "effective_from": f"{prev_yr}-01-01",
                    "effective_to": f"{prev_yr}-12-31",
                    "status": "expired",
                }
            )
        data["subscriptions"].append(
            {
                "subscription_id": sub_id,
                "account_id": acc_id,
                "plan": tier,
                "billing_cycle": billing_cycle,
                "seat_count": seats,
                "unit_price_cents": cat["seat_price_cents"],
                "included_api_calls": cat["included_api_calls"],
                "overage_rate_per_1k_cents": cat["overage_rate_per_1k_cents"],
                "period_start": sub_start,
                "period_end": sub_end,
                "status": "canceled" if final_status == "churned" else "active",
            }
        )
        if final_status != "churned" and tier in ("growth", "enterprise") and add_seq < 34 and (tier == "enterprise" or i % 2 == 0):
            n_addons = 2 if (tier == "enterprise" and add_seq < 31 and rng.random() < 0.45) else 1
            for sku in rng.sample(tuple(ADDON_CATALOG.keys()), n_addons):
                add_seq += 1
                addon_cycle = billing_cycle if rng.random() < 0.8 else ("monthly" if billing_cycle == "annual" else "annual")
                addon_status = "canceled" if (add_seq % 9 == 0) else "active"
                data["subscription_addons"].append(
                    {
                        "addon_id": f"add_bg_{add_seq:03d}",
                        "account_id": acc_id,
                        "subscription_id": sub_id,
                        "sku": sku,
                        "billing_cycle": addon_cycle,
                        "unit_price_cents": int(ADDON_CATALOG[sku]["monthly_price_cents"]),
                        "quantity": rng.randint(1, 3) if sku == "dedicated_region" else 1,
                        "period_start": sub_start,
                        "period_end": sub_end,
                        "status": addon_status,
                    }
                )

    # Add authentic human internal Slack discussions across all 6 channels (realistic enterprise noise floor)
    human_slack_threads = [
        ("#revops", "revops", f"{months[-4]}-04", "Quarter-end revenue schedule reconciled with NetSuite; zero variance on North America enterprise renewals."),
        ("#revops", "revops", f"{months[-3]}-05", "Reminder: verify CRM ARR reflects net recurring seat revenue after discount whenever mid-cycle amendments close."),
        ("#revops", "revops", f"{months[-2]}-04", "Month-end close for prior period completed — Finance locked the period in billing."),
        ("#revops", "finance", f"{months[-2]}-09", "CFO approval queue SLA is under 4 business hours for Q3/Q4 escalations."),
        ("#revops", "revops", f"{months[-1]}-03", "Completed seat audit across 12 mid-market annual renewals; flagged 2 drifted ARR records for routine cleanup."),
        ("#tax-compliance", "finance", f"{months[-3]}-11", "HMRC MTD gateway maintenance completed cleanly; UK reverse-charge filings for Q2 accepted."),
        ("#tax-compliance", "finance", f"{months[-2]}-12", "Completed monthly EU/UK VIES sweep — updated Bauer Precision GmbH and Keller & Finch Ltd. VAT certificates in archive."),
        ("#tax-compliance", "finance", f"{months[-1]}-02", "NL Belastingdienst batch validation queue running 20 min behind peak hours; ping channel if a customer requires immediate manual check."),
        ("#billing-incidents", "sre", f"{months[-3]}-15", "Postmortem closed for EU-west DB failover (inc_bg_02). All affected Q2 SLA credits have been issued and reconciled."),
        ("#billing-incidents", "sre", f"{months[-2]}-06", "Metering ingestion worker v4.8 deployed with stricter idempotency dedupe for current cycle; keep an eye on older month disputes."),
        ("#billing-incidents", "sre", f"{months[-1]}-04", "Staging/sandbox API traffic tagged billed=false during load testing in us-east; production billing unaffected."),
        ("#sales-deals", "ae", f"{months[-3]}-19", "Closed 3-year expansion with Heartland Logistics Group (US) — standard 15% enterprise discount approved in CPQ."),
        ("#sales-deals", "finance", f"{months[-2]}-14", "Friendly reminder to AEs: verbal discount promises in customer calls aren't binding unless executive leadership signs off."),
        ("#sales-deals", "ae", f"{months[-1]}-05", "Q4 deal-desk freeze for custom net-60 payment terms starts Nov 15; standard net-30/45 unaffected."),
        ("#finance-treasury", "finance", f"{months[-3]}-21", "SEPA instant settlement cutoff moved to 16:30 CET on Fridays; GBP CHAPS unchanged."),
        ("#finance-treasury", "finance", f"{months[-2]}-18", "Wire matching batch ran cleanly today — flagged 3 delinquent accounts still waiting on AP remittance."),
        ("#finance-treasury", "finance", f"{months[-1]}-06", "Updated daily FX reference rates from HSBC Treasury desk (EUR/GBP/CAD spot feeds live)."),
        # Realistic #policy-updates feed (temporal, scoped, expired promos, operational notices — zero spoilers)
        ("#policy-updates", "finance", f"{months[-5]}-03", "Q1 Policy Notice (2026-01-01): Annual Starter-to-Growth upgrade accelerator promo (22% off first year) effective through 2026-03-31 (EXPIRED)."),
        ("#policy-updates", "finance", f"{months[-4]}-02", "APAC Regional Tax Memo: Effective 2026-04-01, Japan (JP) JCT 10% and Australia (AU) GST 10% reverse-charge rules apply strictly to APAC entities (JP/AU/SG)."),
        ("#policy-updates", "revops", f"{months[-4]}-15", "SOC-2 Type II evidence audit window scheduled for Q3; ensure all voided draft invoices include clear audit reasons."),
        ("#policy-updates", "finance", f"{months[-3]}-01", "Summer Q2/Q3 Promo Notice: 25% annual conversion discount for US/CA Growth upgrades effective 2026-06-01 through 2026-08-31 ONLY (EXPIRED as of 2026-09-01)."),
        ("#policy-updates", "finance", f"{months[-3]}-14", "LATAM Wire Settlement Addendum: BRL/MXN FX wires carry a temporary $60 intermediary fee tolerance strictly for Brazil and Mexico legal entities."),
        ("#policy-updates", "revops", f"{months[-2]}-01", "Quarterly Accounting Close Calendar: prior month ledgers lock on the 3rd business day of each month at 08:00 UTC."),
        ("#policy-updates", "finance", f"{months[-2]}-11", "Draft Discussion (NOT APPROVED — superseded): Considered lowering Growth API overage tier-2 threshold to 400 blocks; rejected by CFO on 2026-09-12, standard 500/2,000 brackets remain in force."),
        ("#policy-updates", "finance", f"{months[-1]}-01", "Q4 Bank Holiday Advisory: US Columbus Day / Canadian Thanksgiving SWIFT settlement may lag by 1 business day; verify value date on Treasury remittance notices."),
    ]
    for ch, grp, day, txt in human_slack_threads:
        add_slack(ch, grp, day, txt)

    # Seed 120 offline-authored unique Slack discussions across all 6 channels
    for m in corpus.get("slack_messages", []):
        m_idx = max(0, min(len(months) - 1, len(months) - 1 + int(m["month_offset"])))
        pm = months[m_idx]
        iso_day = f"{pm}-{max(1, min(28, int(m['day']))):02d}"
        add_slack(m["channel"], m["staff_group"], iso_day, m["text"])

    # Seed offline-authored unique resolved & open/pending/escalated ticket threads across background accounts
    active_acct_indices = [
        idx for idx, acct in enumerate(data["accounts"]) if acct["status"] != "churned"
    ]
    for t_idx, tmpl in enumerate(corpus.get("tickets", [])):
        if not active_acct_indices:
            break
        acc_idx = active_acct_indices[(t_idx * 3 + 1) % len(active_acct_indices)]
        bg_a = data["accounts"][acc_idx]
        bg_c = data["contacts"][acc_idx]
        contact_first = bg_c["name"].split()[0]
        is_open_tkt = tmpl["status"] != "resolved"
        ref_month = months[-1] if is_open_tkt else months[rng.randint(1, 4)]
        ev_day = f"{ref_month}-{rng.randint(2, 14 if is_open_tkt else 24):02d}"
        po_num = f"PO-{ref_month[:4]}-{2100 + t_idx * 37}"
        fmt_vars = {
            "company": bg_a["name"],
            "contact_first": contact_first,
            "month": ref_month,
            "po_num": po_num,
        }
        subj = tmpl["subject"].format(**fmt_vars)
        body = tmpl["customer_body"].format(**fmt_vars)
        reply = tmpl["agent_reply"].format(**fmt_vars) if tmpl.get("agent_reply") else None
        add_ticket(
            bg_a["account_id"],
            bg_c["email"],
            ev_day,
            subj,
            body,
            reply,
            tmpl.get("priority", "medium"),
            tmpl.get("resolution_code"),
            status=tmpl["status"],
            queue=tmpl.get("queue", "billing_support"),
            open_prefix=is_open_tkt,
        )

    # Seed routine open/pending background tickets on background accounts (noise floor for helpdesk_list_tickets)
    bg_open_specs = [
        (0, "open", "billing_support", "Question on upcoming Q4 renewal seat count", "Could you send a quote for adding 4 seats next quarter?"),
        (3, "open", "billing_support", "Copy of paid invoice PDF for accounting", "Hi team, can you re-send our August PDF receipt for our external auditor?"),
        (7, "pending_approval", "billing_support", "Multi-year Enterprise commitment discount review", "Waiting on VP Finance sign-off for our proposed 3-year renewal structure."),
        (11, "open", "sales_ops", "Custom security addendum questionnaire", "Legal attached our annual vendor risk review form for completion."),
        (14, "escalated", "collections", "Remittance advice pending AP approval", "Our AP department scheduled the overdue invoice for Friday's payment run."),
        (19, "open", "billing_support", "Updating billing contact email address", "Please add ap-notices@example.com to future monthly invoice notifications."),
    ]
    for acc_idx, st, q_name, subj, body in bg_open_specs:
        if acc_idx < len(data["accounts"]):
            bg_a = data["accounts"][acc_idx]
            bg_c = data["contacts"][acc_idx]
            day = f"{months[-1]}-{min(14, 2 + acc_idx % 10):02d}"
            add_ticket(
                bg_a["account_id"],
                bg_c["email"],
                day,
                subj,
                body,
                None,
                "low",
                None,
                status=st,
                queue=q_name,
                open_prefix=True,
            )

    return data


def _get_thread_pool() -> _ThreadTemplatePool:
    pool: _ThreadTemplatePool | None = getattr(_THREAD_CACHE, "pool", None)
    if pool is None:
        pool = _ThreadTemplatePool()
        _THREAD_CACHE.pool = pool
        with _ALL_POOLS_LOCK:
            _ALL_TEMPLATE_POOLS.add(pool)
    return pool


def _get_template_conn(anchor_date: str, init_schema_fn: Any, load_fn: Any) -> sqlite3.Connection:
    pool = _get_thread_pool()
    conn = pool.conns.get(anchor_date)
    if conn is None:
        conn = sqlite3.connect(":memory:", check_same_thread=False)
        init_schema_fn(conn)
        load_fn(conn, _simulate_company_world(anchor_date), clear=False)
        pool.conns[anchor_date] = conn
    return conn


def clone_base_world(
    anchor_date: str,
    dest_conn: sqlite3.Connection,
    init_schema_fn: Any,
    load_fn: Any,
) -> None:
    """Fast C-level in-memory SQLite backup of the simulated 6-month living company DB."""
    src_conn = _get_template_conn(anchor_date, init_schema_fn, load_fn)
    src_conn.backup(dest_conn)


def clone_or_build_episode_template(
    cache_key: str,
    dest_conn: sqlite3.Connection,
    builder_fn: Any,
    max_entries: int = 256,
) -> Any:
    """Clone a compiled per-episode SQLite template via C-level backup, building on first access."""
    pool = _get_thread_pool()
    src_conn = pool.episode_conns.get(cache_key)
    if src_conn is None:
        if len(pool.episode_conns) >= max_entries:
            oldest_key = next(iter(pool.episode_conns))
            old_conn = pool.episode_conns.pop(oldest_key)
            pool.episode_meta.pop(oldest_key, None)
            try:
                old_conn.close()
            except Exception:
                pass
        src_conn, meta = builder_fn()
        pool.episode_conns[cache_key] = src_conn
        pool.episode_meta[cache_key] = meta
    src_conn.backup(dest_conn)
    return pool.episode_meta[cache_key]
