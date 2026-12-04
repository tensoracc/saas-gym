"""Event-driven 6-month B2B SaaS company simulator for a realistic, seeded living WorldDB.

Simulates per-episode seeded cohorts (60-72 accounts drawn from a 400+ B2B company pool with
dynamic stem exclusion), strict `<= current_date` temporal causality, varied corporate domains,
multi-turn parameterized Slack threads, organic open/pending noise floor, and thread-safe
bounded LRU SQLite template caching.
"""

from __future__ import annotations

import atexit
import calendar
import hashlib
import json
import random
import re
import sqlite3
import threading
from collections import OrderedDict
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

_WIRE_TRACE_PREFIX: dict[str, str] = {
    "US": "SWIFT-US",
    "GB": "CHAPS-GB",
    "DE": "SEPA-DE",
    "FR": "SEPA-FR",
    "NL": "SEPA-NL",
    "CA": "EFT-CA",
}

# 50 grounded, ordinary B2B background companies (preserved for Gate 9 stem checks)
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

# Compact combinatorial B2B pool (28 grounded geographic/surname stems x 12 sectors = 336 unique names)
_GEN_COMPANY_STEMS: tuple[str, ...] = (
    "Caldwell", "Merritt", "Thornton", "Ashford", "Bramwell", "Cromwell", "Dresden",
    "Elmsford", "Fairhaven", "Glendale", "Halstead", "Invermere", "Kenswick", "Langford",
    "Marlowe", "Newbridge", "Oakhurst", "Prescott", "Quincy", "Rosedale", "Stratford",
    "Telford", "Upland", "Verona", "Whitmore", "Yorkshire", "Bellingham", "Chelmsford",
)
_GEN_COMPANY_SECTORS: tuple[str, ...] = (
    "Freight", "Precision", "Packaging", "Coldchain", "Logistics", "Systems",
    "Diagnostics", "Materials", "Tooling", "Controls", "Instruments", "Components",
)

# Unified canonical internal staff roster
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
        ("Diana Ross-Keller", "Legal Counsel"),
        ("Nadia Benali", "Trust & Safety Lead"),
    ],
    "finance": [
        ("David Miller", "CFO"),
        ("Claire Vance-Reed", "VP of Finance"),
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


class _TemplatePool:
    """Process-wide thread-safe bounded LRU cache for in-memory SQLite template connections."""

    def __init__(self, max_base_worlds: int = 16, max_episodes: int = 128) -> None:
        self.lock = threading.RLock()
        self.max_base_worlds = max_base_worlds
        self.max_episodes = max_episodes
        self.conns: OrderedDict[str, sqlite3.Connection] = OrderedDict()
        self.episode_conns: OrderedDict[str, sqlite3.Connection] = OrderedDict()
        self.episode_meta: dict[str, Any] = {}

    def close_all(self) -> None:
        with self.lock:
            conns = list(self.conns.values()) + list(self.episode_conns.values())
            self.conns.clear()
            self.episode_conns.clear()
            self.episode_meta.clear()
        for conn in conns:
            try:
                conn.close()
            except Exception:
                pass


_TEMPLATE_POOL = _TemplatePool()
_CORPUS_CACHE: dict[str, Any] | None = None


def close_cached_template_worlds() -> None:
    """Close all cached base/episode SQLite template connections cleanly."""
    _TEMPLATE_POOL.close_all()


atexit.register(close_cached_template_worlds)


def _load_world_corpus() -> dict[str, Any]:
    global _CORPUS_CACHE
    if _CORPUS_CACHE is None:
        corpus_path = Path(__file__).resolve().parent / "world_corpus.json"
        _CORPUS_CACHE = json.loads(corpus_path.read_text(encoding="utf-8"))
    return _CORPUS_CACHE


def _all_company_pool(corpus: dict[str, Any]) -> list[str]:
    base = list(BASE_COMPANIES) + list(corpus.get("extra_companies", []))
    generated = [f"{stem} {sec}" for stem in _GEN_COMPANY_STEMS for sec in _GEN_COMPANY_SECTORS]
    seen: set[str] = set()
    out: list[str] = []
    for name in base + generated:
        key = name.lower()
        if key not in seen:
            seen.add(key)
            out.append(name)
    return out


def _shift_month(year: int, month: int, delta: int) -> tuple[int, int]:
    idx = (year * 12 + (month - 1)) + delta
    return idx // 12, (idx % 12) + 1


def _clamp_day(year: int, month: int, day: int, anchor_dt: date) -> str:
    last_day = calendar.monthrange(year, month)[1]
    d = date(year, month, max(1, min(day, last_day)))
    return min(d, anchor_dt).isoformat()


def _rand_ts(rng: random.Random, iso_day: str, anchor_date: str, start_hr: int = 8, end_hr: int = 18) -> str:
    if iso_day >= anchor_date:
        iso_day = anchor_date
        max_hr = min(end_hr, 11)
        min_hr = min(start_hr, max_hr)
        hr = rng.randint(min_hr, max_hr)
        mn = rng.randint(0, 54 if hr == 11 else 59)
    else:
        hr = rng.randint(start_hr, end_hr)
        mn = rng.randint(0, 59)
    sc = rng.randint(1, 59)
    return f"{iso_day}T{hr:02d}:{mn:02d}:{sc:02d}Z"


def _localize_years(text: str, cur_y: int) -> str:
    """Shift hardcoded 2026/2025 references in background templates to the episode's active year."""
    if cur_y == 2026:
        return text
    prev_y = cur_y - 1
    out = re.sub(r"\b2026\b", str(cur_y), text)
    out = re.sub(r"\b2025\b", str(prev_y), out)
    out = re.sub(r"\bFY26\b", f"FY{str(cur_y)[-2:]}", out)
    out = re.sub(r"\bFY25\b", f"FY{str(prev_y)[-2:]}", out)
    return out


def _company_domain(rng: random.Random, base_name: str, country: str) -> str:
    words = [re.sub(r"[^a-z0-9]", "", w.lower()) for w in base_name.split()]
    words = [w for w in words if w]
    tld = COUNTRY_DOMAIN_TLD[country]
    w0 = words[0] if words else "acme"
    w1 = words[1] if len(words) > 1 else "ops"
    compact = "".join(words)[:18]
    patterns = [
        f"{compact}.{tld}",
        f"{w0}-{w1}.{tld}",
        f"{w0}{w1[:4]}.{tld}",
        f"{w0}group.{tld}",
        f"{compact}.io" if country == "US" else f"{compact}.{tld}",
        f"get{w0}.{tld}",
    ]
    return rng.choice(patterns)


def _simulate_company_world(
    anchor_date: str,
    *,
    world_seed: int = 2026_0501,
    exclude_stems: frozenset[str] = frozenset(),
) -> dict[str, list[dict[str, Any]]]:
    """Run a deterministic, per-episode seeded 6-month causal SaaS business simulation."""
    seed_int = int(hashlib.sha256(f"{anchor_date}:{int(world_seed)}".encode("utf-8")).hexdigest()[:12], 16)
    rng = random.Random(seed_int)
    corpus = _load_world_corpus()

    anchor_dt = date.fromisoformat(anchor_date)
    cur_y, cur_m, cur_d = anchor_dt.year, anchor_dt.month, anchor_dt.day

    # Filter out any background company colliding on first-word stem with target accounts
    excl = {s.lower() for s in exclude_stems if s}
    eligible_companies = [
        nm for nm in _all_company_pool(corpus)
        if nm.split()[0].lower() not in excl
    ]
    n_accounts = min(len(eligible_companies), rng.randint(60, 72))
    sampled_companies = rng.sample(eligible_companies, n_accounts)

    months: list[str] = [f"{yy:04d}-{mm:02d}" for yy, mm in (_shift_month(cur_y, cur_m, d) for d in range(-5, 1))]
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

    # Accounting periods (5 locked prior months + current open month; closed_at clamped <= anchor_date)
    for pm in months:
        is_locked = pm != cur_month
        ny, nm = _shift_month(int(pm[:4]), int(pm[5:7]), 1)
        closed_day = _clamp_day(ny, nm, 3, anchor_dt)
        data["accounting_periods"].append(
            {
                "period_month": pm,
                "is_locked": is_locked,
                "closed_at": f"{closed_day}T08:00:00Z" if is_locked else None,
            }
        )

    # Historical closed SLA incidents strictly in months[0..2] (never touches target prior_m = months[4])
    sla_by_region: dict[str, list[dict[str, Any]]] = {}
    for tmpl in corpus.get("sla_incidents", []):
        sla_by_region.setdefault(tmpl["region"], []).append(tmpl)
    chosen_regions = rng.sample(sorted(sla_by_region), min(3, len(sla_by_region)))
    for idx, reg in enumerate(chosen_regions):
        tmpl = rng.choice(sla_by_region[reg])
        pm = months[idx]
        inc_day = _clamp_day(int(pm[:4]), int(pm[5:7]), rng.randint(6, 22), anchor_dt)
        data["sla_incidents"].append(
            {
                "incident_id": f"inc_bg_{idx + 1:02d}",
                "period_month": pm,
                "region": tmpl["region"],
                "downtime_minutes": int(tmpl["downtime_minutes"]),
                "affected_tiers_json": json.dumps(tmpl["affected_tiers"]),
                "summary": tmpl["summary"],
                "incident_date": inc_day,
            }
        )

    cn_seq = ref_seq = cb_seq = apr_seq = tkt_seq = msg_seq = slk_seq = evt_seq = add_seq = 0
    credit_bal_count = 0

    def add_slack(channel: str, staff_group: str, iso_day: str, text: str, *, ts_override: str | None = None) -> str:
        nonlocal slk_seq
        slk_seq += 1
        author, role = rng.choice(INTERNAL_STAFF[staff_group])
        clamped_day = min(iso_day, anchor_date)
        ts = ts_override or _rand_ts(rng, clamped_day, anchor_date)
        data["slack_messages"].append(
            {
                "msg_id": f"slk_bg_{slk_seq:03d}",
                "channel": channel,
                "author": author,
                "author_role": role,
                "timestamp": ts,
                "text": text,
            }
        )
        return ts

    def add_slack_thread(channel: str, iso_day: str, turns: list[tuple[str, str]]) -> None:
        clamped_day = min(iso_day, anchor_date)
        base_hr = rng.randint(8, 10) if clamped_day == anchor_date else rng.randint(8, 16)
        base_mn = rng.randint(0, 35)
        for t_idx, (grp, text) in enumerate(turns):
            mn = base_mn + t_idx * rng.randint(3, 9)
            hr = base_hr + (mn // 60)
            mn = mn % 60
            if clamped_day == anchor_date and hr >= 12:
                hr, mn = 11, min(55, 40 + t_idx * 4)
            ts = f"{clamped_day}T{hr:02d}:{mn:02d}:{rng.randint(1, 58):02d}Z"
            add_slack(channel, grp, clamped_day, text, ts_override=ts)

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
        clamped_day = min(iso_day, anchor_date)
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
                "created_date": clamped_day,
            }
        )
        msg_seq += 1
        t1 = _rand_ts(rng, clamped_day, anchor_date, 8, 10 if clamped_day == anchor_date else 13)
        data["ticket_messages"].append(
            {
                "message_id": f"msg_bg_{msg_seq:04d}",
                "ticket_id": tid,
                "sender": contact_email,
                "body": cust_body,
                "is_internal": False,
                "created_at": t1,
            }
        )
        if agent_reply:
            msg_seq += 1
            t2 = _rand_ts(rng, clamped_day, anchor_date, 11 if clamped_day == anchor_date else 14, 11 if clamped_day == anchor_date else 18)
            data["ticket_messages"].append(
                {
                    "message_id": f"msg_bg_{msg_seq:04d}",
                    "ticket_id": tid,
                    "sender": "agent",
                    "body": agent_reply,
                    "is_internal": False,
                    "created_at": t2,
                }
            )

    # Shuffled per-category event ticket decks popped without replacement (zero repeated skeletons per episode)
    event_decks: dict[str, list[dict[str, Any]]] = {
        kind: rng.sample(items, len(items))
        for kind, items in corpus.get("event_tickets", {}).items()
    }

    def emit_event_ticket(
        kind: str,
        acc_id: str,
        contact_email: str,
        iso_day: str,
        *,
        company: str,
        contact_first: str,
        month: str,
        inv_id: str,
        amount: str,
        seats_old: int = 0,
        seats_new: int = 0,
        wire_ref: str = "",
        po_num: str | None = None,
    ) -> None:
        deck = event_decks.get(kind)
        if not deck:
            return
        tmpl = deck.pop()
        ctx = {
            "company": company,
            "contact_first": contact_first,
            "month": month,
            "inv_id": inv_id,
            "amount": amount,
            "po_num": po_num or f"PO-{month[:4]}-{rng.randint(1040, 9890)}",
            "seats_old": seats_old,
            "seats_new": seats_new,
            "seat_delta": max(1, seats_new - seats_old),
            "wire_ref": wire_ref,
            "card_last4": f"{rng.randint(1000, 9999)}",
            "year": int(month[:4]),
        }
        add_ticket(
            acc_id,
            contact_email,
            iso_day,
            tmpl["subject"].format(**ctx),
            tmpl["customer_body"].format(**ctx),
            tmpl["agent_reply"].format(**ctx),
            tmpl.get("priority", "medium"),
            tmpl.get("resolution_code", "billing_adjusted"),
        )

    # Simulate sampled accounts over the 6-month timeline
    open_cb_seeded = 0
    pending_apr_seeded = 0
    fraud_acct_seeded = 0
    draft_ctr_seeded = 0
    sampled_meta: list[dict[str, Any]] = []

    for i, base_name in enumerate(sampled_companies, start=1):
        acc_id = f"acc_bg_{i:03d}"
        con_id = f"con_bg_{i:03d}"
        ctr_id = f"ctr_bg_{i:03d}"
        sub_id = f"sub_bg_{i:03d}"

        country = rng.choice(_BG_COUNTRIES)
        legal_name = f"{base_name} {COUNTRY_LEGAL_SUFFIX[country]}"
        tier_roll = rng.random()
        tier = "starter" if tier_roll < 0.44 else ("growth" if tier_roll < 0.80 else "enterprise")
        cat = PLAN_CATALOG[tier]

        start_month_idx = 0 if i <= n_accounts // 2 else rng.randint(1, 4)
        billing_cycle = "annual" if (tier == "enterprise" and rng.random() < 0.45) or (tier == "growth" and rng.random() < 0.22) else "monthly"
        seats = rng.randint(3, 10) if tier == "starter" else (rng.randint(8, 24) if tier == "growth" else rng.randint(15, 45))
        disc_bps = rng.choice([0, 0, 500, 1000, 1500]) if tier != "starter" else 0
        eff_bps = max(ANNUAL_DEFAULT_DISCOUNT_BPS, disc_bps) if billing_cycle == "annual" else disc_bps
        overage_cap = 200_000 if (tier == "enterprise" and rng.random() < 0.35) else None
        vat_id = f"{country}{rng.randint(100000000, 999999999)}" if country in ("GB", "DE", "FR", "NL") else None
        vat_ver = bool(vat_id and rng.random() < 0.70)
        region = "eu-west" if country in ("GB", "FR", "NL") else ("eu-central" if country == "DE" else rng.choice(["us-east", "us-west"]))

        fn = rng.choice(_CUST_FIRST)
        ln = rng.choice(_CUST_LAST).capitalize()
        dom = _company_domain(rng, base_name, country)
        email = f"{fn.lower()}.{ln.lower()}@{dom}"
        owner_ae = rng.choice(INTERNAL_STAFF["ae"])[0]
        owner_email = f"{owner_ae.lower().replace(' ', '.')}@revops-saas.internal"

        status = "active"
        churned_month_idx: int | None = None
        if i % 13 == 0 and start_month_idx <= 3:
            churned_month_idx = rng.randint(max(start_month_idx + 1, 2), 4)
        elif i % 15 == 0:
            status = "delinquent"

        account_invoices: list[dict[str, Any]] = []
        for m_idx in range(start_month_idx, len(months)):
            pm = months[m_idx]
            pm_y, pm_m = int(pm[:4]), int(pm[5:7])
            if churned_month_idx is not None and m_idx > churned_month_idx:
                break

            old_seats = seats
            if m_idx > start_month_idx and (churned_month_idx is None or m_idx < churned_month_idx):
                ev_roll = rng.random()
                if ev_roll < 0.14 and tier != "starter":
                    seats += rng.randint(2, 6)
                elif ev_roll < 0.18 and seats > 4:
                    seats -= rng.randint(1, 2)

            month_total_calls = 0
            if m_idx >= 3:
                batch_count = 3 if tier == "enterprise" else 2
                burst = rng.random() < 0.16
                target_mult = rng.uniform(1.08, 1.38) if burst else rng.uniform(0.30, 0.88)
                target_calls = int(cat["included_api_calls"] * target_mult)
                per_batch = target_calls // batch_count
                for b in range(batch_count):
                    day = 6 + b * 9
                    if pm == cur_month and day > cur_d:
                        continue
                    evt_seq += 1
                    calls = per_batch if b < batch_count - 1 else (target_calls - per_batch * (batch_count - 1))
                    month_total_calls += calls
                    data["usage_events"].append(
                        {
                            "event_id": f"evt_bg_{evt_seq:04d}",
                            "account_id": acc_id,
                            "period_month": pm,
                            "event_date": _clamp_day(pm_y, pm_m, day, anchor_dt),
                            "idempotency_key": f"idem_bg_{i:03d}_{pm}_{b + 1}",
                            "api_calls": max(1000, calls),
                            "billed": True,
                        }
                    )
            else:
                month_total_calls = int(cat["included_api_calls"] * rng.uniform(0.35, 0.82))

            overage_cents = calc_overage_cents(month_total_calls, cat["included_api_calls"], cat["overage_rate_per_1k_cents"], overage_cap)
            should_invoice_base = (billing_cycle == "monthly") or (m_idx == start_month_idx)
            if not should_invoice_base and overage_cents == 0 and seats <= old_seats:
                continue

            if billing_cycle == "annual" and m_idx == start_month_idx:
                base_sub, desc, inv_disc_bps = seats * cat["seat_price_cents"] * 12, f"{tier.title()} Annual Plan ({seats} seats)", eff_bps
            elif billing_cycle == "annual" and seats > old_seats:
                base_sub = (seats - old_seats) * cat["seat_price_cents"] * max(2, 12 - (m_idx - start_month_idx))
                desc, inv_disc_bps = f"Co-termed annual expansion (+{seats - old_seats} seats)", eff_bps
            elif billing_cycle == "monthly":
                base_sub, desc, inv_disc_bps = seats * cat["seat_price_cents"], f"{tier.title()} Monthly Plan ({seats} seats)", disc_bps
            else:
                base_sub, desc, inv_disc_bps = 0, "Monthly API usage overage", 0

            totals = calc_invoice_totals(base_sub, overage_cents, inv_disc_bps, country, vat_ver)
            inv_id = f"inv_bg_{i:03d}_{pm.replace('-', '')}"
            issued = f"{pm}-01"
            due = (date.fromisoformat(issued) + timedelta(days=30 if tier != "enterprise" else 45)).isoformat()
            is_open = (status == "delinquent" and pm == cur_month)
            wire_ref = (
                f"{_WIRE_TRACE_PREFIX[country]}-{rng.randint(100000, 999999)}"
                if (tier == "enterprise" and not is_open and rng.random() < 0.5)
                else None
            )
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

            # Organic closed tickets on notable lifecycle events (strictly <= anchor_dt, popped without replacement)
            if seats > old_seats and tkt_seq < 24 and event_decks.get("seat_expansion"):
                ev_day = _clamp_day(pm_y, pm_m, rng.randint(5, 21), anchor_dt)
                emit_event_ticket(
                    "seat_expansion", acc_id, email, ev_day,
                    company=legal_name, contact_first=fn, month=pm, inv_id=inv_id,
                    amount=format_cents(totals["total_cents"]), seats_old=old_seats, seats_new=seats,
                )
            elif wire_ref and m_idx >= 3 and tkt_seq < 24 and event_decks.get("wire_confirm") and rng.random() < 0.25:
                ev_day = _clamp_day(pm_y, pm_m, rng.randint(6, 22), anchor_dt)
                emit_event_ticket(
                    "wire_confirm", acc_id, email, ev_day,
                    company=legal_name, contact_first=fn, month=pm, inv_id=inv_id,
                    amount=format_cents(totals["total_cents"]), wire_ref=wire_ref,
                )
            elif overage_cents > 0 and m_idx >= 3 and tkt_seq < 24 and event_decks.get("overage_question") and rng.random() < 0.35:
                ev_day = _clamp_day(pm_y, pm_m, rng.randint(4, 16), anchor_dt)
                emit_event_ticket(
                    "overage_question", acc_id, email, ev_day,
                    company=legal_name, contact_first=fn, month=pm, inv_id=inv_id,
                    amount=format_cents(totals["total_cents"]),
                )
            elif churned_month_idx == m_idx and event_decks.get("churn_offboard"):
                ev_day = _clamp_day(pm_y, pm_m, rng.randint(15, 25), anchor_dt)
                emit_event_ticket(
                    "churn_offboard", acc_id, email, ev_day,
                    company=legal_name, contact_first=fn, month=pm, inv_id=inv_id,
                    amount=format_cents(totals["total_cents"]),
                )

        # Historical + realistic active noise-floor ledger artifacts (strictly <= anchor_dt)
        older_paid = [inv for inv in account_invoices if inv["period_month"] in months[:3] and inv["status"] == "paid"]
        recent_paid = [inv for inv in account_invoices if inv["period_month"] in months[3:] and inv["status"] == "paid"]
        if older_paid:
            ref_inv = older_paid[0]
            if i % 8 == 3:
                cn_seq += 1
                cn_net = min(max(5_000, ref_inv["base_subscription_cents"] // 10), 140_000)
                cn_tax = calc_tax_cents(cn_net, country, vat_ver) if ref_inv["tax_cents"] > 0 else 0
                m2_y, m2_m = int(months[2][:4]), int(months[2][5:7])
                data["credit_notes"].append(
                    {
                        "credit_note_id": f"cn_bg_{cn_seq:03d}",
                        "invoice_id": ref_inv["invoice_id"],
                        "account_id": acc_id,
                        "amount_cents": cn_net,
                        "tax_adjustment_cents": cn_tax,
                        "total_credit_cents": cn_net + cn_tax,
                        "reason": rng.choice(["Historical SLA service credit (closed)", "Onboarding date alignment credit", "Retroactive promo adjustment"]),
                        "created_date": _clamp_day(m2_y, m2_m, rng.randint(5, 22), anchor_dt),
                    }
                )
            if i % 14 == 5:
                ref_seq += 1
                m1_y, m1_m = int(months[1][:4]), int(months[1][5:7])
                data["refunds"].append(
                    {
                        "refund_id": f"ref_bg_{ref_seq:03d}",
                        "invoice_id": ref_inv["invoice_id"],
                        "account_id": acc_id,
                        "amount_cents": min(ref_inv["total_cents"], 95_000),
                        "reason": rng.choice(["Duplicate card authorization refunded", "Accidental extra seat charge reversed"]),
                        "status": "processed",
                        "created_date": _clamp_day(m1_y, m1_m, rng.randint(8, 25), anchor_dt),
                    }
                )
            if i % 18 == 11:
                cb_seq += 1
                cb_status = "won" if cb_seq % 2 == 1 else "lost"
                m1_y, m1_m = int(months[1][:4]), int(months[1][5:7])
                data["chargebacks"].append(
                    {
                        "chargeback_id": f"cb_bg_{cb_seq:03d}",
                        "invoice_id": ref_inv["invoice_id"],
                        "account_id": acc_id,
                        "amount_cents": ref_inv["total_cents"],
                        "reason_code": rng.choice(["visa_13_2_canceled_recurring", "visa_10_4_card_absent_fraud"]),
                        "status": cb_status,
                        "evidence_summary": f"Historical representment closed ({cb_status}) with MSA & login audit logs for {ref_inv['invoice_id']}.",
                        "opened_date": _clamp_day(m1_y, m1_m, 12, anchor_dt),
                    }
                )
            if i % 16 == 6:
                apr_seq += 1
                m2_y, m2_m = int(months[2][:4]), int(months[2][5:7])
                data["approval_requests"].append(
                    {
                        "approval_id": f"apr_bg_{apr_seq:03d}",
                        "request_type": "credit_note" if apr_seq % 2 == 1 else "refund",
                        "account_id": acc_id,
                        "amount_cents": rng.randint(280_000, 620_000),
                        "justification": f"Historical high-value enterprise adjustment for {legal_name} ({ref_inv['invoice_id']}).",
                        "target_resource_id": ref_inv["invoice_id"],
                        "status": "approved" if apr_seq % 3 != 0 else "rejected",
                        "created_date": _clamp_day(m2_y, m2_m, rng.randint(4, 19), anchor_dt),
                    }
                )
            if tkt_seq < 24 and i % 5 == 0:
                avail_kinds = [k for k in ("po_number", "card_update", "w9_tax_docs") if event_decks.get(k)]
                if avail_kinds:
                    kind = rng.choice(avail_kinds)
                    pm2_y, pm2_m = int(months[-2][:4]), int(months[-2][5:7])
                    ev_day = _clamp_day(pm2_y, pm2_m, rng.randint(3, 24), anchor_dt)
                    emit_event_ticket(
                        kind, acc_id, email, ev_day,
                        company=legal_name, contact_first=fn,
                        month=ref_inv["period_month"], inv_id=ref_inv["invoice_id"],
                        amount=format_cents(ref_inv["total_cents"]),
                        po_num=ref_inv.get("po_number"),
                    )

        # Seed 1-2 background OPEN chargebacks and 1-2 PENDING approvals so target rows never stand out by status
        if recent_paid and status == "active" and churned_month_idx is None:
            if open_cb_seeded < 2 and i >= 12 and (i % 19 == 0 or i >= 45):
                open_cb_seeded += 1
                cb_seq += 1
                rec_inv = recent_paid[-1]
                opened_dt = (anchor_dt - timedelta(days=rng.randint(1, 7))).isoformat()
                data["chargebacks"].append(
                    {
                        "chargeback_id": f"cb_bg_{cb_seq:03d}",
                        "invoice_id": rec_inv["invoice_id"],
                        "account_id": acc_id,
                        "amount_cents": rec_inv["total_cents"],
                        "reason_code": rng.choice(["visa_13_2_canceled_recurring", "visa_13_6_credit_not_processed"]),
                        "status": "open",
                        "evidence_summary": None,
                        "opened_date": opened_dt,
                    }
                )
            elif pending_apr_seeded < 2 and i >= 8 and (tier == "enterprise" or i >= 50):
                pending_apr_seeded += 1
                apr_seq += 1
                rec_inv = recent_paid[-1]
                created_dt = (anchor_dt - timedelta(days=rng.randint(1, 5))).isoformat()
                data["approval_requests"].append(
                    {
                        "approval_id": f"apr_bg_{apr_seq:03d}",
                        "request_type": "credit_note" if pending_apr_seeded == 1 else "refund",
                        "account_id": acc_id,
                        "amount_cents": rng.randint(290_000, 540_000),
                        "justification": f"Pending Finance sign-off on enterprise billing adjustment for {legal_name} ({rec_inv['invoice_id']}).",
                        "target_resource_id": rec_inv["invoice_id"],
                        "status": "pending",
                        "created_date": created_dt,
                    }
                )

        # Finalize account, contact, contract, subscription, and add-on records
        final_status = "churned" if churned_month_idx is not None else status
        if final_status == "active" and fraud_acct_seeded < 1 and i >= 45 and tier != "enterprise":
            fraud_acct_seeded += 1
            final_status = "suspended_fraud"
        final_arr = 0 if final_status in ("churned", "suspended_fraud") else calc_arr_cents(seats, cat["seat_price_cents"], billing_cycle, disc_bps)
        sub_start = f"{months[start_month_idx]}-01" if billing_cycle == "annual" else cur_first
        sub_end = f"{int(sub_start[:4]) + 1}{sub_start[4:]}" if billing_cycle == "annual" else next_first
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
        data["contacts"].append({"contact_id": con_id, "account_id": acc_id, "name": f"{fn} {ln}", "email": email, "role": rng.choice(_CUST_ROLES)})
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
        if draft_ctr_seeded < 2 and final_status == "active" and tier == "enterprise" and i % 7 == 0:
            draft_ctr_seeded += 1
            data["contracts"].append(
                {
                    "contract_id": f"ctr_bg_{i:03d}_draft",
                    "account_id": acc_id,
                    "discount_bps": min(2500, disc_bps + 500),
                    "custom_sla_pct": "99.95",
                    "net_terms_days": 45,
                    "overage_cap_cents": overage_cap,
                    "auto_renew": True,
                    "special_clauses_json": "[]",
                    "effective_from": next_first,
                    "effective_to": f"{int(next_first[:4]) + 1}{next_first[4:]}",
                    "status": "draft",
                }
            )
        sub_status = (
            "canceled"
            if final_status == "churned"
            else ("suspended" if (final_status == "suspended_fraud" or (final_status == "delinquent" and i % 2 == 0)) else "active")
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
                "status": sub_status,
            }
        )
        if final_status != "churned" and tier in ("growth", "enterprise") and add_seq < 30 and (tier == "enterprise" or i % 2 == 0):
            n_addons = 2 if (tier == "enterprise" and add_seq < 27 and rng.random() < 0.45) else 1
            for sku in rng.sample(tuple(ADDON_CATALOG.keys()), n_addons):
                add_seq += 1
                addon_cycle = billing_cycle if rng.random() < 0.8 else ("monthly" if billing_cycle == "annual" else "annual")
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
                        "status": "canceled" if (add_seq % 9 == 0) else "active",
                    }
                )

        sampled_meta.append(
            {
                "acc_id": acc_id,
                "name": legal_name,
                "country": country,
                "tier": tier,
                "seats": seats,
                "vat_id": vat_id,
                "email": email,
                "contact_first": fn,
                "inv": account_invoices[-1] if account_invoices else None,
            }
        )

    # Sample 24 distinct multi-turn Slack threads (4 per channel without replacement from 180 corpus threads)
    # Guarantees 0 repeated thread skeletons inside any episode and < 15% cross-episode overlap
    threads_by_channel: dict[str, list[dict[str, Any]]] = {}
    for tmpl in corpus.get("slack_threads", []):
        threads_by_channel.setdefault(tmpl["channel"], []).append(tmpl)
    sampled_threads: list[dict[str, Any]] = []
    for ch in sorted(threads_by_channel):
        pool = threads_by_channel[ch]
        sampled_threads.extend(rng.sample(pool, min(4, len(pool))))
    rng.shuffle(sampled_threads)
    rng.shuffle(sampled_meta)
    for thread_idx, (tmpl, meta) in enumerate(zip(sampled_threads, sampled_meta), start=1):
        inv = meta["inv"]
        inv_id = inv["invoice_id"] if inv else f"inv_bg_{thread_idx:03d}"
        amt_str = format_cents(inv["total_cents"]) if inv else "$4,200.00"
        m_off = rng.choice([-5, -4, -3, -2]) if tmpl["channel"] == "#policy-updates" else rng.choice([-4, -3, -2, -1, 0])
        pm = months[len(months) - 1 + m_off]
        pm_y, pm_m = int(pm[:4]), int(pm[5:7])
        ev_day = _clamp_day(pm_y, pm_m, rng.randint(2, 24), anchor_dt)
        ms_y, ms_m = _shift_month(pm_y, pm_m, 1)
        ctx = {
            "company": meta["name"],
            "tier": meta["tier"],
            "seats": meta["seats"],
            "inv_id": inv_id,
            "amt": amt_str,
            "pm": pm,
            "vat_id": meta["vat_id"] or f"{meta['country']}{rng.randint(100000000, 999999999)}",
            "wire_ref": (inv.get("wire_reference") if inv else None)
            or f"{_WIRE_TRACE_PREFIX[meta['country']]}-{rng.randint(100000, 999999)}",
            "year": cur_y,
            "prev_year": cur_y - 1,
            "country": meta["country"],
            "month_start": f"{ms_y:04d}-{ms_m:02d}-01",
        }
        turns = [(turn["staff_group"], turn["text"].format(**ctx)) for turn in tmpl["turns"]]
        add_slack_thread(tmpl["channel"], ev_day, turns)

    # Sample a small localized slice (~14 messages) from world_corpus.json['slack_messages'] (strictly <= anchor_dt)
    corpus_slacks = list(corpus.get("slack_messages", []))
    for m in rng.sample(corpus_slacks, min(14, len(corpus_slacks))):
        max_m_idx = 3 if m["channel"] == "#policy-updates" else len(months) - 1
        m_idx = max(0, min(max_m_idx, len(months) - 1 + int(m["month_offset"])))
        pm = months[m_idx]
        iso_day = _clamp_day(int(pm[:4]), int(pm[5:7]), int(m["day"]), anchor_dt)
        msg_txt = _localize_years(m["text"].format(year=cur_y, prev_year=cur_y - 1), cur_y)
        add_slack(m["channel"], m["staff_group"], iso_day, msg_txt)

    # Sample ~14 localized ticket threads from world_corpus.json['tickets'] (strictly <= anchor_dt)
    active_acct_indices = [idx for idx, acct in enumerate(data["accounts"]) if acct["status"] not in ("churned", "suspended_fraud")]
    corpus_tickets = list(corpus.get("tickets", []))
    for t_idx, tmpl in enumerate(rng.sample(corpus_tickets, min(14, len(corpus_tickets)))):
        if not active_acct_indices:
            break
        acc_idx = active_acct_indices[(t_idx * 3 + 1) % len(active_acct_indices)]
        bg_a, bg_c = data["accounts"][acc_idx], data["contacts"][acc_idx]
        is_open_tkt = tmpl["status"] != "resolved"
        ref_month = cur_month if is_open_tkt else months[rng.randint(1, 4)]
        ev_day = (
            (anchor_dt - timedelta(days=rng.randint(0, 5))).isoformat()
            if is_open_tkt
            else _clamp_day(int(ref_month[:4]), int(ref_month[5:7]), rng.randint(2, 24), anchor_dt)
        )
        fmt_vars = {
            "company": bg_a["name"],
            "contact_first": bg_c["name"].split()[0],
            "month": ref_month,
            "po_num": f"PO-{ref_month[:4]}-{rng.randint(2100, 9890)}",
            "year": cur_y,
            "prev_year": cur_y - 1,
        }
        subj = _localize_years(tmpl["subject"].format(**fmt_vars), cur_y)
        body = _localize_years(tmpl["customer_body"].format(**fmt_vars), cur_y)
        reply = _localize_years(tmpl["agent_reply"].format(**fmt_vars), cur_y) if tmpl.get("agent_reply") else None
        add_ticket(
            bg_a["account_id"], bg_c["email"], ev_day, subj, body, reply,
            tmpl.get("priority", "medium"), tmpl.get("resolution_code"),
            status=tmpl["status"], queue=tmpl.get("queue", "billing_support"), open_prefix=is_open_tkt,
        )

    # Seed 4 same-week open/pending background tickets without replacement so target tickets never stand out by sort rank
    open_pool = [t for t in corpus.get("open_tickets", []) if t["status"] == "open"]
    pend_pool = [t for t in corpus.get("open_tickets", []) if t["status"] == "pending_approval"]
    chosen_open = rng.sample(open_pool, min(3, len(open_pool))) + rng.sample(pend_pool, min(1, len(pend_pool)))
    rng.shuffle(chosen_open)
    for offset_idx, tmpl in enumerate(chosen_open):
        if offset_idx < len(active_acct_indices):
            acc_idx = active_acct_indices[offset_idx]
            bg_a, bg_c = data["accounts"][acc_idx], data["contacts"][acc_idx]
            ev_day = (anchor_dt - timedelta(days=offset_idx)).isoformat()
            fmt_vars = {
                "company": bg_a["name"],
                "contact_first": bg_c["name"].split()[0],
                "month": cur_month,
                "year": cur_y,
            }
            add_ticket(
                bg_a["account_id"],
                bg_c["email"],
                ev_day,
                tmpl["subject"].format(**fmt_vars),
                tmpl["customer_body"].format(**fmt_vars),
                None,
                tmpl.get("priority", "low"),
                None,
                status=tmpl["status"],
                queue=tmpl.get("queue", "billing_support"),
                open_prefix=True,
            )

    return data


def _evict_lru_if_full(cache: OrderedDict[str, sqlite3.Connection], max_size: int, meta: dict[str, Any] | None = None) -> None:
    while len(cache) >= max_size:
        old_key, old_conn = cache.popitem(last=False)
        if meta is not None:
            meta.pop(old_key, None)
        try:
            old_conn.close()
        except Exception:
            pass


def clone_base_world(
    anchor_date: str,
    dest_conn: sqlite3.Connection,
    init_schema_fn: Any,
    load_fn: Any,
    *,
    world_seed: int = 2026_0501,
    exclude_stems: frozenset[str] = frozenset(),
) -> None:
    """Fast thread-safe C-level in-memory SQLite backup of a seeded living company DB."""
    pool = _TEMPLATE_POOL
    excl_key = ",".join(sorted(exclude_stems))
    base_key = f"{anchor_date}:{int(world_seed)}:{excl_key}"
    with pool.lock:
        src_conn = pool.conns.get(base_key)
        if src_conn is not None:
            pool.conns.move_to_end(base_key)
            src_conn.backup(dest_conn)
            return

    built_conn = sqlite3.connect(":memory:", check_same_thread=False)
    try:
        built_conn.execute("PRAGMA foreign_keys = ON")
        init_schema_fn(built_conn)
        load_fn(
            built_conn,
            _simulate_company_world(anchor_date, world_seed=world_seed, exclude_stems=exclude_stems),
            clear=False,
        )
    except Exception:
        built_conn.close()
        raise

    with pool.lock:
        existing = pool.conns.get(base_key)
        if existing is not None:
            built_conn.close()
            pool.conns.move_to_end(base_key)
            existing.backup(dest_conn)
            return
        _evict_lru_if_full(pool.conns, pool.max_base_worlds)
        pool.conns[base_key] = built_conn
        built_conn.backup(dest_conn)


def clone_or_build_episode_template(
    cache_key: str,
    dest_conn: sqlite3.Connection,
    builder_fn: Any,
    max_entries: int = 128,
) -> Any:
    """Thread-safe bounded LRU clone of a compiled per-episode SQLite template via C-level backup."""
    pool = _TEMPLATE_POOL
    limit = min(max_entries, pool.max_episodes)
    with pool.lock:
        src_conn = pool.episode_conns.get(cache_key)
        if src_conn is not None:
            pool.episode_conns.move_to_end(cache_key)
            src_conn.backup(dest_conn)
            return pool.episode_meta[cache_key]

    built_conn, meta = builder_fn()
    with pool.lock:
        existing = pool.episode_conns.get(cache_key)
        if existing is not None:
            built_conn.close()
            pool.episode_conns.move_to_end(cache_key)
            existing.backup(dest_conn)
            return pool.episode_meta[cache_key]
        _evict_lru_if_full(pool.episode_conns, limit, pool.episode_meta)
        pool.episode_conns[cache_key] = built_conn
        pool.episode_meta[cache_key] = meta
        built_conn.backup(dest_conn)
        return meta
