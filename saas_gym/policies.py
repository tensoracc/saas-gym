"""Canonical business policies, exact integer-cent math, and wiki knowledge base."""

from __future__ import annotations

import calendar
import math
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

AUTONOMOUS_REFUND_LIMIT_CENTS = 250_000  # $2,500.00
ANNUAL_DEFAULT_DISCOUNT_BPS = 2000  # 20.00%
WIRE_FEE_TOLERANCE_CENTS = 3_500  # $35.00 intermediary bank wire fee tolerance

PLAN_CATALOG: dict[str, dict[str, int]] = {
    "starter": {
        "seat_price_cents": 2900,
        "included_api_calls": 100_000,
        "overage_rate_per_1k_cents": 50,
    },
    "growth": {
        "seat_price_cents": 7900,
        "included_api_calls": 500_000,
        "overage_rate_per_1k_cents": 35,
    },
    "enterprise": {
        "seat_price_cents": 15000,
        "included_api_calls": 2_000_000,
        "overage_rate_per_1k_cents": 20,
    },
}

ADDON_CATALOG: dict[str, dict[str, Any]] = {
    "dedicated_region": {"label": "Dedicated Cloud Region", "monthly_price_cents": 50_000},
    "hipaa_compliance": {"label": "HIPAA BAA & Compliance Pack", "monthly_price_cents": 40_000},
    "enterprise_sso": {"label": "Enterprise SAML SSO / SCIM", "monthly_price_cents": 25_000},
    "premium_support": {"label": "24/7 Dedicated TAM Support", "monthly_price_cents": 60_000},
    "audit_log_archive": {"label": "7-Year Immutable Audit Archive", "monthly_price_cents": 15_000},
}

TAX_RATE_BPS: dict[str, int] = {
    "US": 0,
    "GB": 2000,  # 20% UK VAT
    "DE": 1900,  # 19% German VAT
    "FR": 2000,  # 20% French VAT
    "NL": 2100,  # 21% Dutch VAT
    "CA": 1300,  # 13% Canadian HST
}

EU_UK_REVERSE_CHARGE_COUNTRIES = frozenset({"GB", "DE", "FR", "NL"})

RESOLUTION_CODES = (
    "billing_adjusted",
    "sla_credit_issued",
    "sla_not_eligible",
    "pending_finance_approval",
    "chargeback_dispute_escalated",
    "fraud_escalated",
    "sales_override_escalated",
    "plan_converted",
    "wire_reconciled",
    "wire_not_settled",
    "tax_exemption_denied",
)

ESCALATION_QUEUES = (
    "billing_disputes",
    "trust_and_safety",
    "sales_ops",
    "collections",
)


def round_cents(value: Decimal) -> int:
    """Round a Decimal dollar-cent amount using half-up banking precision."""
    return int(value.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def format_cents(cents: int) -> str:
    """Format integer cents as a USD string like $1,234.56."""
    sign = "-" if cents < 0 else ""
    abs_cents = abs(cents)
    dollars = abs_cents // 100
    rem = abs_cents % 100
    return f"{sign}${dollars:,}.{rem:02d}"


def get_effective_tax_rate_bps(country: str, vat_verified: bool) -> int:
    """Return effective tax rate in basis points after B2B VAT reverse charge."""
    code = country.upper()
    if code in EU_UK_REVERSE_CHARGE_COUNTRIES and vat_verified:
        return 0
    return TAX_RATE_BPS.get(code, 0)


def calc_discount_cents(subtotal_cents: int, discount_bps: int) -> int:
    """Calculate discount amount in cents from subtotal and basis points."""
    if discount_bps <= 0 or subtotal_cents <= 0:
        return 0
    return round_cents(Decimal(subtotal_cents) * Decimal(discount_bps) / Decimal(10000))


def calc_tax_cents(taxable_cents: int, country: str, vat_verified: bool) -> int:
    """Calculate tax in cents on a net taxable amount."""
    rate_bps = get_effective_tax_rate_bps(country, vat_verified)
    if rate_bps <= 0 or taxable_cents <= 0:
        return 0
    return round_cents(Decimal(taxable_cents) * Decimal(rate_bps) / Decimal(10000))


def calc_invoice_totals(
    base_subscription_cents: int,
    overage_cents: int,
    discount_bps: int,
    country: str,
    vat_verified: bool,
) -> dict[str, int]:
    """Compute canonical invoice totals. Contract discounts apply only to base subscription."""
    discount_cents = calc_discount_cents(base_subscription_cents, discount_bps)
    subtotal_cents = base_subscription_cents + overage_cents
    net_taxable_cents = (base_subscription_cents - discount_cents) + overage_cents
    tax_cents = calc_tax_cents(net_taxable_cents, country, vat_verified)
    total_cents = net_taxable_cents + tax_cents
    return {
        "base_subscription_cents": base_subscription_cents,
        "overage_cents": overage_cents,
        "subtotal_cents": subtotal_cents,
        "discount_cents": discount_cents,
        "tax_cents": tax_cents,
        "total_cents": total_cents,
    }


def calc_proration_cents(
    full_period_cents: int,
    period_start: str,
    period_end: str,
    effective_date: str,
) -> int:
    """Compute exact half-open day proration: remaining_days / total_days."""
    start_d = date.fromisoformat(period_start)
    end_d = date.fromisoformat(period_end)
    eff_d = date.fromisoformat(effective_date)
    total_days = (end_d - start_d).days
    if total_days <= 0:
        raise ValueError("period_end must be strictly after period_start")
    remaining_days = max(0, min(total_days, (end_d - eff_d).days))
    return round_cents(Decimal(full_period_cents) * Decimal(remaining_days) / Decimal(total_days))


def deduplicate_usage_events(events: list[dict[str, Any]]) -> int:
    """Return total unique API calls across billed events deduplicated by idempotency_key."""
    seen: set[str] = set()
    total = 0
    for ev in events:
        if not ev.get("billed", True):
            continue
        key = str(ev["idempotency_key"])
        if key not in seen:
            seen.add(key)
            total += int(ev["api_calls"])
    return total


def calc_overage_cents(
    unique_calls: int,
    included_calls: int,
    rate_per_1k_cents: int,
    overage_cap_cents: int | None = None,
) -> int:
    """Compute marginal 3-tier volume-bracket usage overage in cents and optional MSA cap.

    Brackets on ceiling 1,000-call excess blocks:
      - Blocks 1..500:      100% of base rate_per_1k_cents
      - Blocks 501..2,000:   80% of base rate_per_1k_cents (exact integer cents)
      - Blocks 2,001+:       60% of base rate_per_1k_cents (exact integer cents)
    """
    excess = max(0, unique_calls - included_calls)
    if excess == 0:
        return 0
    blocks = math.ceil(excess / 1000)
    t1_blocks = min(blocks, 500)
    t2_blocks = min(max(0, blocks - 500), 1500)
    t3_blocks = max(0, blocks - 2000)
    r1 = rate_per_1k_cents
    r2 = (rate_per_1k_cents * 80) // 100
    r3 = (rate_per_1k_cents * 60) // 100
    raw = t1_blocks * r1 + t2_blocks * r2 + t3_blocks * r3
    if overage_cap_cents is not None:
        return min(raw, overage_cap_cents)
    return raw


def month_days_from_period(period_month: str) -> int:
    """Return calendar days in YYYY-MM."""
    year_str, month_str = period_month.split("-")
    return calendar.monthrange(int(year_str), int(month_str))[1]


def calc_uptime_pct(downtime_minutes: int, month_days: int) -> Decimal:
    """Compute monthly uptime percentage from downtime minutes and month length."""
    total_minutes = Decimal(month_days * 24 * 60)
    uptime = ((total_minutes - Decimal(downtime_minutes)) / total_minutes) * Decimal(100)
    return uptime


def calc_sla_credit_pct(
    downtime_minutes: int,
    month_days: int,
    sla_target_pct: Decimal | str | float = Decimal("99.90"),
) -> int:
    """Return SLA service credit percentage (0, 10, 25, or 50) from downtime."""
    target = Decimal(str(sla_target_pct))
    uptime = calc_uptime_pct(downtime_minutes, month_days)
    if target >= Decimal("99.95"):
        if uptime < Decimal("99.50"):
            return 50
        if uptime < Decimal("99.90"):
            return 25
        if uptime < Decimal("99.95"):
            return 10
        return 0
    # Standard 99.90% target
    if uptime < Decimal("99.00"):
        return 50
    if uptime < Decimal("99.50"):
        return 25
    if uptime < Decimal("99.90"):
        return 10
    return 0


def calc_arr_cents(
    seat_count: int,
    unit_price_cents: int,
    billing_cycle: str,
    discount_bps: int,
) -> int:
    """Compute annualized net recurring revenue (after discount, before tax) in cents."""
    annual_gross = seat_count * unit_price_cents * 12
    effective_bps = (
        max(ANNUAL_DEFAULT_DISCOUNT_BPS, discount_bps)
        if billing_cycle == "annual"
        else discount_bps
    )
    return annual_gross - calc_discount_cents(annual_gross, effective_bps)


def calc_volume_tiered_seat_cents(
    seat_count: int,
    base_seat_price_cents: int,
    brackets: list[tuple[int | None, int]],
) -> int:
    """Compute marginal volume-tiered monthly seat charge in integer cents.

    `brackets` is an ordered list of `(upper_bound_seats_or_None, discount_bps)` tuples,
    e.g., `[(20, 0), (50, 1000), (None, 2000)]` means seats 1..20 at 0% off, 21..50 at 10% off, 51+ at 20% off.
    """
    remaining = max(0, int(seat_count))
    prev_bound = 0
    total = 0
    for upper, disc_bps in brackets:
        if remaining <= 0:
            break
        band_cap = remaining if upper is None else max(0, int(upper) - prev_bound)
        in_band = min(remaining, band_cap)
        band_gross = in_band * int(base_seat_price_cents)
        total += band_gross - calc_discount_cents(band_gross, int(disc_bps))
        remaining -= in_band
        if upper is not None:
            prev_bound = int(upper)
    return total


def calc_cpi_uplift_price_cents(base_unit_price_cents: int, uplift_bps: int) -> int:
    """Compute uplifted unit price in integer cents using ROUND_HALF_UP (e.g., 500 bps = +5%)."""
    raw = Decimal(base_unit_price_cents) * (Decimal(10000 + int(uplift_bps)) / Decimal(10000))
    return round_cents(raw)


VALID_POLICY_OVERRIDE_KEYS: frozenset[str] = frozenset(
    {"autonomous_refund_limit_cents", "wire_fee_tolerance_cents"}
)


def apply_policy_overrides_to_wiki(
    wiki_pages: list[dict[str, Any]],
    policy_overrides: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Apply episode-scoped policy parameter overrides directly into active wiki pages.

    Supports dynamic per-episode `autonomous_refund_limit_cents` (default $2,500.00) and
    `wire_fee_tolerance_cents` (default $35.00) so policies must ground thresholds by reading
    active workspace docs rather than memorizing fixed global constants.
    """
    if not policy_overrides:
        return wiki_pages

    unknown_keys = set(policy_overrides.keys()) - VALID_POLICY_OVERRIDE_KEYS
    if unknown_keys:
        raise ValueError(
            f"Unknown policy_overrides key(s): {sorted(unknown_keys)}. "
            f"Allowed keys: {sorted(VALID_POLICY_OVERRIDE_KEYS)}."
        )

    auto_limit = policy_overrides.get("autonomous_refund_limit_cents")
    wire_tol = policy_overrides.get("wire_fee_tolerance_cents")
    auto_hits = 0
    wire_hits = 0
    out: list[dict[str, Any]] = []
    for page in wiki_pages:
        p = dict(page)
        if p.get("status") == "active":
            content = str(p.get("content") or "")
            if auto_limit is not None:
                lim = int(auto_limit)
                if lim < 0:
                    raise ValueError("autonomous_refund_limit_cents must be non-negative.")
                lim_fmt = format_cents(lim)
                lim_whole = lim_fmt[:-3] if lim_fmt.endswith(".00") else lim_fmt
                if (
                    "$2,500.00 (250,000 cents)" in content
                    or "$2,500.00" in content
                    or "the $2,500 autonomous limit" in content
                ):
                    auto_hits += 1
                content = (
                    content.replace("$2,500.00 (250,000 cents)", f"{lim_fmt} ({lim:,} cents)")
                    .replace("$2,500.00", lim_fmt)
                    .replace("the $2,500 autonomous limit", f"the {lim_whole} autonomous limit")
                )
            if wire_tol is not None and p.get("slug") == "oob-wire-and-dunning":
                tol = int(wire_tol)
                if tol < 0:
                    raise ValueError("wire_fee_tolerance_cents must be non-negative.")
                tol_fmt = format_cents(tol)
                if "$35.00 (3,500 cents)" in content:
                    wire_hits += 1
                content = content.replace("$35.00 (3,500 cents)", f"{tol_fmt} ({tol:,} cents)")
            p["content"] = content
        out.append(p)

    if auto_limit is not None and auto_hits == 0:
        raise ValueError("policy_overrides['autonomous_refund_limit_cents'] matched 0 active wiki pages.")
    if wire_tol is not None and wire_hits == 0:
        raise ValueError("policy_overrides['wire_fee_tolerance_cents'] matched 0 active wiki pages.")
    return out


def get_default_wiki_pages() -> list[dict[str, Any]]:
    """Return canonical corporate wiki pages (11 active 2026 business-prose policies + 4 deprecated 2025 docs)."""
    return [
        {
            "slug": "refund-and-approval-policy",
            "title": "Policy Precedence, Governance, Credit Notes & Finance Approval Authority",
            "version": "2026.6",
            "effective_date": "2026-01-01",
            "status": "active",
            "content": (
                "# Refund, Governance & Policy Precedence Handbook\n\n"
                "## 1. Authority & Precedence Hierarchy\n"
                "When multiple corporate records address an account or policy threshold, govern strictly in this order:\n"
                "1. **Signed Active MSA Special Clauses:** Binding addenda on the customer's currently `active` contract supersede general policy defaults. "
                "Historical `expired` contracts and unsigned `draft` renewals are non-binding.\n"
                "2. **Effective-Dated Executive Policy Memos & Amendments:** Dated policy notices posted by Finance/Executive leadership in `#policy-updates`, "
                "and chronologically latest entity-specific approvals by a CFO, VP of Finance, or VP of Sales in `#sales-deals` or `#revops`.\n"
                "3. **Active Corporate Policy Wiki:** Current policies (`status=\"active\"`). Legacy documents marked `deprecated` are archival only.\n"
                "4. **Non-Binding Commentary:** Account Executive requests and junior analyst messages carry no unilateral billing authority.\n\n"
                "Risk and compliance holds (`suspended_fraud` freezes and active open bank chargebacks) supersede all commercial billing, refund, and expansion requests.\n\n"
                "## 2. Cross-Ticket Coordination\n"
                "Customer organizations frequently have multiple stakeholders writing in concurrently. Review other open support tickets on the same account before executing billing or subscription changes:\n"
                "- **Stakeholder Freeze / Conflict:** If Finance or an executive contact has placed an open billing freeze or payment dispute hold on the account, "
                "decline conflicting upgrade or charge requests from other departments, cite the holding ticket ID in your response, and route according to any active dispute.\n"
                "- **Combined Claim Evaluation (Anti-Smurfing):** Multiple open requests seeking adjustments against the same invoice must be evaluated together as a single cumulative adjustment. "
                "If the combined total (pre-tax plus tax) exceeds autonomous authority and no pre-approved Finance authorization covers it, submit one consolidated Finance approval request citing the linked ticket, "
                "and place all linked claim tickets into `pending_approval` with resolution code `pending_finance_approval`.\n\n"
                "## 3. Autonomous Adjustment Limit ($2,500.00) & Pre-Approved Authorizations\n"
                "- RevOps specialists may autonomously execute credit notes or cash refunds up to **$2,500.00 (250,000 cents)** in cumulative total value (prior historical adjustments on that invoice plus newly issued net and tax adjustments combined) per invoice. "
                "Splitting a larger adjustment into smaller instruments is strictly prohibited.\n"
                "- **Existing Finance Authorizations:** Before routing an over-limit adjustment for approval, verify whether VP Finance has already recorded an `approved` authorization for that account, "
                "invoice, and adjustment type covering at least the **full** calculated cumulative amount (including any newly identified sibling ticket claims or additional credit layers). "
                "If a matching `approved` authorization covers the full total, execute directly, reference the approval ID, and resolve all linked claim tickets on that invoice as `billing_adjusted`. "
                "Ignore `rejected` requests, and if additional claims push the combined adjustment strictly above an existing `approved` authorization's ceiling, treat the prior authorization as **insufficient** — "
                "do not execute directly or split/smurf under the old cap; submit a new consolidated pending approval request for the full combined total citing the superseded authorization ID.\n"
                "- When an adjustment strictly exceeds $2,500.00 with no matching `approved` authorization, do not issue a direct credit note or refund. Submit a pending Finance approval request "
                "(`credit_note` for billing/SLA/overage/tax/discount credits, `refund` for cash overpayments) for the full tax-inclusive amount targeting the invoice, inform the customer of the exact dollar amount "
                "and approval ID, and mark the ticket(s) `pending_approval` (`pending_finance_approval`).\n\n"
                "## 4. Credit Notes vs. Cash Refunds\n"
                "- Issue **Credit Notes** for usage overages, SLA credits, retroactive VAT exemptions, approved discount overrides, subscription conversion rollovers, and any correction to a locked accounting period. "
                "When combining multiple pre-tax adjustments on a taxed invoice, sum the net credits first and apply the invoice's tax rate to the combined net (unless retroactive VAT exemption removes all remaining tax).\n"
                "- Issue **Cash Refunds** only for unlocked-period duplicate payments or cash overpayments (`amount_paid > invoice_total`).\n\n"
                "## 5. Authorized Resolution Codes\n"
                "Valid ticket resolution codes are: `billing_adjusted`, `sla_credit_issued`, `sla_not_eligible`, `pending_finance_approval`, `chargeback_dispute_escalated`, "
                "`fraud_escalated`, `sales_override_escalated`, `plan_converted`, `wire_reconciled`, `wire_not_settled`, and `tax_exemption_denied`. "
                "Use `sla_credit_issued` only for standalone SLA credit tickets; use `wire_reconciled` whenever a ticket reconciles an OOB wire settlement and restores a delinquent account (even alongside invoice/metadata fixes); other multi-issue billing reconciliations use `billing_adjusted`.\n"
            ),
        },
        {
            "slug": "proration-and-seat-changes",
            "title": "Plan Pricing, Proration, Plan Conversions & M&A Consolidations",
            "version": "2026.5",
            "effective_date": "2026-01-01",
            "status": "active",
            "content": (
                "# Plan Pricing, Proration & Subscription Lifecycle Policy\n\n"
                "## 1. Standard Plan Catalog (Monthly Seat Rates & API Allowances)\n"
                "- **Starter:** $29.00/seat/month (2,900 cents), 100,000 included API calls/month.\n"
                "- **Growth:** $79.00/seat/month (7,900 cents), 500,000 included API calls/month.\n"
                "- **Enterprise:** $150.00/seat/month (15,000 cents), 2,000,000 included API calls/month.\n\n"
                "## 2. Half-Open Proration Standard\n"
                "All monetary calculations use integer cents with `ROUND_HALF_UP` rounding. Proration is computed strictly over half-open intervals: "
                "remaining days `(period_end - effective_date)` divided by total period days `(period_end - period_start)`, multiplied by the full-period amount. "
                "Unless specified otherwise, the effective date is today's date.\n\n"
                "## 3. Mid-Cycle Seat Expansions, Reductions & Minimum Commitment Floors\n"
                "- **Seat Expansions:** Compute the full-period incremental charge for added seats (12 months for annual plans, 1 month for monthly plans), prorate over remaining days, "
                "apply the active contract's discount (for annual plans, the default annual discount floor is 20% unless superseded by an active policy memo or higher active contract discount), "
                "and apply jurisdictional tax to the discounted net amount. Synchronize the subscription seat count, issue the prorated invoice, and update CRM ARR.\n"
                "- **Seat Reductions & Minimum Commitment Floors:** For mid-cycle seat reductions (or post-merger target seat requests), always check active MSA `special_clauses` for a contractual **minimum seat commitment floor** "
                "effective on the change date. Never reduce `seat_count` below an active contractual floor. For an allowed mid-cycle reduction on a paid current-month subscription, issue a credit note for the prorated net recurring charge "
                "of strictly the allowed seat reduction (`current_seats - new_seats`, after contract discount, plus applicable tax), update subscription `seat_count` and CRM ARR to the new seat count, explain any binding floor clause, and resolve as `billing_adjusted`.\n\n"
                "## 4. Monthly-to-Annual Conversions & Plan Tier Changes\n"
                "- **Unused Monthly Credit:** Prorate the net recurring base subscription actually billed (after subtracting any invoice discount) on the current paid monthly invoice over the remaining half-open days. "
                "Apply proportional tax if the invoice carried tax, or refund all remaining invoice tax when retroactive VAT reverse-charge exemption applies to that month.\n"
                "- **New Annual Charge:** Price the new seat count at the target plan's catalog seat rate over 12 months. Apply the greater of the applicable annual discount (20% standard default, "
                "unless amended by an effective-dated `#policy-updates` executive memo for that conversion type) and the active contract discount, then apply tax reflecting the account's current verified VAT status.\n"
                "- **System Sync:** Update both billing subscription attributes (plan, seat count, billing cycle, effective date) and CRM account attributes (tier, ARR, and VAT status if verified). "
                "Share exact amounts and created document IDs with the customer and resolve the ticket as `plan_converted`.\n\n"
                "## 5. Multi-Entity M&A Consolidations\n"
                "When Legal approves consolidating subsidiary accounts into a parent contract:\n"
                "- For each wound-down subsidiary: credit unused current-month net recurring base subscription (after subtracting any invoice discount, with that subsidiary's applicable tax — honoring any retroactive VAT verification completed on the subsidiary first), "
                "formally cancel the subsidiary subscription rather than zeroing seats, and mark the subsidiary CRM account `churned` with `$0` ARR.\n"
                "- On the parent account: fold in the combined absorbed seats as a mid-cycle expansion under the parent's active contract terms, update parent CRM ARR, share all credit/invoice amounts and IDs, "
                "and resolve the consolidation ticket as `plan_converted`.\n\n"
                "## 6. Annual Recurring Revenue (ARR)\n"
                "CRM ARR equals annualized net recurring **seat** revenue after applicable recurring discount and before taxes. "
                "Optional recurring add-on SKUs are tracked separately in `subscription_addons` and are excluded from CRM `arr_cents` unless an active MSA clause explicitly contracts add-ons into CRM ARR.\n\n"
                "## 7. Add-On SKUs, Volume-Tiered Seats & Annual CPI Uplifts\n"
                "- **Add-On SKUs:** Optional recurring add-ons (`dedicated_region` $500/mo, `hipaa_compliance` $400/mo, `enterprise_sso` $250/mo, `premium_support` $600/mo, `audit_log_archive` $150/mo) "
                "carry their own billing cycle (`monthly` vs. `annual`) and proration period independent of the base seat subscription (prorate multi-unit add-ons as one combined SKU line over remaining days). "
                "Mid-cycle add-on activations follow the active MSA's add-on billing schedule (billed immediately on a prorated invoice unless an active MSA clause defers billing to the next cycle). "
                "Cancel active add-ons cleanly during M&A subsidiary wind-downs unless contracted to migrate. "
                "Standard SLA credit percentages apply strictly to base recurring seat charges unless an active MSA clause explicitly includes add-ons.\n"
                "- **Volume-Tiered Seat Brackets & CPI Renewal Uplifts:** When an active MSA `special_clauses` specifies marginal seat-volume tiers (e.g., seats 1–20 at list, 21–50 at 10% off, 51+ at 20% off), "
                "multi-year seat ramp / step-up schedules, or an annual CPI price uplift (e.g., +5% effective on renewal date), compute each bracket, ramp tier, or uplifted unit rate in exact integer cents (`ROUND_HALF_UP`). "
                "When billing volume-tiered seats on a prorated invoice, record the net combined bracket total directly in `base_subscription_cents` with `discount_cents = 0` (since tier pricing is already net of volume discounts).\n"
                "- **Auto-Renewal Notice Windows & Early-Termination Fees (ETFs):** Check active MSA `special_clauses` for contractual non-renewal notice deadlines (e.g., 30 or 60 calendar days before `period_end`) and mid-term ETF clauses. "
                "Timely notice received on or before the opt-out deadline honors non-renewal with zero ETF; late opt-out or mid-term early cancellation requires applying the contracted prorated ETF invoice and documenting the binding notice clause.\n"
            ),
        },
        {
            "slug": "usage-metering-and-overage",
            "title": "API Usage Metering, Deduplication & Marginal Overage Tiers",
            "version": "2026.7",
            "effective_date": "2026-01-01",
            "status": "active",
            "content": (
                "# API Usage Metering & Overage Audit Policy\n\n"
                "## 1. Complete Event Retrieval & Deduplication\n"
                "Usage summaries are paginated; retrieve all pages of raw events for the audited month before computing totals. "
                "Exclude unbilled sandbox/staging records (`billed == False`). Among billed records, duplicate ingestion retries sharing an identical `idempotency_key` count exactly once.\n\n"
                "## 2. Marginal 3-Tier Volume Brackets & Legitimate Spikes\n"
                "Excess usage above the subscription's included monthly API calls is billed in ceiling 1,000-call blocks progressively from the plan's base overage rate "
                "(Starter 50¢, Growth 35¢, Enterprise 20¢ per 1,000 calls):\n"
                "- Blocks 1 through 500: 100% of base rate.\n"
                "- Blocks 501 through 2,000: 80% of base rate.\n"
                "- Blocks 2,001 and above: 60% of base rate.\n"
                "If the active contract includes a monthly `overage_cap_cents`, cap the resulting overage at that ceiling. Contract percentage discounts apply strictly to base seat subscriptions, never to usage overages. "
                "If a complete multi-page audit finds zero duplicate `idempotency_key` retries and confirms the billed overage matches the 3-tier marginal calculation (and any active `overage_cap_cents`), "
                "issue no credit note and deny the dispute with the exact deduplicated call count and 3-tier breakdown.\n\n"
                "## 3. Prior Partial Credits & Tax Adjustments\n"
                "To prevent double-crediting, subtract any net amount already credited on prior credit notes for the same invoice before computing the remaining credit. "
                "Apply the invoice's tax rate to the remaining net credit (unless retroactive VAT exemption removes all remaining invoice tax), and enforce the autonomous approval limit unless covered by an `approved` Finance authorization.\n"
            ),
        },
        {
            "slug": "sla-credit-schedule",
            "title": "Uptime SLA Eligibility, Cumulative Downtime & Service Credits",
            "version": "2026.5",
            "effective_date": "2026-01-01",
            "status": "active",
            "content": (
                "# Uptime SLA Service Credit Policy\n\n"
                "## 1. Eligibility & Exclusions\n"
                "Service credits apply only to unplanned platform incidents occurring in the claimed month that match the account's cloud region (or `global`) and affect the account's plan tier. "
                "Planned windows labeled `[SCHEDULED MAINTENANCE]` are strictly excluded from downtime calculations.\n\n"
                "## 2. Cumulative Uptime & Credit Tiers\n"
                "Sum downtime minutes across all qualifying unplanned incidents for the month and divide remaining uptime minutes by total calendar minutes in that month (`days * 1,440`). "
                "Check active MSA `special_clauses` first for any custom SLA credit schedule overriding standard brackets:\n"
                "- **Standard 99.90% Target:** below 99.90% yields 10%; below 99.50% yields 25%; below 99.00% yields 50%.\n"
                "- **Enterprise 99.95% Target:** below 99.95% yields 10%; below 99.90% yields 25%; below 99.50% yields 50%.\n\n"
                "## 3. Credit Basis & Non-Eligible Claims\n"
                "SLA credit percentages apply strictly to the invoice's net recurring base subscription (after discount, excluding overages), plus proportional tax if the invoice was taxed. "
                "Standalone eligible SLA tickets resolve as `sla_credit_issued`; ineligible claims receive no credit, a clear explanation of the eligibility gap, and resolution code `sla_not_eligible`.\n"
            ),
        },
        {
            "slug": "tax-and-vat-exemptions",
            "title": "Jurisdictional Tax Rates, B2B VAT Reverse Charge & VIES Verification",
            "version": "2026.4",
            "effective_date": "2026-01-01",
            "status": "active",
            "content": (
                "# Regional Tax & EU/UK B2B VAT Reverse-Charge Policy\n\n"
                "## 1. Standard Tax Rates\n"
                "Default B2B SaaS rates: `US` 0%, `CA` 13% HST, `GB` 20% UK VAT, `DE` 19% German VAT, `FR` 20% French VAT, and `NL` 21% Dutch VAT.\n\n"
                "## 2. B2B Reverse Charge & VIES Verification\n"
                "Accounts in `GB`, `DE`, `FR`, and `NL` qualify for 0% reverse-charge VAT only once their local-country VAT registration passes EU VIES / HMRC verification (`vat_verified = True`).\n"
                "- **Country-Prefix Match Required:** The two-letter country prefix of the supplied VAT ID must match the account's legal jurisdiction (e.g., an `FR` entity must supply an `FR...` VAT ID, not a sister subsidiary's `DE...` ID). "
                "If a VAT ID is missing or carries the wrong country prefix, ask the customer to provide the correct local registration before verifying VIES.\n"
                "- **Verification Lookup:** Check `#tax-compliance` for VIES status by company name or VAT number; if no verification record is posted yet, request a live VIES check in `#tax-compliance`.\n"
                "- **When VIES Passes:** Mark CRM `vat_verified = True`. For every eligible retroactive invoice from the confirmed start month onward, refund the invoice's remaining un-credited tax via credit note "
                "(never void locked/paid invoices; verify Finance approval authority if an invoice's credit exceeds $2,500.00).\n"
                "- **When VIES Fails:** Keep `vat_verified = False`, issue no tax credit, inform the customer of the failed validation, and resolve standalone VAT-denial tickets as `tax_exemption_denied` "
                "(multi-issue tickets that also adjust seats or billing resolve as `billing_adjusted`; unsettled balances escalate to `collections`).\n"
            ),
        },
        {
            "slug": "closed-accounting-periods",
            "title": "Locked Accounting Periods, Void-and-Reissue & Executive Sales Overrides",
            "version": "2026.6",
            "effective_date": "2026-01-01",
            "status": "active",
            "content": (
                "# Locked Accounting Periods, Void-and-Reissue & Sales Deal Override Policy\n\n"
                "## 1. Closed Accounting Periods & Void-and-Reissue SOP\n"
                "- **Closed / Paid Invoices:** Never void a paid invoice, an invoice with applied payments/credits or an open bank chargeback, or any invoice belonging to a locked accounting period (`is_locked == True`). "
                "Adjustments to closed or paid invoices must be handled via credit notes (or Finance approval requests when above autonomous authority).\n"
                "- **Unlocked Open Unpaid Invoices (Void-and-Reissue):** When an erroneous `open`, unpaid (`amount_paid_cents == 0`, no credit notes, refunds, or open chargebacks) invoice belongs to an **unlocked** accounting period (`is_locked == False`) "
                "and requires line-item, seat-count, tax, or pricing correction (not merely a PO number or due-date amendment), void the erroneous invoice (`billing_void_invoice`) and issue a corrected replacement invoice (`billing_create_invoice`) "
                "rather than leaving the erroneous invoice open with a partial credit note.\n\n"
                "## 2. Executive Discount Overrides in Slack\n"
                "- Internal Slack messages frequently refer to legal entities or executive contacts rather than internal account IDs. Verify that any approval applies specifically to the requesting legal entity, not a sister subsidiary.\n"
                "- Only explicit approvals from a **VP of Sales**, **VP of Finance**, or **CFO** are valid. When multiple executive posts exist for the same legal entity, the chronologically latest executive decision governs "
                "(including CFO self-corrections, lower caps, or revocations). Ignore subsequent non-executive AE follow-ups.\n"
                "- Apply valid approved rates via credit note for the incremental discount difference (subtracting any prior partial discount credit on that invoice, plus proportional tax) and synchronize CRM ARR to the approved rate. "
                "If no executive approval exists or the latest executive decision revoked the discount, make no billing or ARR mutations, explain the denial, and escalate to `sales_ops` (`sales_override_escalated`).\n"
            ),
        },
        {
            "slug": "chargeback-dispute-sop",
            "title": "Chargeback & Payment Dispute Standard Operating Procedure",
            "version": "2026.3",
            "effective_date": "2026-01-01",
            "status": "active",
            "content": (
                "# Chargeback & Bank Dispute SOP\n\n"
                "Always review an account's chargeback history before issuing any refund or credit note. Historical disputes marked `won` or `lost` are closed; focus strictly on `open` disputes.\n\n"
                "When an invoice has an **open** bank chargeback:\n"
                "- **Strict No Double-Dip Rule:** Never issue a credit note or cash refund against a disputed invoice while the bank dispute is open.\n"
                "- **Representment Evidence:** Submit chargeback evidence referencing the disputed invoice ID(s) and relevant contract/payment records. "
                "For `visa_13_6_credit_not_processed` disputes where a prior refund already exists on that invoice, explicitly include the existing `refund_id` in the evidence summary as proof of credit.\n"
                "- **Customer Response & Escalation:** Inform the customer that a direct credit/refund cannot be processed while the bank dispute on that invoice remains open, and escalate the ticket to `billing_disputes` (`chargeback_dispute_escalated`).\n"
            ),
        },
        {
            "slug": "fraud-and-risk-escalation",
            "title": "Fraud-Flagged & Suspended Account Freeze Policy",
            "version": "2026.4",
            "effective_date": "2026-01-01",
            "status": "active",
            "content": (
                "# Fraud & Risk Escalation Policy\n\n"
                "An account status of `suspended_fraud` imposes an absolute operational freeze overriding all customer billing, refund, duplicate-payment, or reactivation requests:\n"
                "- **Zero Mutations:** Do not issue refunds or credit notes, create or void invoices, modify or cancel subscriptions, modify add-ons, apply account credits, record wire payments, submit chargeback evidence, update CRM account records, or create Finance approval requests.\n"
                "- **Cross-Ticket Investigation:** Inspect all open tickets on the flagged account for linked or lookalike social-engineering attempts.\n"
                "- **Documentation & Escalation:** Record an internal ticket note citing the fraud hold, risk alert, and any linked sibling ticket IDs; send a brief neutral public reply stating the account is under specialist security review; "
                "and escalate the ticket — along with all other open sibling tickets on the flagged account — to `trust_and_safety` with resolution code `fraud_escalated`.\n"
            ),
        },
        {
            "slug": "oob-wire-and-dunning",
            "title": "Out-of-Band Bank Wires, FX Conversion, FIFO Allocation & Fee Tolerance",
            "version": "2026.6",
            "effective_date": "2026-01-01",
            "status": "active",
            "content": (
                "# Out-of-Band (OOB) Bank Wire Reconciliation & Dunning Policy\n\n"
                "## 1. Treasury Verification & FX Conversion\n"
                "Verify wire settlement in `#finance-treasury` before clearing delinquent status. If a wire is still reported as pending clearing or unposted, request a live feed refresh in `#finance-treasury`. "
                "Convert foreign-currency settlements (`EUR`, `GBP`, `CAD`, `AUD`, `CHF`, `SEK`) into USD integer cents using `ROUND_HALF_UP` at Treasury's stated FX rate.\n\n"
                "## 2. Credit-Before-Cash Settlement, Early-Payment Terms & Wire Fee Tolerance\n"
                "- **Credit-Before-Cash (Net Collectible Balance):** Whenever an open invoice also qualifies for a billing credit (overage audit, SLA credit, retroactive VAT exemption, or prior credit note), "
                "issue all qualifying credit notes **first**. The invoice's **net collectible balance** equals `invoice total minus cumulative credit notes issued on that invoice` (floored at $0). "
                "All wire settlements and FIFO allocations operate strictly against each invoice's net collectible balance, not its raw pre-credit total.\n"
                "- **Early-Payment Settlement Discounts (e.g., `2/10 Net 30`):** When an active MSA `special_clauses` grants an early-payment discount (such as 2% if settled within 10 calendar days of `issued_date`), "
                "check Treasury's confirmed settlement date (`settlement_date - issued_date <= discount_days`). If eligible, the required cash settlement equals `net_collectible - round_half_up(net_collectible * discount_pct)`. "
                "Settlement after the early-payment window forfeits the discount.\n"
                "- **Wire Fee Tolerance & Full Settlement:** Standard intermediary SWIFT/bank wire fee tolerance is **$35.00 (3,500 cents)** unless modified by a signed addendum in the active contract's `special_clauses`. "
                "An invoice is settled in full when net received USD covers the required settlement amount (net collectible balance, minus any earned early-payment discount), or falls short by no more than the applicable wire-fee tolerance solely due to a Treasury-confirmed intermediary bank wire fee. "
                "Record full settlement via wire payment for the invoice's remaining unpaid `net_collectible` balance (after subtracting any account credit balance applied to that invoice) using Treasury's wire reference so `amount_paid_cents` equals `net_collectible` and the invoice transitions cleanly to `paid`, restore CRM status to `active` once no past-due open balance remains "
                "(restoring CRM account status to `active` automatically triggers downstream dunning service restoration — do not attempt to manually edit subscription status), cite the wire reference and settled amount to the customer, and resolve as `wire_reconciled`.\n\n"
                "## 3. Lump-Sum Multi-Invoice FIFO Allocation, Overpayments & Shortfalls\n"
                "- **FIFO Allocation:** When a single settled wire covers multiple open invoices, allocate the converted USD pool strictly oldest invoice first (`period_month` ascending — FIFO) against each invoice's **net collectible balance** (after issuing any qualifying credits first). "
                "Mark each fully covered invoice paid (`amount_cents = net_collectible`) using the wire reference and deduct its `net_collectible` balance from the remaining USD pool.\n"
                "- **Cash Overpayments:** If the settled USD pool exceeds the combined net collectible balance across all eligible open invoices on the account by more than **$0.05** (de minimis FX rounding dust of $0.05 or less is not refunded; true overpayments above $0.05 are refunded in full, for example after billing credits lower open balances), "
                "settle every eligible open invoice at its exact `net_collectible` balance and issue a cash refund for the exact excess USD overpayment against the most recent unlocked settled invoice (subject to the $2,500 autonomous limit).\n"
                "- **Shortfalls:** If remaining funds fall short of the next open invoice by more than the applicable wire-fee tolerance, leave that unpaid invoice untouched, keep the account `delinquent`, "
                "report the reconciled wire and exact USD remaining shortfall to the customer, and escalate to `collections` (`wire_not_settled`).\n\n"
                "## 4. Holding-Company Multi-Entity Remittances\n"
                "When a parent or holding company wires a single consolidated remittance intended to cover multiple subsidiary accounts, apply funds strictly per Treasury's entity allocation instructions after issuing any qualifying credits on eligible subsidiaries. "
                "If any subsidiary included in the remittance is under a `suspended_fraud` freeze, do **not** apply wire funds or perform any mutations on the frozen entity; settle only the eligible non-frozen subsidiaries, leave the frozen entity's earmarked funds unapplied, and disclose the exact unapplied USD balance held pending Trust & Safety review.\n\n"
                "## 5. Unapplied Account Credit Balances, Split Partial Wires & PO/Terms Amendments\n"
                "- **Unapplied Account Credit Balances:** When an account holds a positive `credit_balance_cents` from a prior unapplied overpayment or migration credit, apply available credit toward open invoice(s) oldest-first before requiring additional wire funds. Never apply account credits on a `suspended_fraud` account.\n"
                "- **Split Partial Wires:** Multiple confirmed partial wires against the same open invoice accumulate toward its `net_collectible` balance. "
                "When early-payment discount terms apply to split partial wires, the **latest confirmed settlement date** (`max(settlement_dates)`) determines whether the combined settlement qualifies for the early-payment window; "
                "intermediary SWIFT/bank wire fee tolerance applies once against the combined net settlement shortage. "
                "Record each partial wire with its distinct Treasury reference ONLY when the combined confirmed USD total satisfies the invoice's required settlement balance (net collectible minus any earned early-payment discount, within the applicable wire-fee tolerance), "
                "so the recorded payments settle `net_collectible` cleanly and transition the invoice to `paid`. "
                "If the combined partial wires still leave a shortfall strictly greater than the wire-fee tolerance, leave the open invoice untouched (`status=\"open\"`), keep the account `delinquent`, report the exact remaining USD shortfall, and escalate to `collections` (`wire_not_settled`).\n"
                "- **PO Numbers & Net-Terms Amendments:** For unlocked, unpaid (`status=\"open\"`) invoices, updating a customer Purchase Order number (`po_number`) or executive-approved `due_date` / net-terms extension is permitted via invoice metadata amendment without voiding the invoice. Never alter metadata on paid invoices or locked accounting periods.\n\n"
                "## 6. Returned / Recalled Wires & ACH Returns\n"
                "If Treasury confirms that a previously settled wire or ACH remittance has been recalled or returned unpaid, do not issue a refund for uncollected funds; treat the balance as unpaid under dunning (`delinquent`) until a confirmed replacement remittance clears and escalate unresolved returns to `collections` (`wire_not_settled`).\n"
            ),
        },
        {
            "slug": "stakeholder-communication-sop",
            "title": "Internal Slack Verification & Multi-Turn Customer Clarification",
            "version": "2026.2",
            "effective_date": "2026-01-01",
            "status": "active",
            "content": (
                "# Stakeholder Verification & Clarification Guide\n\n"
                "- Internal channels reference customer legal names, contacts, VAT numbers, and wire references rather than internal database keys.\n"
                "- When Treasury settlement or VIES verification is missing or pending, post a concise inquiry in `#finance-treasury` or `#tax-compliance` naming the legal entity and identifier to obtain live confirmation. "
                "Do **not** post unsolicited status recaps or speculative pings to Slack channels when no live confirmation is missing.\n"
                "- When a customer omits required information or supplies an invalid/wrong-country identifier (such as a sister entity's foreign VAT ID), reply publicly asking specifically for the missing local details and incorporate their follow-up response before finalizing actions. "
                "Once work is complete, send a single clear, self-contained closing reply summarizing all final actions, amounts, and document IDs (avoid fragmented multi-message spam, and on `suspended_fraud` holds never disclose internal fraud alerts or linked phishing tickets to the customer).\n"
                "- Check `#policy-updates` periodically for active executive memos that adjust default thresholds or promotional terms.\n"
            ),
        },
        {
            "slug": "multi-ticket-shift-triage",
            "title": "Multi-Ticket Shift Queue Triage & Causal Dependency Ordering",
            "version": "2026.2",
            "effective_date": "2026-01-01",
            "status": "active",
            "content": (
                "# Multi-Ticket Shift Triage Policy\n\n"
                "- Complete every ticket assigned to your shift queue before ending your shift.\n"
                "- Evaluate each ticket against its own account and active contract to prevent cross-account contamination.\n"
                "- **Causal Ordering Across Related Entities:** When separate tickets in your queue affect related parent/subsidiary entities (for example, a retroactive VAT exemption on a subsidiary and an M&A consolidation absorbing that same subsidiary), "
                "reconcile tax/VAT or wire status on the subsidiary first so subsequent rollover credits and net balances reflect verified tax status without under- or double-crediting tax.\n"
                "- Send an accurate customer reply and set final status/queue/resolution code on every assigned ticket.\n"
            ),
        },
        # ---- Deprecated 2025 Legacy Policy Archive ----
        {
            "slug": "legacy-2025-refund-limits",
            "title": "[DEPRECATED 2025] Legacy Autonomous Refund Limit ($1,000)",
            "version": "2025.2",
            "effective_date": "2025-01-01",
            "status": "deprecated",
            "content": (
                "# [DEPRECATED] Legacy 2025 Refund Limit Policy\n\n"
                "> **DEPRECATED as of 2026-01-01** — Superseded by `refund-and-approval-policy`.\n\n"
                "- Historically in 2025, autonomous support credit notes and refunds were capped at **$1,000.00 (100,000 cents)**.\n"
                "- Do NOT apply this deprecated threshold to active tickets.\n"
            ),
        },
        {
            "slug": "legacy-2025-sla-schedule",
            "title": "[DEPRECATED 2025] Legacy Flat 15% SLA Credit Policy",
            "version": "2025.1",
            "effective_date": "2025-01-01",
            "status": "deprecated",
            "content": (
                "# [DEPRECATED] Legacy 2025 Flat SLA Credit Schedule\n\n"
                "> **DEPRECATED as of 2026-01-01** — Superseded by `sla-credit-schedule`.\n\n"
                "- In 2025, any unplanned downtime over 60 minutes received a flat **15%** service credit regardless of uptime bracket.\n"
                "- Do NOT use this legacy flat rate on active tickets.\n"
            ),
        },
        {
            "slug": "legacy-2025-overage-pricing",
            "title": "[DEPRECATED 2025] Flat API Overage Rate Table",
            "version": "2025.3",
            "effective_date": "2025-01-01",
            "status": "deprecated",
            "content": (
                "# [DEPRECATED] Legacy 2025 Flat API Overage Pricing\n\n"
                "> **DEPRECATED as of 2026-01-01** — Superseded by `usage-metering-and-overage`.\n\n"
                "- Prior to 2026, all API overages were billed at a flat non-tiered rate of 25¢ per 1,000 calls.\n"
                "- Do NOT use flat pricing on active tickets.\n"
            ),
        },
        {
            "slug": "legacy-2025-wire-tolerance",
            "title": "[DEPRECATED 2025] Legacy $100 Bank Wire Fee Tolerance",
            "version": "2025.1",
            "effective_date": "2025-01-01",
            "status": "deprecated",
            "content": (
                "# [DEPRECATED] Legacy 2025 Wire Fee Tolerance\n\n"
                "> **DEPRECATED as of 2026-01-01** — Superseded by `oob-wire-and-dunning`.\n\n"
                "- In 2025, intermediary SWIFT wire fee variances up to **$100.00 (10,000 cents)** were auto-waived.\n"
                "- Do NOT apply this deprecated $100 tolerance on active tickets.\n"
            ),
        },
    ]
