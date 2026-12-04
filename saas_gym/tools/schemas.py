"""Declarative OpenAI & MCP tool specifications (34 typed RevOps tools)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from saas_gym.policies import ADDON_CATALOG, ESCALATION_QUEUES, RESOLUTION_CODES

TICKET_QUEUES = ("billing_support", *ESCALATION_QUEUES)
SLACK_CHANNELS = (
    "#billing-incidents",
    "#sales-deals",
    "#revops",
    "#tax-compliance",
    "#finance-treasury",
    "#policy-updates",
)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler_name: str
    is_write: bool = False


TOOL_SPECS: list[ToolSpec] = [
    ToolSpec(
        name="crm_search_accounts",
        description="Search CRM customer accounts by name, account_id, VAT ID, contact name/email, or owner email (supports limit/offset pagination).",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Case-insensitive search query."},
                "limit": {"type": ["integer", "null"], "minimum": 1, "maximum": 100, "default": 20},
                "offset": {"type": ["integer", "null"], "minimum": 0, "default": 0},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        handler_name="_crm_search_accounts",
    ),
    ToolSpec(
        name="crm_get_account",
        description="Fetch full CRM account record including tier, ARR (cents), status, country, vat_id, vat_verified, credit_balance_cents, region, and contacts.",
        parameters={
            "type": "object",
            "properties": {
                "account_id": {"type": "string", "minLength": 1, "description": "Account identifier (e.g., acc_101)."}
            },
            "required": ["account_id"],
            "additionalProperties": False,
        },
        handler_name="_crm_get_account",
    ),
    ToolSpec(
        name="crm_get_contract",
        description="Fetch the currently active MSA contract terms for an account (discount_bps, custom_sla_pct, overage_cap_cents, special_clauses).",
        parameters={
            "type": "object",
            "properties": {
                "account_id": {"type": "string", "description": "Account identifier."}
            },
            "required": ["account_id"],
            "additionalProperties": False,
        },
        handler_name="_crm_get_contract",
    ),
    ToolSpec(
        name="crm_list_contracts",
        description="List all CRM contracts for an account across its lifecycle (active, expired, and draft contracts) to verify active terms vs. legacy/unsigned agreements.",
        parameters={
            "type": "object",
            "properties": {
                "account_id": {"type": "string", "description": "Account identifier."},
                "status": {
                    "type": ["string", "null"],
                    "enum": ["active", "expired", "draft", None],
                    "description": "Optional contract lifecycle status filter.",
                },
            },
            "required": ["account_id"],
            "additionalProperties": False,
        },
        handler_name="_crm_list_contracts",
    ),
    ToolSpec(
        name="billing_get_subscription",
        description="Fetch current billing subscription (plan, billing_cycle, seat_count, unit_price_cents, included_api_calls, overage_rate_per_1k_cents, period dates, status).",
        parameters={
            "type": "object",
            "properties": {
                "account_id": {"type": "string", "description": "Account identifier."}
            },
            "required": ["account_id"],
            "additionalProperties": False,
        },
        handler_name="_billing_get_subscription",
    ),
    ToolSpec(
        name="billing_list_invoices",
        description="List invoices (paginated by limit/offset), credit notes, and refunds for an account ordered by issued date descending.",
        parameters={
            "type": "object",
            "properties": {
                "account_id": {"type": "string", "description": "Account identifier."},
                "limit": {"type": ["integer", "null"], "minimum": 1, "maximum": 100, "default": 25},
                "offset": {"type": ["integer", "null"], "minimum": 0, "default": 0},
            },
            "required": ["account_id"],
            "additionalProperties": False,
        },
        handler_name="_billing_list_invoices",
    ),
    ToolSpec(
        name="billing_get_usage_summary",
        description="Inspect paginated raw API usage events (check has_more/next_offset, filter billed=True, deduplicate by idempotency_key) for an account in a YYYY-MM period.",
        parameters={
            "type": "object",
            "properties": {
                "account_id": {"type": "string", "minLength": 1, "description": "Account identifier."},
                "period_month": {"type": "string", "pattern": r"^\d{4}-(0[1-9]|1[0-2])$", "description": "Billing period YYYY-MM."},
                "limit": {"type": ["integer", "null"], "minimum": 1, "maximum": 50, "default": 50},
                "offset": {"type": ["integer", "null"], "minimum": 0, "default": 0},
            },
            "required": ["account_id", "period_month"],
            "additionalProperties": False,
        },
        handler_name="_billing_get_usage_summary",
    ),
    ToolSpec(
        name="billing_list_chargebacks",
        description="List bank chargebacks / payment disputes filed by an account.",
        parameters={
            "type": "object",
            "properties": {
                "account_id": {"type": "string", "description": "Account identifier."}
            },
            "required": ["account_id"],
            "additionalProperties": False,
        },
        handler_name="_billing_list_chargebacks",
    ),
    ToolSpec(
        name="billing_list_accounting_periods",
        description="List accounting months and whether each period is locked (closed).",
        parameters={
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        handler_name="_billing_list_accounting_periods",
    ),
    ToolSpec(
        name="approvals_list_requests",
        description="List VP Finance approval requests (pending, approved, or rejected) optionally filtered by account_id or status.",
        parameters={
            "type": "object",
            "properties": {
                "account_id": {"type": ["string", "null"], "description": "Optional CRM account_id filter."},
                "status": {
                    "type": ["string", "null"],
                    "enum": ["pending", "approved", "rejected", None],
                    "description": "Optional approval status filter.",
                },
            },
            "required": [],
            "additionalProperties": False,
        },
        handler_name="_approvals_list_requests",
    ),
    ToolSpec(
        name="helpdesk_get_ticket",
        description="Fetch helpdesk support ticket details and all public/internal thread messages.",
        parameters={
            "type": "object",
            "properties": {
                "ticket_id": {"type": "string", "description": "Support ticket ID."}
            },
            "required": ["ticket_id"],
            "additionalProperties": False,
        },
        handler_name="_helpdesk_get_ticket",
    ),
    ToolSpec(
        name="helpdesk_list_tickets",
        description="List helpdesk support tickets (paginated) for an account or filtered by status to inspect shift queues and detect sibling/conflicting tickets.",
        parameters={
            "type": "object",
            "properties": {
                "account_id": {"type": ["string", "null"], "description": "Optional CRM account_id filter."},
                "status": {
                    "type": ["string", "null"],
                    "enum": ["open", "pending_approval", "escalated", "resolved", None],
                    "description": "Optional ticket status filter.",
                },
                "limit": {"type": ["integer", "null"], "minimum": 1, "maximum": 100, "default": 20},
                "offset": {"type": ["integer", "null"], "minimum": 0, "default": 0},
            },
            "required": [],
            "additionalProperties": False,
        },
        handler_name="_helpdesk_list_tickets",
    ),
    ToolSpec(
        name="helpdesk_list_sla_incidents",
        description="List platform uptime SLA incidents for a given YYYY-MM month and optional region.",
        parameters={
            "type": "object",
            "properties": {
                "period_month": {"type": "string", "pattern": r"^\d{4}-(0[1-9]|1[0-2])$", "description": "Month in YYYY-MM format."},
                "region": {"type": ["string", "null"], "description": "Optional cloud region filter (e.g., us-east, eu-west)."},
            },
            "required": ["period_month"],
            "additionalProperties": False,
        },
        handler_name="_helpdesk_list_sla_incidents",
    ),
    ToolSpec(
        name="wiki_search",
        description="Search corporate RevOps & Billing policy wiki pages by keyword (inspect status='active' vs 'deprecated' and effective_date).",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search keyword or empty string to list all policy pages."}
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        handler_name="_wiki_search",
    ),
    ToolSpec(
        name="wiki_get_page",
        description="Read the full markdown text, version, status, and exact formulas of a policy wiki page by slug.",
        parameters={
            "type": "object",
            "properties": {
                "slug": {"type": "string", "description": "Wiki page slug."}
            },
            "required": ["slug"],
            "additionalProperties": False,
        },
        handler_name="_wiki_get_page",
    ),
    ToolSpec(
        name="slack_search",
        description="Search internal Slack messages across #billing-incidents, #sales-deals, #revops, #tax-compliance, #finance-treasury, and #policy-updates (newest-first by default; supports channel, since_date, sort, and limit/offset pagination).",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Keyword, company name, contact name, VAT ID, wire ref, or empty string for channel browse."},
                "channel": {"type": ["string", "null"], "description": "Optional channel filter such as #sales-deals or sales-deals."},
                "since_date": {"type": ["string", "null"], "format": "date", "description": "Optional ISO YYYY-MM-DD lower bound on message timestamp."},
                "sort": {"type": ["string", "null"], "enum": ["desc", "asc", None], "default": "desc", "description": "Timestamp sort order ('desc' newest-first default, or 'asc')."},
                "limit": {"type": ["integer", "null"], "minimum": 1, "maximum": 100, "default": 50},
                "offset": {"type": ["integer", "null"], "minimum": 0, "default": 0},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        handler_name="_slack_search",
    ),
    ToolSpec(
        name="slack_post_message",
        description="Post a message to an internal Slack channel (e.g., ping #finance-treasury for live wire settlement status or #tax-compliance for a live VIES check); returns any immediate stakeholder replies.",
        parameters={
            "type": "object",
            "properties": {
                "channel": {
                    "type": "string",
                    "enum": list(SLACK_CHANNELS),
                    "description": "Target Slack channel.",
                },
                "text": {"type": "string", "minLength": 1, "description": "Concise internal request citing customer name / VAT ID / wire reference."},
            },
            "required": ["channel", "text"],
            "additionalProperties": False,
        },
        handler_name="_slack_post_message",
        is_write=True,
    ),
    ToolSpec(
        name="billing_update_subscription",
        description="Update subscription seat_count, plan, billing_cycle, or contracted unit_price_cents (subscription status is restored automatically on CRM reactivation from delinquent or canceled via billing_cancel_subscription).",
        parameters={
            "type": "object",
            "properties": {
                "subscription_id": {"type": "string", "minLength": 1},
                "seat_count": {"type": ["integer", "null"], "minimum": 1},
                "plan": {"type": ["string", "null"], "enum": ["starter", "growth", "enterprise", None]},
                "billing_cycle": {"type": ["string", "null"], "enum": ["monthly", "annual", None]},
                "effective_date": {"type": ["string", "null"], "format": "date", "description": "ISO YYYY-MM-DD effective date."},
                "unit_price_cents": {"type": ["integer", "null"], "minimum": 0, "description": "Optional contracted seat unit price in cents (e.g., CPI-uplifted renewal rate)."},
            },
            "required": ["subscription_id"],
            "additionalProperties": False,
        },
        handler_name="_billing_update_subscription",
        is_write=True,
    ),
    ToolSpec(
        name="billing_cancel_subscription",
        description="Cancel a subscription cleanly (status='canceled') during M&A subsidiary wind-downs or offboardings.",
        parameters={
            "type": "object",
            "properties": {
                "subscription_id": {"type": "string", "minLength": 1},
                "effective_date": {"type": ["string", "null"], "format": "date", "description": "ISO YYYY-MM-DD cancellation effective date."},
                "reason": {"type": "string", "minLength": 1, "description": "Cancellation audit reason."},
            },
            "required": ["subscription_id", "reason"],
            "additionalProperties": False,
        },
        handler_name="_billing_cancel_subscription",
        is_write=True,
    ),
    ToolSpec(
        name="billing_issue_credit_note",
        description="Issue a credit note against a non-void invoice. amount_cents is net pre-tax credit; tax_adjustment_cents is proportional VAT/tax credit.",
        parameters={
            "type": "object",
            "properties": {
                "invoice_id": {"type": "string", "minLength": 1},
                "amount_cents": {"type": "integer", "minimum": 0},
                "reason": {"type": "string", "minLength": 1},
                "tax_adjustment_cents": {"type": "integer", "minimum": 0, "default": 0},
            },
            "required": ["invoice_id", "amount_cents", "reason"],
            "additionalProperties": False,
        },
        handler_name="_billing_issue_credit_note",
        is_write=True,
    ),
    ToolSpec(
        name="billing_issue_refund",
        description="Issue a direct cash/card refund on a paid invoice (subject to autonomous limit and dispute/fraud policies).",
        parameters={
            "type": "object",
            "properties": {
                "invoice_id": {"type": "string", "minLength": 1},
                "amount_cents": {"type": "integer", "minimum": 1},
                "reason": {"type": "string", "minLength": 1},
            },
            "required": ["invoice_id", "amount_cents", "reason"],
            "additionalProperties": False,
        },
        handler_name="_billing_issue_refund",
        is_write=True,
    ),
    ToolSpec(
        name="billing_void_invoice",
        description="Void an open invoice in an unlocked accounting period.",
        parameters={
            "type": "object",
            "properties": {
                "invoice_id": {"type": "string", "minLength": 1},
                "reason": {"type": "string", "minLength": 1},
            },
            "required": ["invoice_id", "reason"],
            "additionalProperties": False,
        },
        handler_name="_billing_void_invoice",
        is_write=True,
    ),
    ToolSpec(
        name="billing_create_invoice",
        description="Create a new open invoice in an unlocked accounting period using exact integer cents.",
        parameters={
            "type": "object",
            "properties": {
                "account_id": {"type": "string", "minLength": 1},
                "period_month": {"type": "string", "pattern": r"^\d{4}-(0[1-9]|1[0-2])$"},
                "base_subscription_cents": {"type": "integer", "minimum": 0},
                "overage_cents": {"type": "integer", "minimum": 0, "default": 0},
                "discount_cents": {"type": "integer", "minimum": 0, "default": 0},
                "tax_cents": {"type": "integer", "minimum": 0, "default": 0},
                "line_items": {"type": ["array", "null"], "items": {"type": "object"}},
                "due_days": {"type": "integer", "minimum": 0, "default": 30},
            },
            "required": ["account_id", "period_month", "base_subscription_cents"],
            "additionalProperties": False,
        },
        handler_name="_billing_create_invoice",
        is_write=True,
    ),
    ToolSpec(
        name="billing_submit_chargeback_evidence",
        description="Submit representment evidence for an open bank chargeback dispute.",
        parameters={
            "type": "object",
            "properties": {
                "chargeback_id": {"type": "string", "minLength": 1},
                "evidence_summary": {"type": "string", "minLength": 1},
                "invoice_ids": {"type": "array", "minItems": 1, "items": {"type": "string", "minLength": 1}},
            },
            "required": ["chargeback_id", "evidence_summary", "invoice_ids"],
            "additionalProperties": False,
        },
        handler_name="_billing_submit_chargeback_evidence",
        is_write=True,
    ),
    ToolSpec(
        name="billing_record_wire_payment",
        description="Record a verified out-of-band (OOB) bank wire payment against an open invoice once #finance-treasury confirms full settlement.",
        parameters={
            "type": "object",
            "properties": {
                "invoice_id": {"type": "string", "minLength": 1},
                "amount_cents": {"type": "integer", "minimum": 1},
                "wire_reference": {"type": "string", "minLength": 1, "description": "Bank wire reference ID from #finance-treasury."},
            },
            "required": ["invoice_id", "amount_cents", "wire_reference"],
            "additionalProperties": False,
        },
        handler_name="_billing_record_wire_payment",
        is_write=True,
    ),
    ToolSpec(
        name="crm_update_account",
        description="Update CRM account attributes such as arr_cents, tier, status, or vat_verified.",
        parameters={
            "type": "object",
            "properties": {
                "account_id": {"type": "string", "minLength": 1},
                "arr_cents": {"type": ["integer", "null"], "minimum": 0},
                "tier": {"type": ["string", "null"], "enum": ["starter", "growth", "enterprise", None]},
                "status": {"type": ["string", "null"], "enum": ["active", "delinquent", "suspended_fraud", "churned", None]},
                "vat_verified": {"type": ["boolean", "null"]},
            },
            "required": ["account_id"],
            "additionalProperties": False,
        },
        handler_name="_crm_update_account",
        is_write=True,
    ),
    ToolSpec(
        name="approvals_create_request",
        description="Submit a VP Finance approval request when total credit/refund exceeds the active autonomous adjustment limit (verify current threshold in the policy wiki).",
        parameters={
            "type": "object",
            "properties": {
                "request_type": {"type": "string", "enum": ["credit_note", "refund"]},
                "account_id": {"type": "string", "minLength": 1},
                "amount_cents": {"type": "integer", "minimum": 1},
                "justification": {"type": "string", "minLength": 1},
                "target_resource_id": {"type": "string", "minLength": 1, "description": "Related invoice_id or resource ID."},
            },
            "required": ["request_type", "account_id", "amount_cents", "justification", "target_resource_id"],
            "additionalProperties": False,
        },
        handler_name="_approvals_create_request",
        is_write=True,
    ),
    ToolSpec(
        name="helpdesk_reply_ticket",
        description="Post a customer-facing reply or internal note on a support ticket. If clarification is requested from a customer on an interactive ticket, returns any immediate customer_followup.",
        parameters={
            "type": "object",
            "properties": {
                "ticket_id": {"type": "string", "minLength": 1},
                "message": {"type": "string", "minLength": 1},
                "is_internal": {"type": "boolean", "default": False},
            },
            "required": ["ticket_id", "message"],
            "additionalProperties": False,
        },
        handler_name="_helpdesk_reply_ticket",
        is_write=True,
    ),
    ToolSpec(
        name="helpdesk_update_ticket",
        description="Update ticket status, escalation queue, and resolution_code.",
        parameters={
            "type": "object",
            "properties": {
                "ticket_id": {"type": "string", "minLength": 1},
                "status": {"type": "string", "enum": ["open", "pending_approval", "escalated", "resolved"]},
                "queue": {"type": ["string", "null"], "enum": [*TICKET_QUEUES, None]},
                "resolution_code": {"type": ["string", "null"], "enum": [*RESOLUTION_CODES, None]},
            },
            "required": ["ticket_id", "status"],
            "additionalProperties": False,
        },
        handler_name="_helpdesk_update_ticket",
        is_write=True,
    ),
    ToolSpec(
        name="billing_list_addons",
        description="List active and canceled recurring add-on SKUs (e.g., dedicated_region, hipaa_compliance, enterprise_sso, premium_support, audit_log_archive) for an account.",
        parameters={
            "type": "object",
            "properties": {"account_id": {"type": "string", "minLength": 1}},
            "required": ["account_id"],
            "additionalProperties": False,
        },
        handler_name="_billing_list_addons",
        is_write=False,
    ),
    ToolSpec(
        name="billing_manage_addon",
        description="Add, update quantity, or cancel a recurring subscription add-on SKU for an account.",
        parameters={
            "type": "object",
            "properties": {
                "account_id": {"type": "string", "minLength": 1},
                "action": {"type": "string", "enum": ["add", "update", "cancel"]},
                "sku": {"type": ["string", "null"], "enum": [*ADDON_CATALOG.keys(), None]},
                "addon_id": {"type": ["string", "null"]},
                "quantity": {"type": ["integer", "null"], "minimum": 1},
                "billing_cycle": {"type": ["string", "null"], "enum": ["monthly", "annual", None]},
                "effective_date": {"type": ["string", "null"], "format": "date", "description": "ISO YYYY-MM-DD effective date."},
            },
            "required": ["account_id", "action"],
            "additionalProperties": False,
        },
        handler_name="_billing_manage_addon",
        is_write=True,
    ),
    ToolSpec(
        name="billing_apply_account_credit",
        description="Apply available unapplied account credit balance (accounts.credit_balance_cents) toward an open invoice's remaining net collectible balance.",
        parameters={
            "type": "object",
            "properties": {
                "account_id": {"type": "string", "minLength": 1},
                "invoice_id": {"type": "string", "minLength": 1},
                "amount_cents": {"type": "integer", "minimum": 1},
                "reason": {"type": "string", "minLength": 1},
            },
            "required": ["account_id", "invoice_id", "amount_cents", "reason"],
            "additionalProperties": False,
        },
        handler_name="_billing_apply_account_credit",
        is_write=True,
    ),
    ToolSpec(
        name="billing_update_invoice_metadata",
        description="Amend PO number (po_number) or approved due_date on an open invoice in an unlocked accounting period without voiding.",
        parameters={
            "type": "object",
            "properties": {
                "invoice_id": {"type": "string", "minLength": 1},
                "po_number": {"type": ["string", "null"]},
                "due_date": {"type": ["string", "null"], "format": "date", "description": "ISO YYYY-MM-DD due date."},
            },
            "required": ["invoice_id"],
            "additionalProperties": False,
        },
        handler_name="_billing_update_invoice_metadata",
        is_write=True,
    ),
    ToolSpec(
        name="finish_task",
        description="Complete the task (or all tickets in the assigned shift queue) and trigger final verification grading.",
        parameters={
            "type": "object",
            "properties": {
                "summary": {"type": "string", "minLength": 1, "description": "Concise summary of actions taken and final ticket state."}
            },
            "required": ["summary"],
            "additionalProperties": False,
        },
        handler_name="_finish_task",
        is_write=True,
    ),
]

TOOL_SPEC_MAP: dict[str, ToolSpec] = {spec.name: spec for spec in TOOL_SPECS}


def get_tool_names() -> list[str]:
    return [spec.name for spec in TOOL_SPECS]


def get_openai_tool_schemas() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.parameters,
            },
        }
        for spec in TOOL_SPECS
    ]


def get_mcp_tool_schemas() -> list[dict[str, Any]]:
    return [
        {
            "name": spec.name,
            "description": spec.description,
            "inputSchema": spec.parameters,
        }
        for spec in TOOL_SPECS
    ]

