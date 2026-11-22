"""Read-only discovery, search, and cursor-paginated query handlers (17 tools)."""

from __future__ import annotations

import json
from typing import Any

from saas_gym.db import WorldDB


def _paginate(rows: list[Any], limit: int, offset: int) -> tuple[list[Any], int, bool, int | None]:
    safe_offset = max(0, int(offset))
    safe_limit = max(1, min(200, int(limit)))
    total = len(rows)
    page = rows[safe_offset : safe_offset + safe_limit]
    has_more = (safe_offset + safe_limit) < total
    next_offset = (safe_offset + safe_limit) if has_more else None
    return page, total, has_more, next_offset


class ReadHandlersMixin:
    """Mixin implementing all 17 read/query tools against `self.db`."""

    db: WorldDB

    def _crm_search_accounts(
        self,
        query: str,
        limit: int | None = 20,
        offset: int | None = 0,
    ) -> dict[str, Any]:
        q = f"%{query.strip().lower()}%"
        rows = self.db.fetch_all(
            """
            SELECT * FROM accounts
            WHERE LOWER(account_id) LIKE ? OR LOWER(name) LIKE ? OR LOWER(owner_email) LIKE ?
            ORDER BY account_id ASC
            """,
            (q, q, q),
            table="accounts",
        )
        page, total, has_more, next_offset = _paginate(rows, limit or 20, offset or 0)
        return {
            "ok": True,
            "accounts": page,
            "count": len(page),
            "total_count": total,
            "has_more": has_more,
            "next_offset": next_offset,
        }

    def _crm_get_account(self, account_id: str) -> dict[str, Any]:
        acc = self.db.fetch_one(
            "SELECT * FROM accounts WHERE account_id = ?", (account_id,), table="accounts"
        )
        if acc is None:
            return {"ok": False, "error": f"Account '{account_id}' not found."}
        contacts = self.db.fetch_all(
            "SELECT * FROM contacts WHERE account_id = ? ORDER BY contact_id ASC",
            (account_id,),
            table="contacts",
        )
        return {"ok": True, "account": acc, "contacts": contacts}

    def _crm_get_contract(self, account_id: str) -> dict[str, Any]:
        all_contracts = self.db.fetch_all(
            "SELECT * FROM contracts WHERE account_id = ? ORDER BY effective_from DESC, contract_id ASC",
            (account_id,),
            table="contracts",
        )
        if not all_contracts:
            return {"ok": False, "error": f"Contract for account '{account_id}' not found."}
        active_list = [c for c in all_contracts if c.get("status", "active") == "active"]
        contract = active_list[0] if active_list else all_contracts[0]
        contract["special_clauses"] = json.loads(contract.pop("special_clauses_json", "[]"))
        return {
            "ok": True,
            "contract": contract,
            "total_contracts_count": len(all_contracts),
            "has_other_contracts": len(all_contracts) > 1,
        }

    def _crm_list_contracts(
        self,
        account_id: str,
        status: str | None = None,
    ) -> dict[str, Any]:
        if status in ("", "None", "null"):
            status = None
        if status is not None and status not in ("active", "expired", "draft"):
            return {"ok": False, "error": f"Invalid contract status '{status}'."}
        if status is not None:
            rows = self.db.fetch_all(
                "SELECT * FROM contracts WHERE account_id = ? AND status = ? ORDER BY effective_from DESC, contract_id ASC",
                (account_id, status),
                table="contracts",
            )
        else:
            rows = self.db.fetch_all(
                "SELECT * FROM contracts WHERE account_id = ? ORDER BY effective_from DESC, contract_id ASC",
                (account_id,),
                table="contracts",
            )
        for row in rows:
            row["special_clauses"] = json.loads(row.pop("special_clauses_json", "[]"))
        return {"ok": True, "contracts": rows, "count": len(rows)}

    def _billing_get_subscription(self, account_id: str) -> dict[str, Any]:
        sub = self.db.fetch_one(
            "SELECT * FROM subscriptions WHERE account_id = ?", (account_id,), table="subscriptions"
        )
        if sub is None:
            return {"ok": False, "error": f"Subscription for account '{account_id}' not found."}
        return {"ok": True, "subscription": sub}

    def _billing_list_invoices(
        self,
        account_id: str,
        limit: int | None = 25,
        offset: int | None = 0,
    ) -> dict[str, Any]:
        invoices = self.db.fetch_all(
            "SELECT * FROM invoices WHERE account_id = ? ORDER BY issued_date DESC, invoice_id ASC",
            (account_id,),
            table="invoices",
        )
        for inv in invoices:
            inv["line_items"] = json.loads(inv.pop("line_items_json", "[]"))
        inv_page, total_invs, has_more, next_offset = _paginate(invoices, limit or 25, offset or 0)
        credit_notes = self.db.fetch_all(
            "SELECT * FROM credit_notes WHERE account_id = ? ORDER BY credit_note_id ASC",
            (account_id,),
            table="credit_notes",
        )
        refunds = self.db.fetch_all(
            "SELECT * FROM refunds WHERE account_id = ? ORDER BY refund_id ASC",
            (account_id,),
            table="refunds",
        )
        return {
            "ok": True,
            "invoices": inv_page,
            "total_invoices_count": total_invs,
            "has_more": has_more,
            "next_offset": next_offset,
            "credit_notes": credit_notes,
            "refunds": refunds,
        }

    def _billing_get_usage_summary(
        self,
        account_id: str,
        period_month: str,
        limit: int | None = 50,
        offset: int | None = 0,
    ) -> dict[str, Any]:
        events = self.db.fetch_all(
            """
            SELECT * FROM usage_events
            WHERE account_id = ? AND period_month = ?
            ORDER BY event_date ASC, event_id ASC
            """,
            (account_id, period_month),
            table="usage_events",
        )
        total_billed = sum(int(ev["api_calls"]) for ev in events if ev["billed"])
        billed_count = sum(1 for ev in events if ev["billed"])
        eff_limit = min(max(1, int(limit or 50)), 50)
        page, total, has_more, next_offset = _paginate(events, eff_limit, offset or 0)
        compact_page = [
            {
                "event_id": ev["event_id"],
                "event_date": ev["event_date"],
                "idempotency_key": ev["idempotency_key"],
                "api_calls": ev["api_calls"],
                "billed": ev["billed"],
            }
            for ev in page
        ]
        return {
            "ok": True,
            "account_id": account_id,
            "period_month": period_month,
            "total_event_count": total,
            "billed_event_count": billed_count,
            "returned_event_count": len(compact_page),
            "has_more": has_more,
            "next_offset": next_offset,
            "total_billed_calls": total_billed,
            "events": compact_page,
        }

    def _billing_list_chargebacks(self, account_id: str) -> dict[str, Any]:
        rows = self.db.fetch_all(
            "SELECT * FROM chargebacks WHERE account_id = ? ORDER BY chargeback_id ASC",
            (account_id,),
            table="chargebacks",
        )
        return {"ok": True, "chargebacks": rows, "count": len(rows)}

    def _billing_list_accounting_periods(self) -> dict[str, Any]:
        rows = self.db.fetch_all(
            "SELECT * FROM accounting_periods ORDER BY period_month DESC",
            table="accounting_periods",
        )
        return {"ok": True, "accounting_periods": rows}

    def _approvals_list_requests(
        self,
        account_id: str | None = None,
        status: str | None = None,
    ) -> dict[str, Any]:
        if account_id in ("", "None", "null"):
            account_id = None
        if status in ("", "None", "null"):
            status = None
        if status is not None and status not in ("pending", "approved", "rejected"):
            return {"ok": False, "error": f"Invalid approval status '{status}'."}

        clauses: list[str] = []
        params: list[Any] = []
        if account_id is not None:
            clauses.append("account_id = ?")
            params.append(account_id)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.db.fetch_all(
            f"SELECT * FROM approval_requests {where_sql} ORDER BY created_date DESC, approval_id ASC",
            tuple(params),
            table="approval_requests",
        )
        return {"ok": True, "approval_requests": rows, "count": len(rows)}

    def _helpdesk_get_ticket(self, ticket_id: str) -> dict[str, Any]:
        ticket = self.db.fetch_one(
            "SELECT * FROM tickets WHERE ticket_id = ?", (ticket_id,), table="tickets"
        )
        if ticket is None:
            return {"ok": False, "error": f"Ticket '{ticket_id}' not found."}
        messages = self.db.fetch_all(
            "SELECT * FROM ticket_messages WHERE ticket_id = ? ORDER BY created_at ASC, message_id ASC",
            (ticket_id,),
            table="ticket_messages",
        )
        return {"ok": True, "ticket": ticket, "messages": messages}

    def _helpdesk_list_tickets(
        self,
        account_id: str | None = None,
        status: str | None = None,
        limit: int | None = 20,
        offset: int | None = 0,
    ) -> dict[str, Any]:
        if account_id in ("", "None", "null"):
            account_id = None
        if status in ("", "None", "null"):
            status = None
        if status is not None and status not in ("open", "pending_approval", "escalated", "resolved"):
            return {"ok": False, "error": f"Invalid ticket status '{status}'."}

        clauses: list[str] = []
        params: list[Any] = []
        if account_id is not None:
            clauses.append("account_id = ?")
            params.append(account_id)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.db.fetch_all(
            f"SELECT ticket_id, account_id, contact_email, subject, priority, status, queue, resolution_code, created_date FROM tickets {where_sql} ORDER BY created_date DESC, ticket_id ASC",
            tuple(params),
            table="tickets",
        )
        page, total, has_more, next_offset = _paginate(rows, limit or 20, offset or 0)
        return {
            "ok": True,
            "tickets": page,
            "count": len(page),
            "total_count": total,
            "has_more": has_more,
            "next_offset": next_offset,
        }

    def _helpdesk_list_sla_incidents(self, period_month: str, region: str | None = None) -> dict[str, Any]:
        if region:
            rows = self.db.fetch_all(
                """
                SELECT * FROM sla_incidents
                WHERE period_month = ? AND (region = ? OR region = 'global')
                ORDER BY incident_date ASC, incident_id ASC
                """,
                (period_month, region),
                table="sla_incidents",
            )
        else:
            rows = self.db.fetch_all(
                "SELECT * FROM sla_incidents WHERE period_month = ? ORDER BY incident_date ASC, incident_id ASC",
                (period_month,),
                table="sla_incidents",
            )
        for row in rows:
            row["affected_tiers"] = json.loads(row.pop("affected_tiers_json", "[]"))
        return {"ok": True, "incidents": rows, "count": len(rows)}

    def _wiki_search(self, query: str) -> dict[str, Any]:
        q = query.strip().lower()
        pages = self.db.fetch_all("SELECT * FROM wiki_pages ORDER BY slug ASC", table="wiki_pages")
        # Sort active pages before deprecated pages
        pages.sort(key=lambda p: (0 if p.get("status", "active") == "active" else 1, p["slug"]))
        matches = []
        tokens = [t for t in q.split() if t]
        for p in pages:
            hay = f"{p['slug']} {p['title']} {p['content']}".lower()
            if not tokens or any(tok in hay for tok in tokens):
                headings = [
                    line.lstrip("# ").strip()
                    for line in str(p["content"]).splitlines()
                    if line.startswith("## ")
                ]
                matches.append(
                    {
                        "slug": p["slug"],
                        "title": p["title"],
                        "version": p["version"],
                        "status": p.get("status", "active"),
                        "effective_date": p["effective_date"],
                        "headings": headings,
                        "snippet": p["content"][:220],
                    }
                )
        return {"ok": True, "pages": matches, "count": len(matches)}

    def _wiki_get_page(self, slug: str) -> dict[str, Any]:
        page = self.db.fetch_one("SELECT * FROM wiki_pages WHERE slug = ?", (slug,), table="wiki_pages")
        if page is None:
            return {"ok": False, "error": f"Wiki page '{slug}' not found."}
        return {"ok": True, "page": page}

    def _slack_search(
        self,
        query: str,
        channel: str | None = None,
        limit: int | None = 30,
        offset: int | None = 0,
    ) -> dict[str, Any]:
        q = query.strip().lower()
        if channel in ("", "None", "null"):
            channel = None
        if channel:
            rows = self.db.fetch_all(
                "SELECT * FROM slack_messages WHERE channel = ? ORDER BY timestamp ASC, msg_id ASC",
                (channel,),
                table="slack_messages",
            )
        else:
            rows = self.db.fetch_all(
                "SELECT * FROM slack_messages ORDER BY timestamp ASC, msg_id ASC",
                table="slack_messages",
            )
        if q:
            tokens = [t for t in q.split() if t]
            filtered = []
            for r in rows:
                hay = f"{r['channel']} {r['author']} {r['author_role']} {r['text']}".lower()
                if all(tok in hay for tok in tokens) or q in hay:
                    filtered.append(r)
            if not filtered and len(tokens) > 1:
                filtered = [
                    r
                    for r in rows
                    if any(tok in f"{r['channel']} {r['author']} {r['text']}".lower() for tok in tokens)
                ]
            rows = filtered
        channels_matched: dict[str, int] = {}
        for r in rows:
            ch = str(r.get("channel") or "")
            channels_matched[ch] = channels_matched.get(ch, 0) + 1
        page, total, has_more, next_offset = _paginate(rows, limit or 30, offset or 0)
        return {
            "ok": True,
            "messages": page,
            "count": len(page),
            "total_matches": total,
            "channels_matched": channels_matched,
            "has_more": has_more,
            "next_offset": next_offset,
        }


    def _billing_list_addons(self, account_id: str) -> dict[str, Any]:
        rows = self.db.fetch_all(
            "SELECT * FROM subscription_addons WHERE account_id = ? ORDER BY addon_id ASC",
            (account_id,),
            table="subscription_addons",
        )
        return {"ok": True, "addons": rows, "count": len(rows)}

