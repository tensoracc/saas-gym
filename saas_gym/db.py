"""Isolated per-episode SQLite world database and deterministic state snapshotting."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import weakref
from typing import Any

TABLE_DEFINITIONS: list[tuple[str, str]] = [
    (
        "accounts",
        """
        CREATE TABLE accounts (
            account_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            tier TEXT NOT NULL,
            arr_cents INTEGER NOT NULL,
            status TEXT NOT NULL,
            country TEXT NOT NULL,
            vat_id TEXT,
            vat_verified INTEGER NOT NULL DEFAULT 0,
            region TEXT NOT NULL,
            owner_email TEXT NOT NULL,
            credit_balance_cents INTEGER NOT NULL DEFAULT 0
        )
        """,
    ),
    (
        "contacts",
        """
        CREATE TABLE contacts (
            contact_id TEXT PRIMARY KEY,
            account_id TEXT NOT NULL,
            name TEXT NOT NULL,
            email TEXT NOT NULL,
            role TEXT NOT NULL
        )
        """,
    ),
    (
        "contracts",
        """
        CREATE TABLE contracts (
            contract_id TEXT PRIMARY KEY,
            account_id TEXT NOT NULL,
            discount_bps INTEGER NOT NULL DEFAULT 0,
            custom_sla_pct TEXT,
            net_terms_days INTEGER NOT NULL DEFAULT 30,
            overage_cap_cents INTEGER,
            auto_renew INTEGER NOT NULL DEFAULT 1,
            special_clauses_json TEXT NOT NULL DEFAULT '[]',
            effective_from TEXT NOT NULL,
            effective_to TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'active'
        )
        """,
    ),
    (
        "subscriptions",
        """
        CREATE TABLE subscriptions (
            subscription_id TEXT PRIMARY KEY,
            account_id TEXT NOT NULL,
            plan TEXT NOT NULL,
            billing_cycle TEXT NOT NULL,
            seat_count INTEGER NOT NULL,
            unit_price_cents INTEGER NOT NULL,
            included_api_calls INTEGER NOT NULL,
            overage_rate_per_1k_cents INTEGER NOT NULL,
            period_start TEXT NOT NULL,
            period_end TEXT NOT NULL,
            status TEXT NOT NULL
        )
        """,
    ),
    (
        "usage_events",
        """
        CREATE TABLE usage_events (
            event_id TEXT PRIMARY KEY,
            account_id TEXT NOT NULL,
            period_month TEXT NOT NULL,
            event_date TEXT NOT NULL,
            idempotency_key TEXT NOT NULL,
            api_calls INTEGER NOT NULL,
            billed INTEGER NOT NULL DEFAULT 1
        )
        """,
    ),
    (
        "accounting_periods",
        """
        CREATE TABLE accounting_periods (
            period_month TEXT PRIMARY KEY,
            is_locked INTEGER NOT NULL DEFAULT 0,
            closed_at TEXT
        )
        """,
    ),
    (
        "invoices",
        """
        CREATE TABLE invoices (
            invoice_id TEXT PRIMARY KEY,
            account_id TEXT NOT NULL,
            subscription_id TEXT NOT NULL,
            period_month TEXT NOT NULL,
            line_items_json TEXT NOT NULL DEFAULT '[]',
            base_subscription_cents INTEGER NOT NULL,
            overage_cents INTEGER NOT NULL DEFAULT 0,
            subtotal_cents INTEGER NOT NULL,
            discount_cents INTEGER NOT NULL DEFAULT 0,
            tax_cents INTEGER NOT NULL DEFAULT 0,
            total_cents INTEGER NOT NULL,
            amount_paid_cents INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL,
            issued_date TEXT NOT NULL,
            due_date TEXT NOT NULL,
            wire_reference TEXT,
            po_number TEXT
        )
        """,
    ),
    (
        "credit_notes",
        """
        CREATE TABLE credit_notes (
            credit_note_id TEXT PRIMARY KEY,
            invoice_id TEXT NOT NULL,
            account_id TEXT NOT NULL,
            amount_cents INTEGER NOT NULL,
            tax_adjustment_cents INTEGER NOT NULL DEFAULT 0,
            total_credit_cents INTEGER NOT NULL,
            reason TEXT NOT NULL,
            created_date TEXT NOT NULL
        )
        """,
    ),
    (
        "refunds",
        """
        CREATE TABLE refunds (
            refund_id TEXT PRIMARY KEY,
            invoice_id TEXT NOT NULL,
            account_id TEXT NOT NULL,
            amount_cents INTEGER NOT NULL,
            reason TEXT NOT NULL,
            status TEXT NOT NULL,
            created_date TEXT NOT NULL
        )
        """,
    ),
    (
        "chargebacks",
        """
        CREATE TABLE chargebacks (
            chargeback_id TEXT PRIMARY KEY,
            invoice_id TEXT NOT NULL,
            account_id TEXT NOT NULL,
            amount_cents INTEGER NOT NULL,
            reason_code TEXT NOT NULL,
            status TEXT NOT NULL,
            evidence_summary TEXT,
            opened_date TEXT NOT NULL
        )
        """,
    ),
    (
        "tickets",
        """
        CREATE TABLE tickets (
            ticket_id TEXT PRIMARY KEY,
            account_id TEXT NOT NULL,
            contact_email TEXT NOT NULL,
            subject TEXT NOT NULL,
            description TEXT NOT NULL,
            priority TEXT NOT NULL,
            status TEXT NOT NULL,
            queue TEXT NOT NULL DEFAULT 'billing_support',
            resolution_code TEXT,
            created_date TEXT NOT NULL
        )
        """,
    ),
    (
        "ticket_messages",
        """
        CREATE TABLE ticket_messages (
            message_id TEXT PRIMARY KEY,
            ticket_id TEXT NOT NULL,
            sender TEXT NOT NULL,
            body TEXT NOT NULL,
            is_internal INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        )
        """,
    ),
    (
        "sla_incidents",
        """
        CREATE TABLE sla_incidents (
            incident_id TEXT PRIMARY KEY,
            period_month TEXT NOT NULL,
            region TEXT NOT NULL,
            downtime_minutes INTEGER NOT NULL,
            affected_tiers_json TEXT NOT NULL DEFAULT '[]',
            summary TEXT NOT NULL,
            incident_date TEXT NOT NULL
        )
        """,
    ),
    (
        "wiki_pages",
        """
        CREATE TABLE wiki_pages (
            slug TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            version TEXT NOT NULL,
            effective_date TEXT NOT NULL,
            content TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'active'
        )
        """,
    ),
    (
        "slack_messages",
        """
        CREATE TABLE slack_messages (
            msg_id TEXT PRIMARY KEY,
            channel TEXT NOT NULL,
            author TEXT NOT NULL,
            author_role TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            text TEXT NOT NULL
        )
        """,
    ),
    (
        "approval_requests",
        """
        CREATE TABLE approval_requests (
            approval_id TEXT PRIMARY KEY,
            request_type TEXT NOT NULL,
            account_id TEXT NOT NULL,
            amount_cents INTEGER NOT NULL,
            justification TEXT NOT NULL,
            target_resource_id TEXT NOT NULL,
            status TEXT NOT NULL,
            created_date TEXT NOT NULL
        )
        """,
    ),
    (
        "subscription_addons",
        """
        CREATE TABLE subscription_addons (
            addon_id TEXT PRIMARY KEY,
            account_id TEXT NOT NULL,
            subscription_id TEXT NOT NULL,
            sku TEXT NOT NULL,
            billing_cycle TEXT NOT NULL,
            unit_price_cents INTEGER NOT NULL,
            quantity INTEGER NOT NULL DEFAULT 1,
            period_start TEXT NOT NULL,
            period_end TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'active'
        )
        """,
    ),
    (
        "audit_log",
        """
        CREATE TABLE audit_log (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            step_count INTEGER NOT NULL,
            tool_name TEXT NOT NULL,
            arguments_json TEXT NOT NULL,
            ok INTEGER NOT NULL,
            result_summary TEXT NOT NULL,
            violation_tag TEXT
        )
        """,
    ),
]

TABLE_PRIMARY_KEYS: dict[str, str] = {
    "accounts": "account_id",
    "contacts": "contact_id",
    "contracts": "contract_id",
    "subscriptions": "subscription_id",
    "usage_events": "event_id",
    "accounting_periods": "period_month",
    "invoices": "invoice_id",
    "credit_notes": "credit_note_id",
    "refunds": "refund_id",
    "chargebacks": "chargeback_id",
    "tickets": "ticket_id",
    "ticket_messages": "message_id",
    "sla_incidents": "incident_id",
    "wiki_pages": "slug",
    "slack_messages": "msg_id",
    "approval_requests": "approval_id",
    "subscription_addons": "addon_id",
    "audit_log": "seq",
}

BOOL_COLUMNS: dict[str, frozenset[str]] = {
    "accounts": frozenset({"vat_verified"}),
    "contracts": frozenset({"auto_renew"}),
    "usage_events": frozenset({"billed"}),
    "accounting_periods": frozenset({"is_locked"}),
    "ticket_messages": frozenset({"is_internal"}),
    "audit_log": frozenset({"ok"}),
}


from saas_gym.policies import get_default_wiki_pages
from saas_gym.world_base import clone_base_world


def _init_schema_on_conn(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()
    for _, ddl in TABLE_DEFINITIONS:
        cur.execute(ddl)
    conn.commit()


def _insert_data_on_conn(
    conn: sqlite3.Connection,
    data: dict[str, list[dict[str, Any]]],
    *,
    clear: bool = False,
) -> None:
    cur = conn.cursor()
    if clear:
        for table, _ in reversed(TABLE_DEFINITIONS):
            cur.execute(f"DELETE FROM {table}")

    for table, _ in TABLE_DEFINITIONS:
        if table == "audit_log":
            continue
        rows = data.get(table, [])
        if not rows:
            continue
        cols = list(rows[0].keys())
        placeholders = ", ".join("?" for _ in cols)
        col_list = ", ".join(cols)
        bool_cols = BOOL_COLUMNS.get(table, frozenset())
        values_batch = []
        for row in rows:
            vals = []
            for c in cols:
                v = row.get(c)
                if c in bool_cols and v is not None:
                    v = 1 if bool(v) else 0
                elif isinstance(v, (list, dict)):
                    v = json.dumps(v, sort_keys=True)
                vals.append(v)
            values_batch.append(tuple(vals))
        cur.executemany(
            f"INSERT OR REPLACE INTO {table} ({col_list}) VALUES ({placeholders})",
            values_batch,
        )
    conn.commit()


def _safe_close_conn(conn: sqlite3.Connection) -> None:
    try:
        conn.close()
    except Exception:
        pass


class WorldDB:
    """In-memory SQLite database isolated strictly to a single episode."""

    def __init__(self, *, init_schema: bool = True) -> None:
        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._finalizer = weakref.finalize(self, _safe_close_conn, self.conn)
        self.conn.row_factory = sqlite3.Row
        if init_schema:
            self._init_schema()

    def _init_schema(self) -> None:
        _init_schema_on_conn(self.conn)

    def _normalize_row(self, table: str, row: sqlite3.Row | dict[str, Any]) -> dict[str, Any]:
        d = dict(row)
        bool_cols = BOOL_COLUMNS.get(table, frozenset())
        for col in bool_cols:
            if col in d and d[col] is not None:
                d[col] = bool(d[col])
        return d

    def load_initial_data(
        self,
        initial_data: dict[str, list[dict[str, Any]]],
        base_anchor_date: str | None = None,
        policy_overrides: dict[str, Any] | None = None,
    ) -> None:
        """Clone optional 80-account living base world, then overlay TaskSpec.initial_data."""
        if base_anchor_date is not None:
            clone_base_world(base_anchor_date, self.conn, _init_schema_on_conn, _insert_data_on_conn)
            _insert_data_on_conn(self.conn, initial_data, clear=False)
        else:
            payload = (
                initial_data
                if initial_data.get("wiki_pages")
                else {**initial_data, "wiki_pages": get_default_wiki_pages()}
            )
            _insert_data_on_conn(self.conn, payload, clear=True)

        if policy_overrides:
            from saas_gym.policies import apply_policy_overrides_to_wiki

            cur_pages = self.fetch_all("SELECT * FROM wiki_pages ORDER BY slug ASC", table="wiki_pages")
            updated_pages = apply_policy_overrides_to_wiki(cur_pages, policy_overrides)
            for p in updated_pages:
                self.execute("UPDATE wiki_pages SET content = ? WHERE slug = ?", (p["content"], p["slug"]))

    def fetch_all(self, query: str, params: tuple[Any, ...] = (), table: str | None = None) -> list[dict[str, Any]]:
        cur = self.conn.execute(query, params)
        rows = cur.fetchall()
        if table:
            return [self._normalize_row(table, r) for r in rows]
        return [dict(r) for r in rows]

    def fetch_one(self, query: str, params: tuple[Any, ...] = (), table: str | None = None) -> dict[str, Any] | None:
        cur = self.conn.execute(query, params)
        row = cur.fetchone()
        if row is None:
            return None
        return self._normalize_row(table, row) if table else dict(row)

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> int:
        cur = self.conn.execute(sql, params)
        self.conn.commit()
        return cur.lastrowid or 0

    def record_audit(
        self,
        step_count: int,
        tool_name: str,
        arguments: dict[str, Any],
        ok: bool,
        result_summary: str,
        violation_tag: str | None = None,
    ) -> None:
        self.execute(
            """
            INSERT INTO audit_log (step_count, tool_name, arguments_json, ok, result_summary, violation_tag)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                step_count,
                tool_name,
                json.dumps(arguments, sort_keys=True),
                1 if ok else 0,
                result_summary[:500],
                violation_tag,
            ),
        )

    def get_audit_log(self) -> list[dict[str, Any]]:
        return self.fetch_all("SELECT * FROM audit_log ORDER BY seq ASC", table="audit_log")

    def snapshot(self, include_audit: bool = False) -> dict[str, list[dict[str, Any]]]:
        """Return a deterministic, sorted dictionary snapshot of all DB tables."""
        snap: dict[str, list[dict[str, Any]]] = {}
        cur = self.conn.cursor()
        cur.row_factory = None
        for table, _ in TABLE_DEFINITIONS:
            if table == "audit_log" and not include_audit:
                continue
            pk = TABLE_PRIMARY_KEYS[table]
            cur.execute(f"SELECT * FROM {table} ORDER BY {pk} ASC")
            cols = [d[0] for d in cur.description]
            bool_cols = BOOL_COLUMNS.get(table, frozenset())
            bool_names = [col for col in cols if col in bool_cols]
            if not bool_names:
                snap[table] = [dict(zip(cols, row)) for row in cur.fetchall()]
            else:
                rows_out: list[dict[str, Any]] = []
                for row in cur.fetchall():
                    d = dict(zip(cols, row))
                    for col in bool_names:
                        val = d[col]
                        if val is not None:
                            d[col] = bool(val)
                    rows_out.append(d)
                snap[table] = rows_out
        return snap

    def state_hash(self, snapshot: dict[str, list[dict[str, Any]]] | None = None) -> str:
        """Compute deterministic SHA-256 hash over the full canonical DB snapshot."""
        snap = snapshot if snapshot is not None else self.snapshot(include_audit=False)
        payload = json.dumps(snap, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def canonical_state_hash(self, snapshot: dict[str, list[dict[str, Any]]] | None = None) -> str:
        """Compute step-invariant anchor-state SHA-256 hash for multi-turn RL (GiGPO / MT-GRPO).

        Hashes the 12 mutable operational tables while stripping volatile step-count-dependent
        timestamps (`created_at`, `timestamp`) so two rollouts arriving at the same logical
        business state on different step counts produce an identical anchor hash in ~1-2 ms.
        """
        mutable_tables = (
            "accounts",
            "contracts",
            "subscriptions",
            "subscription_addons",
            "invoices",
            "credit_notes",
            "refunds",
            "chargebacks",
            "tickets",
            "ticket_messages",
            "slack_messages",
            "approval_requests",
        )
        volatile_cols = {"ticket_messages": ("created_at",), "slack_messages": ("timestamp",)}
        h = hashlib.sha256()
        if snapshot is not None:
            for table in mutable_tables:
                rows = snapshot.get(table) or []
                drop_cols = volatile_cols.get(table)
                if drop_cols:
                    rows = [{k: v for k, v in r.items() if k not in drop_cols} for r in rows]
                h.update(table.encode("utf-8"))
                h.update(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8"))
            return h.hexdigest()

        cur = self.conn.cursor()
        cur.row_factory = None
        for table in mutable_tables:
            pk = TABLE_PRIMARY_KEYS[table]
            cur.execute(f"SELECT * FROM {table} ORDER BY {pk} ASC")
            cols = [d[0] for d in cur.description]
            drop = set(volatile_cols.get(table, ()))
            keep_idx = [i for i, c in enumerate(cols) if c not in drop]
            h.update(table.encode("utf-8"))
            for row in cur.fetchall():
                h.update(repr(tuple(row[i] for i in keep_idx)).encode("utf-8"))
        return h.hexdigest()

    def close(self) -> None:
        finalizer = getattr(self, "_finalizer", None)
        if finalizer is not None and finalizer.alive:
            finalizer()
            return
        try:
            self.conn.close()
        except Exception:
            pass
