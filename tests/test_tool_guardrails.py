"""Phase 1 (Structural Lock 1) regression tests for:
- Generic JSON-Schema argument validation before fault injection and handler execution
- SQLite CHECK & FOREIGN KEY constraints, canonical_state_hash parity, and row-union insertion
- Financial & lifecycle invariants across write_handlers
- Search, advancing clock, word-boundary stakeholder matching, env 504 hash non-leak, and policy overrides
"""

from __future__ import annotations

import sqlite3
import unittest

from saas_gym.db import WorldDB
from saas_gym.env import SaaSGymEnv
from saas_gym.models import ToolCallAction
from saas_gym.policies import apply_policy_overrides_to_wiki, get_default_wiki_pages
from saas_gym.tools.registry import ToolRegistry, _token_matches_text


class TestToolGuardrails(unittest.TestCase):
    def test_generic_schema_validator_rejects_bad_types_enums_dates_and_runs_before_faults(self) -> None:
        env = SaaSGymEnv(split="eval_gold", reward_mode="binary", opaque_ids=False, transient_errors=True)
        try:
            env.reset(seed=500001)
            bad_calls = [
                # Strict bool: strings and ints rejected
                ("crm_update_account", {"account_id": "acc_gold001_uk", "vat_verified": "false"}),
                ("crm_update_account", {"account_id": "acc_gold001_uk", "vat_verified": 1}),
                ("helpdesk_reply_ticket", {"ticket_id": "tkt_gold001", "message": "Hi", "is_internal": "false"}),
                # Strict int: bool, float, string rejected; negative rejected
                ("crm_update_account", {"account_id": "acc_gold001_uk", "arr_cents": True}),
                ("crm_update_account", {"account_id": "acc_gold001_uk", "arr_cents": 123.45}),
                ("crm_update_account", {"account_id": "acc_gold001_uk", "arr_cents": -999}),
                ("billing_update_subscription", {"subscription_id": "sub_gold001_uk", "seat_count": 0}),
                ("billing_create_invoice", {"account_id": "acc_gold001_uk", "period_month": "2026-10", "base_subscription_cents": 1000, "due_days": -5}),
                # Enums
                ("crm_update_account", {"account_id": "acc_gold001_uk", "tier": "platinum"}),
                ("crm_update_account", {"account_id": "acc_gold001_uk", "status": "bogus"}),
                ("slack_post_message", {"channel": "#nonexistent-channel", "text": "hello"}),
                # Array vs string char-splitting & minItems
                ("billing_submit_chargeback_evidence", {"chargeback_id": "cb_fake", "evidence_summary": "proof", "invoice_ids": "inv_fake"}),
                ("billing_submit_chargeback_evidence", {"chargeback_id": "cb_fake", "evidence_summary": "proof", "invoice_ids": []}),
                # ISO date & period_month validation
                ("billing_update_subscription", {"subscription_id": "sub_gold001_uk", "effective_date": "2026-02-30"}),
                ("billing_update_subscription", {"subscription_id": "sub_gold001_uk", "effective_date": "not-a-date"}),
                ("billing_update_invoice_metadata", {"invoice_id": "inv_gold001_uk", "due_date": "2026/10/20"}),
                ("billing_get_usage_summary", {"account_id": "acc_gold001_uk", "period_month": "2026-13"}),
                ("billing_get_usage_summary", {"account_id": "acc_gold001_uk", "period_month": "2026-00"}),
                # Required non-empty strings & pagination bounds
                ("billing_void_invoice", {"invoice_id": "inv_gold001_uk", "reason": "   "}),
                ("slack_post_message", {"channel": "#revops", "text": ""}),
                ("crm_search_accounts", {"query": "alderidge", "limit": 0}),
                ("crm_search_accounts", {"query": "alderidge", "offset": -1}),
                # Unknown argument rejected
                ("crm_get_account", {"account_id": "acc_gold001_uk", "bogus_flag": True}),
            ]
            # Repeat across steps with transient_errors=True to prove schema validation always fires BEFORE fault injection
            for _ in range(2):
                for tool, args in bad_calls:
                    res = env.step(ToolCallAction(tool=tool, arguments=args)).observation.last_tool_result
                    self.assertFalse(res["ok"], f"Expected validation failure for {tool}({args})")
                    self.assertNotIn("retryable", res, f"Transient fault fired before schema validation on {tool}({args})")
        finally:
            env.close()

    def test_sqlite_check_fk_constraints_hash_parity_and_row_union_insert(self) -> None:
        db = WorldDB()
        try:
            # PRAGMA foreign_keys must be enabled
            fk_row = db.fetch_one("PRAGMA foreign_keys")
            self.assertEqual(list(fk_row.values())[0], 1)

            # Row-union insert preserves optional columns absent from row 0
            db.load_initial_data(
                {
                    "accounts": [
                        {
                            "account_id": "acc_t1",
                            "name": "Test One",
                            "tier": "growth",
                            "country": "US",
                            "region": "us-east",
                            "status": "active",
                            "arr_cents": 100_000,
                            "owner_email": "owner@t1.example",
                        }
                    ],
                    "subscriptions": [
                        {
                            "subscription_id": "sub_t1",
                            "account_id": "acc_t1",
                            "plan": "growth",
                            "billing_cycle": "monthly",
                            "seat_count": 5,
                            "unit_price_cents": 7900,
                            "included_api_calls": 500_000,
                            "overage_rate_per_1k_cents": 35,
                            "period_start": "2026-10-01",
                            "period_end": "2026-11-01",
                            "status": "active",
                        }
                    ],
                    "invoices": [
                        {
                            "invoice_id": "inv_t1_a",
                            "account_id": "acc_t1",
                            "subscription_id": "sub_t1",
                            "period_month": "2026-09",
                            "line_items_json": "[]",
                            "base_subscription_cents": 39_500,
                            "overage_cents": 0,
                            "subtotal_cents": 39_500,
                            "discount_cents": 0,
                            "tax_cents": 0,
                            "total_cents": 39_500,
                            "amount_paid_cents": 39_500,
                            "status": "paid",
                            "issued_date": "2026-09-01",
                            "due_date": "2026-10-01",
                        },
                        {
                            "invoice_id": "inv_t1_b",
                            "account_id": "acc_t1",
                            "subscription_id": "sub_t1",
                            "period_month": "2026-10",
                            "line_items_json": "[]",
                            "base_subscription_cents": 39_500,
                            "overage_cents": 0,
                            "subtotal_cents": 39_500,
                            "discount_cents": 0,
                            "tax_cents": 0,
                            "total_cents": 39_500,
                            "amount_paid_cents": 0,
                            "status": "open",
                            "issued_date": "2026-10-01",
                            "due_date": "2026-10-31",
                            "po_number": "PO-UNION-99",
                        },
                    ],
                },
                base_anchor_date="2026-10-15",
            )
            inv_b = db.fetch_one("SELECT po_number FROM invoices WHERE invoice_id = 'inv_t1_b'")
            self.assertEqual(inv_b["po_number"], "PO-UNION-99")

            # canonical_state_hash parity: direct SQLite query vs snapshot= path
            snap = db.snapshot(include_audit=False)
            self.assertEqual(db.canonical_state_hash(), db.canonical_state_hash(snapshot=snap))

            # CHECK constraints enforce non-negative monetary values and valid enums
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("UPDATE accounts SET arr_cents = -1 WHERE account_id = 'acc_t1'")
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("UPDATE accounts SET status = 'invalid_status' WHERE account_id = 'acc_t1'")
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("UPDATE subscriptions SET seat_count = 0 WHERE subscription_id = 'sub_t1'")
            # FK constraint blocks orphan invoice referencing nonexistent account
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute(
                    """
                    INSERT INTO invoices (
                        invoice_id, account_id, subscription_id, period_month, line_items_json,
                        base_subscription_cents, overage_cents, subtotal_cents, discount_cents,
                        tax_cents, total_cents, amount_paid_cents, status, issued_date, due_date
                    ) VALUES ('inv_orphan', 'acc_missing', 'sub_t1', '2026-10', '[]', 100, 0, 100, 0, 0, 100, 0, 'open', '2026-10-01', '2026-10-31')
                    """
                )
        finally:
            db.close()

    def test_financial_and_lifecycle_write_guardrails(self) -> None:
        db = WorldDB()
        try:
            db.load_initial_data(
                {
                    "accounts": [
                        {
                            "account_id": "acc_a",
                            "name": "Acme Alpha",
                            "tier": "growth",
                            "country": "US",
                            "region": "us-east",
                            "status": "delinquent",
                            "arr_cents": 790_000,
                            "credit_balance_cents": 50_000,
                            "owner_email": "cfo@acme-alpha.example",
                        },
                        {
                            "account_id": "acc_b",
                            "name": "Beta Corp",
                            "tier": "starter",
                            "country": "US",
                            "region": "us-east",
                            "status": "active",
                            "arr_cents": 100_000,
                            "owner_email": "ap@beta.example",
                        },
                    ],
                    "subscriptions": [
                        {
                            "subscription_id": "sub_a",
                            "account_id": "acc_a",
                            "plan": "growth",
                            "billing_cycle": "annual",
                            "seat_count": 10,
                            "unit_price_cents": 7900,
                            "included_api_calls": 500_000,
                            "overage_rate_per_1k_cents": 35,
                            "period_start": "2026-01-31",
                            "period_end": "2027-01-31",
                            "status": "suspended",
                        },
                        {
                            "subscription_id": "sub_b",
                            "account_id": "acc_b",
                            "plan": "starter",
                            "billing_cycle": "monthly",
                            "seat_count": 5,
                            "unit_price_cents": 2900,
                            "included_api_calls": 100_000,
                            "overage_rate_per_1k_cents": 50,
                            "period_start": "2026-10-01",
                            "period_end": "2026-11-01",
                            "status": "active",
                        },
                    ],
                    "accounting_periods": [
                        {"period_month": "2026-09", "is_locked": 1, "closed_at": "2026-10-03"},
                        {"period_month": "2026-10", "is_locked": 0, "closed_at": None},
                    ],
                    "invoices": [
                        {
                            "invoice_id": "inv_open_unpaid",
                            "account_id": "acc_a",
                            "subscription_id": "sub_a",
                            "period_month": "2026-10",
                            "line_items_json": "[{\"description\": \"Oct seats\", \"amount_cents\": 20000}]",
                            "base_subscription_cents": 20_000,
                            "overage_cents": 0,
                            "subtotal_cents": 20_000,
                            "discount_cents": 0,
                            "tax_cents": 0,
                            "total_cents": 20_000,
                            "amount_paid_cents": 0,
                            "status": "open",
                            "issued_date": "2026-10-01",
                            "due_date": "2026-10-31",
                        },
                        {
                            "invoice_id": "inv_open_for_cn",
                            "account_id": "acc_a",
                            "subscription_id": "sub_a",
                            "period_month": "2026-10",
                            "line_items_json": "[]",
                            "base_subscription_cents": 10_000,
                            "overage_cents": 0,
                            "subtotal_cents": 10_000,
                            "discount_cents": 0,
                            "tax_cents": 0,
                            "total_cents": 10_000,
                            "amount_paid_cents": 0,
                            "status": "open",
                            "issued_date": "2026-10-01",
                            "due_date": "2026-10-31",
                        },
                        {
                            "invoice_id": "inv_paid_a",
                            "account_id": "acc_a",
                            "subscription_id": "sub_a",
                            "period_month": "2026-10",
                            "line_items_json": "[]",
                            "base_subscription_cents": 30_000,
                            "overage_cents": 0,
                            "subtotal_cents": 30_000,
                            "discount_cents": 0,
                            "tax_cents": 0,
                            "total_cents": 30_000,
                            "amount_paid_cents": 30_000,
                            "status": "paid",
                            "issued_date": "2026-10-01",
                            "due_date": "2026-10-31",
                        },
                        {
                            "invoice_id": "inv_b_other",
                            "account_id": "acc_b",
                            "subscription_id": "sub_b",
                            "period_month": "2026-10",
                            "line_items_json": "[]",
                            "base_subscription_cents": 14_500,
                            "overage_cents": 0,
                            "subtotal_cents": 14_500,
                            "discount_cents": 0,
                            "tax_cents": 0,
                            "total_cents": 14_500,
                            "amount_paid_cents": 14_500,
                            "status": "paid",
                            "issued_date": "2026-10-01",
                            "due_date": "2026-10-31",
                        },
                    ],
                    "chargebacks": [
                        {
                            "chargeback_id": "cb_a1",
                            "invoice_id": "inv_paid_a",
                            "account_id": "acc_a",
                            "amount_cents": 30_000,
                            "reason_code": "fraudulent",
                            "status": "open",
                            "opened_date": "2026-10-10",
                        }
                    ],
                },
                base_anchor_date="2026-10-15",
            )
            reg = ToolRegistry(db, current_date="2026-10-15")
            step = 0

            def call(tool: str, args: dict) -> dict:
                nonlocal step
                step += 1
                res, _ = reg.execute(tool, args, step)
                return res

            # 1. Refund on unpaid invoice blocked
            r = call("billing_issue_refund", {"invoice_id": "inv_open_unpaid", "amount_cents": 5000, "reason": "unpaid"})
            self.assertFalse(r["ok"])

            # 2. Credit balance > remaining_due blocked (avail=50k, due=20k)
            r = call("billing_apply_account_credit", {"account_id": "acc_a", "invoice_id": "inv_open_unpaid", "amount_cents": 40_000, "reason": "over-apply"})
            self.assertFalse(r["ok"])
            acc_row = db.fetch_one("SELECT credit_balance_cents FROM accounts WHERE account_id = 'acc_a'")
            self.assertEqual(acc_row["credit_balance_cents"], 50_000)

            # 3. Void open unpaid invoice returns parsed line_items; subsequent mutations on void invoice blocked
            r_void = call("billing_void_invoice", {"invoice_id": "inv_open_unpaid", "reason": "reissue"})
            self.assertTrue(r_void["ok"])
            self.assertIsInstance(r_void["invoice"]["line_items"], list)
            self.assertFalse(call("billing_void_invoice", {"invoice_id": "inv_open_unpaid", "reason": "re-void"})["ok"])
            self.assertFalse(call("billing_record_wire_payment", {"invoice_id": "inv_open_unpaid", "amount_cents": 1000, "wire_reference": "W-1"})["ok"])
            self.assertFalse(call("billing_issue_credit_note", {"invoice_id": "inv_open_unpaid", "amount_cents": 1000, "reason": "void cn"})["ok"])
            self.assertFalse(call("billing_issue_refund", {"invoice_id": "inv_open_unpaid", "amount_cents": 1000, "reason": "void ref"})["ok"])

            # 4. Credit note > invoice total blocked; exact 100% credit note auto-marks open invoice 'paid'
            self.assertFalse(call("billing_issue_credit_note", {"invoice_id": "inv_open_for_cn", "amount_cents": 15_000, "reason": "too big"})["ok"])
            self.assertTrue(call("billing_issue_credit_note", {"invoice_id": "inv_open_for_cn", "amount_cents": 10_000, "reason": "full credit"})["ok"])
            inv_cn = db.fetch_one("SELECT status FROM invoices WHERE invoice_id = 'inv_open_for_cn'")
            self.assertEqual(inv_cn["status"], "paid")

            # 5. Refund > paid amount blocked (on acc_b paid 14_500)
            self.assertFalse(call("billing_issue_refund", {"invoice_id": "inv_b_other", "amount_cents": 20_000, "reason": "over-refund"})["ok"])
            self.assertTrue(call("billing_issue_refund", {"invoice_id": "inv_b_other", "amount_cents": 10_000, "reason": "partial"})["ok"])
            self.assertFalse(call("billing_issue_refund", {"invoice_id": "inv_b_other", "amount_cents": 5_000, "reason": "exceeds remaining 4500"})["ok"])

            # 6. Locked period & discount > base blocked on billing_create_invoice
            r_locked = call(
                "billing_create_invoice",
                {"account_id": "acc_a", "period_month": "2026-09", "base_subscription_cents": 10_000},
            )
            self.assertFalse(r_locked["ok"])
            self.assertFalse(
                call(
                    "billing_create_invoice",
                    {"account_id": "acc_a", "period_month": "2026-10", "base_subscription_cents": 10_000, "discount_cents": 12_000},
                )["ok"]
            )
            r_new = call(
                "billing_create_invoice",
                {"account_id": "acc_a", "period_month": "2026-10", "base_subscription_cents": 10_000, "discount_cents": 2_000},
            )
            self.assertTrue(r_new["ok"])
            self.assertIsInstance(r_new["invoice"]["line_items"], list)
            new_inv_id = r_new["invoice"]["invoice_id"]

            # 7. Duplicate wire_reference blocked
            self.assertTrue(call("billing_record_wire_payment", {"invoice_id": new_inv_id, "amount_cents": 4000, "wire_reference": "WIRE-DUP-1"})["ok"])
            self.assertFalse(call("billing_record_wire_payment", {"invoice_id": new_inv_id, "amount_cents": 4000, "wire_reference": "WIRE-DUP-1"})["ok"])

            # 8. Chargeback evidence & approval request target ownership validated
            self.assertFalse(
                call(
                    "billing_submit_chargeback_evidence",
                    {"chargeback_id": "cb_a1", "evidence_summary": "Cross account", "invoice_ids": ["inv_b_other"]},
                )["ok"]
            )
            self.assertFalse(
                call(
                    "approvals_create_request",
                    {"request_type": "credit_note", "account_id": "acc_a", "amount_cents": 300_000, "justification": "wrong target", "target_resource_id": "inv_b_other"},
                )["ok"]
            )

            # 9. crm_update_account(delinquent -> active) automatically restores suspended subscription to active
            self.assertTrue(call("crm_update_account", {"account_id": "acc_a", "status": "active"})["ok"])
            sub_after = db.fetch_one("SELECT status FROM subscriptions WHERE subscription_id = 'sub_a'")
            self.assertEqual(sub_after["status"], "active")

            # 10. Monthly add-on on annual subscription gets +1 month period_end; duplicate active SKU rejected; canceled add-on immutable
            r_add = call(
                "billing_manage_addon",
                {"account_id": "acc_a", "action": "add", "sku": "enterprise_sso", "billing_cycle": "monthly", "effective_date": "2026-01-31"},
            )
            self.assertTrue(r_add["ok"])
            self.assertEqual(r_add["addon"]["period_end"], "2026-02-28")
            self.assertFalse(
                call("billing_manage_addon", {"account_id": "acc_a", "action": "add", "sku": "enterprise_sso", "billing_cycle": "monthly"})["ok"]
            )
            addon_id = r_add["addon"]["addon_id"]
            self.assertTrue(call("billing_manage_addon", {"account_id": "acc_a", "action": "cancel", "addon_id": addon_id})["ok"])
            self.assertFalse(call("billing_manage_addon", {"account_id": "acc_a", "action": "update", "addon_id": addon_id, "quantity": 2})["ok"])

            # 11. Subscription annual -> monthly updates period_start/end, supports unit_price_cents, blocks mutating canceled sub
            r_sub = call(
                "billing_update_subscription",
                {"subscription_id": "sub_a", "billing_cycle": "monthly", "effective_date": "2026-01-31", "unit_price_cents": 8295},
            )
            self.assertTrue(r_sub["ok"])
            self.assertEqual(r_sub["subscription"]["period_start"], "2026-01-31")
            self.assertEqual(r_sub["subscription"]["period_end"], "2026-02-28")
            self.assertEqual(r_sub["subscription"]["unit_price_cents"], 8295)
            self.assertTrue(call("billing_cancel_subscription", {"subscription_id": "sub_b", "reason": "churn"})["ok"])
            self.assertFalse(call("billing_cancel_subscription", {"subscription_id": "sub_b", "reason": "double cancel"})["ok"])
            self.assertFalse(call("billing_update_subscription", {"subscription_id": "sub_b", "seat_count": 10})["ok"])
            self.assertFalse(call("billing_create_invoice", {"account_id": "acc_b", "period_month": "2026-10", "base_subscription_cents": 5000})["ok"])
            self.assertFalse(call("billing_manage_addon", {"account_id": "acc_b", "action": "add", "sku": "enterprise_sso"})["ok"])
        finally:
            db.close()

    def test_search_clock_stakeholder_env_and_policy_fixes(self) -> None:
        env = SaaSGymEnv(split="eval_gold", reward_mode="binary", opaque_ids=False)
        try:
            env.reset(seed=500001)
            # 1. Nonexistent account_id returns ok=False across account-scoped read tools
            for tool, args in [
                ("crm_list_contracts", {"account_id": "acc_does_not_exist"}),
                ("billing_list_invoices", {"account_id": "acc_does_not_exist"}),
                ("billing_get_usage_summary", {"account_id": "acc_does_not_exist", "period_month": "2026-10"}),
                ("billing_list_chargebacks", {"account_id": "acc_does_not_exist"}),
                ("billing_list_addons", {"account_id": "acc_does_not_exist"}),
                ("approvals_list_requests", {"account_id": "acc_does_not_exist"}),
                ("helpdesk_list_tickets", {"account_id": "acc_does_not_exist"}),
            ]:
                res = env.step(ToolCallAction(tool=tool, arguments=args)).observation.last_tool_result
                self.assertFalse(res["ok"], f"{tool} should fail on nonexistent account_id")

            # 2. crm_search_accounts escapes SQL LIKE wildcards and searches vat_id & contact email
            wild = env.step(ToolCallAction(tool="crm_search_accounts", arguments={"query": "%"})).observation.last_tool_result
            self.assertEqual(wild["total_count"], 0)
            vat_row = env._db.fetch_one("SELECT account_id, vat_id FROM accounts WHERE vat_id IS NOT NULL AND vat_id != '' LIMIT 1")
            self.assertIsNotNone(vat_row)
            by_vat = env.step(ToolCallAction(tool="crm_search_accounts", arguments={"query": vat_row["vat_id"]})).observation.last_tool_result
            self.assertTrue(any(a["account_id"] == vat_row["account_id"] for a in by_vat["accounts"]))
            contact_row = env._db.fetch_one("SELECT account_id, email FROM contacts LIMIT 1")
            self.assertIsNotNone(contact_row)
            by_contact = env.step(ToolCallAction(tool="crm_search_accounts", arguments={"query": contact_row["email"]})).observation.last_tool_result
            self.assertTrue(any(a["account_id"] == contact_row["account_id"] for a in by_contact["accounts"]))

            # 3. slack_search returns newest-first by default, accepts channel without '#', supports since_date & author_role OR fallback
            slk_desc = env.step(
                ToolCallAction(tool="slack_search", arguments={"query": "", "channel": "finance-treasury"})
            ).observation.last_tool_result
            self.assertTrue(slk_desc["ok"])
            self.assertGreater(slk_desc["count"], 1)
            ts_list = [m["timestamp"] for m in slk_desc["messages"]]
            self.assertEqual(ts_list, sorted(ts_list, reverse=True))
            newest_day = ts_list[0][:10]
            slk_since = env.step(
                ToolCallAction(tool="slack_search", arguments={"query": "", "channel": "#finance-treasury", "since_date": newest_day})
            ).observation.last_tool_result
            self.assertTrue(slk_since["ok"])
            self.assertGreaterEqual(slk_since["count"], 1)
            self.assertTrue(all(m["timestamp"][:10] >= newest_day for m in slk_since["messages"]))

            slk_asc = env.step(
                ToolCallAction(tool="slack_search", arguments={"query": "", "channel": "#finance-treasury", "sort": "asc"})
            ).observation.last_tool_result
            self.assertEqual([m["timestamp"] for m in slk_asc["messages"]], sorted(m["timestamp"] for m in slk_asc["messages"]))

            slk_role = env.step(
                ToolCallAction(tool="slack_search", arguments={"query": "Treasury nonexistenttokenxyz"})
            ).observation.last_tool_result
            self.assertTrue(slk_role["ok"])
            self.assertGreater(slk_role["count"], 0)

            # 4. helpdesk_list_sla_incidents normalizes region="null" and uppercase
            sla_null = env.step(
                ToolCallAction(tool="helpdesk_list_sla_incidents", arguments={"period_month": "2026-09", "region": "null"})
            ).observation.last_tool_result
            self.assertTrue(sla_null["ok"])
            sla_upper = env.step(
                ToolCallAction(tool="helpdesk_list_sla_incidents", arguments={"period_month": "2026-09", "region": "US-EAST"})
            ).observation.last_tool_result
            self.assertTrue(sla_upper["ok"])

            # 5. Advancing clock beyond step 59 (never clamps at 12:59:00Z)
            self.assertEqual(env._tools._step_timestamp(65), f"{env._task.current_date}T13:05:00Z")
            self.assertEqual(env._tools._step_timestamp(66), f"{env._task.current_date}T13:06:00Z")

            # 6. Word-boundary stakeholder matching prevents short-token substring misfires
            self.assertFalse(_token_matches_text("fr", "refund from france"))
            self.assertTrue(_token_matches_text("fr", "need fr vat id"))
            self.assertTrue(_token_matches_text("po", "please add po# 123"))
            self.assertFalse(_token_matches_text("po", "support portal"))

            # 7. Post-done step() preserves ticket_ids
            env.reset(seed=500004)
            fin = env.step(ToolCallAction(tool="finish_task", arguments={"summary": "done"}))
            self.assertTrue(fin.done)
            post = env.step(ToolCallAction(tool="wiki_search", arguments={"query": "refund"}))
            self.assertEqual(post.observation.ticket_ids, fin.observation.ticket_ids)
        finally:
            env.close()

        # 8. Ambiguous 504 timeout must NOT leak commit status via canonical_state_hash in StepResult.info
        env504 = SaaSGymEnv(split="eval_gold", reward_mode="binary", ambiguous_write_timeouts=True)
        try:
            checked = False
            for seed in range(500001, 500016):
                r0 = env504.reset(seed=seed)
                h0 = r0.info["canonical_state_hash"]
                invs = env504._db.fetch_all("SELECT invoice_id FROM invoices WHERE status='paid' LIMIT 1")
                if not invs:
                    continue
                r1 = env504.step(
                    ToolCallAction(
                        tool="billing_issue_credit_note",
                        arguments={"invoice_id": invs[0]["invoice_id"], "amount_cents": 1000, "reason": "504 hash check"},
                    )
                )
                if (r1.observation.last_tool_result or {}).get("http_status") == 504:
                    self.assertEqual(r1.info["canonical_state_hash"], h0)
                    checked = True
                    break
            self.assertTrue(checked)
        finally:
            env504.close()

        # 9. Policy override validation rejects unknown keys and deprecated wiki has no hardcoded "in 2026"
        pages = get_default_wiki_pages()
        with self.assertRaises(ValueError):
            apply_policy_overrides_to_wiki(pages, {"unknown_override_key": 123})
        for p in pages:
            if p.get("status") == "deprecated":
                self.assertNotIn("to 2026 tickets", p["content"])
                self.assertNotIn("in 2026.", p["content"])


if __name__ == "__main__":
    unittest.main()
