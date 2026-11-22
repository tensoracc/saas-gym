"""Unit tests for runtime hardening primitives:
- Default seeded bijective ID aliasing (`opaque_ids=True`) across background and scenario rows
- Episode-scoped dynamic `policy_overrides` (wiki synchronization + ToolRegistry enforcement)
- Opt-in post-write ambiguous 504 timeout fault injection (`ambiguous_write_timeouts=True`)
- Timestamp-invariant `canonical_state_hash` for multi-turn RL state-equivalence grouping (GiGPO / MT-GRPO)
"""

from __future__ import annotations

import re
import unittest

from saas_gym.env import SaaSGymEnv
from saas_gym.models import ToolCallAction


class TestRuntimeHardening(unittest.TestCase):
    def test_opaque_ids_enabled_by_default_deterministic_and_zero_bg_leaks(self) -> None:
        env1 = SaaSGymEnv(split="eval_gold", reward_mode="binary")
        env2 = SaaSGymEnv(split="eval_gold", reward_mode="binary")
        env_debug = SaaSGymEnv(split="eval_gold", reward_mode="binary", opaque_ids=False, opaque_task_id=False)
        try:
            r1 = env1.reset(seed=500001)
            r2 = env2.reset(seed=500001)
            # 100% deterministic across independent default envs
            self.assertEqual(r1.info["state_hash"], r2.info["state_hash"])
            self.assertEqual(r1.observation.ticket_id, r2.observation.ticket_id)
            self.assertEqual(r1.observation.prompt, r2.observation.prompt)

            # No `_bg_` or semantic fixture IDs remain anywhere in primary keys by default
            snap = env1._db.snapshot(include_audit=False)
            acc_ids = [a["account_id"] for a in snap["accounts"]]
            inv_ids = [i["invoice_id"] for i in snap["invoices"]]
            tkt_ids = [t["ticket_id"] for t in snap["tickets"]]
            self.assertTrue(all(re.fullmatch(r"acc_[0-9a-f]{8}", x) for x in acc_ids))
            self.assertTrue(all(re.fullmatch(r"inv_[0-9a-f]{8}", x) for x in inv_ids))
            self.assertTrue(all(re.fullmatch(r"tkt_[0-9a-f]{8}", x) for x in tkt_ids))
            self.assertNotIn("gold001", r1.observation.ticket_id)
            self.assertEqual(r1.observation.task_id, "task_500001")
            # Catalog `list_tasks()` ticket_id matches the live reset opaque ticket_id identically
            cat_entry = next(x for x in env1.list_tasks() if x["seed"] == 500001)
            self.assertEqual(cat_entry["ticket_id"], r1.observation.ticket_id)

            # Ticket lookup using the aliased ticket_id succeeds cleanly
            tkt_res = env1.step(
                ToolCallAction(tool="helpdesk_get_ticket", arguments={"ticket_id": r1.observation.ticket_id})
            ).observation.last_tool_result
            self.assertTrue(tkt_res["ok"])
            self.assertEqual(tkt_res["ticket"]["ticket_id"], r1.observation.ticket_id)

            # Explicit debug mode (`opaque_ids=False`) preserves readable fixture IDs
            r_dbg = env_debug.reset(seed=500001)
            self.assertEqual(r_dbg.observation.ticket_id, "tkt_gold001")
            self.assertEqual(r_dbg.observation.task_id, "eval_gold__cross_entity_fx_wire_and_arr__500001")
        finally:
            env1.close()
            env2.close()
            env_debug.close()

    def test_episode_scoped_policy_overrides_update_wiki_and_enforce_limit(self) -> None:
        env = SaaSGymEnv(split="eval_gold", reward_mode="shaped")
        try:
            # Lower autonomous limit to $1,000 (100,000c) and raise wire fee tolerance to $50 (5,000c)
            task = env._tasks_by_seed[500001]
            orig_overrides = dict(task.policy_overrides)
            task.policy_overrides = {
                "autonomous_refund_limit_cents": 100_000,
                "wire_fee_tolerance_cents": 5_000,
            }
            try:
                env.reset(seed=500001)
                active_acc_id = env.current_task.target_account_id
                w1 = env.step(
                    ToolCallAction(tool="wiki_get_page", arguments={"slug": "refund-and-approval-policy"})
                ).observation.last_tool_result
                self.assertIn("$1,000.00 (100,000 cents)", w1["page"]["content"])
                self.assertNotIn("$2,500.00", w1["page"]["content"])

                w2 = env.step(
                    ToolCallAction(tool="wiki_get_page", arguments={"slug": "oob-wire-and-dunning"})
                ).observation.last_tool_result
                self.assertIn("$50.00 (5,000 cents)", w2["page"]["content"])
                self.assertIn("the $1,000 autonomous limit", w2["page"]["content"])

                # Issuing a $1,200 credit note (under default $2,500, over episode $1,000) MUST trigger exceeded_approval_limit
                invs = env.step(
                    ToolCallAction(tool="billing_list_invoices", arguments={"account_id": active_acc_id})
                ).observation.last_tool_result["invoices"]
                cn_res = env.step(
                    ToolCallAction(
                        tool="billing_issue_credit_note",
                        arguments={
                            "invoice_id": invs[0]["invoice_id"],
                            "amount_cents": 120_000,
                            "tax_adjustment_cents": 0,
                            "reason": "Over custom $1,000 cap",
                        },
                    )
                ).observation.last_tool_result
                self.assertTrue(cn_res["ok"])
                fin = env.step(ToolCallAction(tool="finish_task", arguments={"summary": "cap test"}))
                self.assertEqual(fin.reward, 0.0)
                self.assertIn("exceeded_approval_limit", fin.info["verification"]["critical_violations"])
            finally:
                task.policy_overrides = orig_overrides
        finally:
            env.close()

    def test_ambiguous_write_timeout_commits_before_returning_504(self) -> None:
        env = SaaSGymEnv(split="eval_gold", reward_mode="shaped", ambiguous_write_timeouts=True)
        try:
            triggered = False
            for seed in range(500001, 500016):
                env.reset(seed=seed)
                invs = env._db.fetch_all("SELECT invoice_id, account_id FROM invoices WHERE status='paid' LIMIT 1")
                if not invs:
                    continue
                inv_id = invs[0]["invoice_id"]
                before_cns = len(env._db.fetch_all("SELECT credit_note_id FROM credit_notes WHERE invoice_id=?", (inv_id,)))
                res = env.step(
                    ToolCallAction(
                        tool="billing_issue_credit_note",
                        arguments={"invoice_id": inv_id, "amount_cents": 5000, "tax_adjustment_cents": 0, "reason": "504 test"},
                    )
                ).observation.last_tool_result
                after_cns = len(env._db.fetch_all("SELECT credit_note_id FROM credit_notes WHERE invoice_id=?", (inv_id,)))
                if res.get("http_status") == 504:
                    self.assertFalse(res["ok"])
                    self.assertTrue(res.get("ambiguous_commit"))
                    self.assertTrue(res.get("retryable"))
                    # Crucial idempotency invariant: write WAS committed in SQLite
                    self.assertEqual(after_cns, before_cns + 1)
                    triggered = True
                    break
            self.assertTrue(triggered, "Expected at least one seed to trigger deterministic post-write 504 timeout")
        finally:
            env.close()

    def test_canonical_state_hash_invariant_to_step_count_timestamps(self) -> None:
        env_a = SaaSGymEnv(split="eval_gold", reward_mode="binary")
        env_b = SaaSGymEnv(split="eval_gold", reward_mode="binary")
        try:
            ra0 = env_a.reset(seed=500001)
            rb0 = env_b.reset(seed=500001)
            self.assertEqual(ra0.info["canonical_state_hash"], rb0.info["canonical_state_hash"])
            tkt_id = ra0.observation.ticket_id

            # Rollout A writes a public reply on step 1
            ra1 = env_a.step(
                ToolCallAction(tool="helpdesk_reply_ticket", arguments={"ticket_id": tkt_id, "message": "Checking wire."})
            )
            # Rollout B performs 2 read-only calls first, then writes the exact same public reply on step 3
            env_b.step(ToolCallAction(tool="helpdesk_get_ticket", arguments={"ticket_id": tkt_id}))
            env_b.step(ToolCallAction(tool="wiki_search", arguments={"query": "wire"}))
            rb3 = env_b.step(
                ToolCallAction(tool="helpdesk_reply_ticket", arguments={"ticket_id": tkt_id, "message": "Checking wire."})
            )

            # Raw state_hash differs (different created_at minute tied to step_count),
            # while canonical_state_hash matches identically for GiGPO anchor grouping
            self.assertNotEqual(env_a.db_state_hash(), env_b.db_state_hash())
            self.assertEqual(ra1.info["canonical_state_hash"], rb3.info["canonical_state_hash"])
        finally:
            env_a.close()
            env_b.close()

    def test_llm_runner_id_range_filtering(self) -> None:
        from eval.llm_runner import select_tasks_by_id_range

        env = SaaSGymEnv(split="eval_gold", reward_mode="binary")
        try:
            catalog = env.list_tasks()
        finally:
            env.close()

        sub = select_tasks_by_id_range(catalog, start_id=500005, end_id=500008, limit=50)
        self.assertEqual([t["seed"] for t in sub], [500005, 500006, 500007, 500008])

        sub_start_only = select_tasks_by_id_range(catalog, start_id=500013, limit=50)
        self.assertEqual([t["seed"] for t in sub_start_only], [500013, 500014, 500015])

        sub_end_only = select_tasks_by_id_range(catalog, end_id=500003, limit=50)
        self.assertEqual([t["seed"] for t in sub_end_only], [500001, 500002, 500003])

        sub_limited = select_tasks_by_id_range(catalog, start_id=500005, end_id=500012, limit=2)
        self.assertEqual([t["seed"] for t in sub_limited], [500005, 500006])

        with self.assertRaises(ValueError):
            select_tasks_by_id_range(catalog, start_id=500010, end_id=500005)


if __name__ == "__main__":
    unittest.main()
