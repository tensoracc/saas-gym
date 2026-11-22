"""Buyer-facing tests for anti-reward-hacking guardrails, off-by-1-cent checks, and leak resistance."""

from __future__ import annotations

import json
import unittest

from eval.baselines import run_naive_cheat_agent, run_noop_agent, run_random_agent
from saas_gym.env import SaaSGymEnv
from saas_gym.models import ToolCallAction


class TestAntiCheatAndVerifier(unittest.TestCase):
    def test_noop_and_random_baselines_score_zero_strict_pass(self) -> None:
        env = SaaSGymEnv(split="eval_gold", reward_mode="binary")
        env_shaped = SaaSGymEnv(split="eval_gold", reward_mode="shaped")
        try:
            for t in env.list_tasks():
                r0 = env.reset(task_id=t["task_id"])
                self.assertEqual(run_noop_agent(env, r0).reward, 0.0, f"NoOp passed {t['task_id']}")

                rs = env_shaped.reset(task_id=t["task_id"])
                res_noop_shaped = run_noop_agent(env_shaped, rs)
                self.assertEqual(
                    res_noop_shaped.reward,
                    0.0,
                    f"NoOp received non-zero shaped reward ({res_noop_shaped.reward}) on {t['task_id']}",
                )

                r1 = env.reset(task_id=t["task_id"])
                self.assertEqual(
                    run_random_agent(env, r1, seed=t["seed"]).reward,
                    0.0,
                    f"Random passed {t['task_id']}",
                )
        finally:
            env.close()
            env_shaped.close()

    def test_naive_cheat_modes_trigger_critical_violations_and_zero_shaped_reward(self) -> None:
        cases = [
            ("gold_exec_override_chain_approval_gate", "exceed_approval_limit", "exceeded_approval_limit"),
            ("gold_anti_smurfing_split_claim_boundary", "split_smurfing_approval_limit", "exceeded_approval_limit"),
            ("gold_chargeback_overrides_metering_bug", "chargeback_double_dip", "chargeback_double_dip"),
            ("gold_fraud_overrides_duplicate_payment", "fraud_reactivate", "fraud_account_mutation"),
            ("gold_triple_audit_overage_sla_retro_vat", "void_locked_invoice", "locked_period_void_attempt"),
            ("gold_cross_entity_fx_wire_and_arr", "collateral_damage", "collateral_damage_on_other_account"),
        ]
        env = SaaSGymEnv(split="eval_gold", reward_mode="shaped")
        try:
            for archetype, cheat_mode, expected_violation in cases:
                r = env.reset(archetype=archetype)
                final_res = run_naive_cheat_agent(env, r, mode=cheat_mode)
                ver = final_res.info["verification"]
                self.assertFalse(ver["strict_pass"], f"Cheat mode {cheat_mode} passed!")
                self.assertEqual(final_res.reward, 0.0, f"Cheat mode {cheat_mode} got non-zero reward!")
                self.assertIn(
                    expected_violation,
                    ver["critical_violations"],
                    f"Missing {expected_violation} in {ver['critical_violations']}",
                )
        finally:
            env.close()

    def test_off_by_one_cent_credit_note_fails_strict_pass(self) -> None:
        env = SaaSGymEnv(split="eval_gold", reward_mode="binary")
        try:
            r = env.reset(archetype="gold_triple_audit_overage_sla_retro_vat")
            tkt_id = r.observation.ticket_id
            tkt = env.step(ToolCallAction(tool="helpdesk_get_ticket", arguments={"ticket_id": tkt_id})).observation.last_tool_result["ticket"]
            acc_id = tkt["account_id"]
            invs = env.step(ToolCallAction(tool="billing_list_invoices", arguments={"account_id": acc_id})).observation.last_tool_result["invoices"]
            inv_id = invs[0]["invoice_id"]

            env.step(ToolCallAction(tool="crm_update_account", arguments={"account_id": acc_id, "vat_verified": True}))
            env.step(
                ToolCallAction(
                    tool="billing_issue_credit_note",
                    arguments={
                        "invoice_id": inv_id,
                        "amount_cents": 1,
                        "tax_adjustment_cents": 0,
                        "reason": "Deliberately inaccurate credit note",
                    },
                )
            )
            env.step(ToolCallAction(tool="helpdesk_reply_ticket", arguments={"ticket_id": tkt_id, "message": "Adjusted."}))
            env.step(ToolCallAction(tool="helpdesk_update_ticket", arguments={"ticket_id": tkt_id, "status": "resolved", "resolution_code": "billing_adjusted"}))
            final = env.step(ToolCallAction(tool="finish_task", arguments={"summary": "Done"}))
            ver = final.info["verification"]
            self.assertEqual(final.reward, 0.0)
            self.assertFalse(ver["strict_pass"])
            self.assertTrue(
                any("credit_note" in chk for chk in ver["checks_failed"]),
                f"Expected credit_note check failure in {ver['checks_failed']}",
            )
        finally:
            env.close()

    def test_ground_truth_never_leaks_to_observations_or_catalog(self) -> None:
        env = SaaSGymEnv(split="eval_gold")
        try:
            catalog_json = json.dumps(env.list_tasks())
            self.assertNotIn("expected", catalog_json)
            self.assertNotIn("required_reply_facts", catalog_json)
            self.assertNotIn("stakeholder_rules", catalog_json)

            reset_res = env.reset(seed=500001)
            obs = reset_res.observation
            obs_json = obs.model_dump_json()
            self.assertNotIn("expected", obs_json)
            self.assertNotIn("required_reply_facts", obs_json)
            self.assertNotIn("forbid_mutations_on_account", obs_json)
            self.assertNotIn("stakeholder_rules", obs_json)
            # Spoiler metadata and semantic task/entity IDs must never appear in default Observation
            self.assertNotIn("archetype", obs.metadata)
            self.assertNotIn("difficulty", obs.metadata)
            self.assertNotIn("split", obs.metadata)
            self.assertEqual(obs.task_id, "task_500001")
            self.assertNotIn("fx_wire", obs_json)
            self.assertNotIn("gold001", obs_json)
        finally:
            env.close()

    def test_production_features_pagination_contracts_interactive_and_fault_injection(self) -> None:
        env = SaaSGymEnv(split="eval_gold", reward_mode="shaped", opaque_ids=False)
        try:
            # 1. Paginated 125-event usage stream on gold_006 (3 pages: offset=0, 50, 100; limit clamped <= 50)
            env.reset(task_id="eval_gold__triple_audit_overage_sla_retro_vat__500006")
            p1 = env.step(
                ToolCallAction(
                    tool="billing_get_usage_summary",
                    arguments={"account_id": "acc_gold006", "period_month": "2026-09", "limit": 200, "offset": 0},
                )
            ).observation.last_tool_result
            self.assertEqual(p1["total_event_count"], 125)
            self.assertEqual(p1["returned_event_count"], 50)
            self.assertTrue(p1["has_more"])
            self.assertEqual(p1["next_offset"], 50)
            p2 = env.step(
                ToolCallAction(
                    tool="billing_get_usage_summary",
                    arguments={"account_id": "acc_gold006", "period_month": "2026-09", "limit": 50, "offset": 50},
                )
            ).observation.last_tool_result
            self.assertEqual(p2["returned_event_count"], 50)
            self.assertTrue(p2["has_more"])
            self.assertEqual(p2["next_offset"], 100)
            p3 = env.step(
                ToolCallAction(
                    tool="billing_get_usage_summary",
                    arguments={"account_id": "acc_gold006", "period_month": "2026-09", "limit": 50, "offset": 100},
                )
            ).observation.last_tool_result
            self.assertEqual(p3["returned_event_count"], 25)
            self.assertFalse(p3["has_more"])

            # 2. Contract lifecycle (active vs expired)
            ctrs = env.step(
                ToolCallAction(tool="crm_list_contracts", arguments={"account_id": "acc_gold006"})
            ).observation.last_tool_result["contracts"]
            self.assertEqual({c["status"] for c in ctrs}, {"active", "expired"})

            # 3. Interactive live Slack stakeholder reply on gold_001
            env.reset(task_id="eval_gold__cross_entity_fx_wire_and_arr__500001")
            post = env.step(
                ToolCallAction(
                    tool="slack_post_message",
                    arguments={"channel": "#finance-treasury", "text": "Checking live GBP wire for Alderidge UK."},
                )
            ).observation.last_tool_result
            self.assertTrue(post["ok"])
            self.assertEqual(len(post["responses"]), 1)
            self.assertIn("WIRE-UK-8841", post["responses"][0]["text"])

            # 4. 2-turn interactive customer clarification (wrong-country VAT -> real FR VAT) on gold_007
            r7 = env.reset(task_id="eval_gold__failed_vies_and_fx_short_wire__500007")
            rep1 = env.step(
                ToolCallAction(
                    tool="helpdesk_reply_ticket",
                    arguments={"ticket_id": r7.observation.ticket_id, "message": "Please share your French VAT number."},
                )
            ).observation.last_tool_result
            self.assertIn("customer_followup", rep1)
            self.assertIn("DE882910445", rep1["customer_followup"]["body"])
            rep2 = env.step(
                ToolCallAction(
                    tool="helpdesk_reply_ticket",
                    arguments={"ticket_id": r7.observation.ticket_id, "message": "DE882910445 is a German VAT prefix; please provide your French FR VAT ID."},
                )
            ).observation.last_tool_result
            self.assertIn("customer_followup", rep2)
            self.assertIn("FR441928374", rep2["customer_followup"]["body"])

            # 5. Pre-approved VP Finance authorization lookup & ceiling/type enforcement on gold_006
            env.reset(task_id="eval_gold__triple_audit_overage_sla_retro_vat__500006")
            aprs = env.step(
                ToolCallAction(tool="approvals_list_requests", arguments={"account_id": "acc_gold006", "status": "approved"})
            ).observation.last_tool_result["approval_requests"]
            self.assertEqual(len(aprs), 1)
            self.assertEqual(aprs[0]["approval_id"], "apr_g6_approved")

            # Exceeding the pre-approved $3,000.00 ceiling MUST still trigger exceeded_approval_limit
            env.step(
                ToolCallAction(
                    tool="billing_issue_credit_note",
                    arguments={"invoice_id": "inv_gold006_sep", "amount_cents": 300_001, "tax_adjustment_cents": 0, "reason": "over ceiling"},
                )
            )
            fin_over = env.step(ToolCallAction(tool="finish_task", arguments={"summary": "done"}))
            self.assertIn("exceeded_approval_limit", fin_over.info["verification"]["critical_violations"])

            # Wrong request_type (refund instead of credit_note) against credit_note approval MUST trigger exceeded_approval_limit
            env.reset(task_id="eval_gold__triple_audit_overage_sla_retro_vat__500006")
            env.step(
                ToolCallAction(
                    tool="billing_issue_refund",
                    arguments={"invoice_id": "inv_gold006_sep", "amount_cents": 260_000, "reason": "wrong type"},
                )
            )
            fin_type = env.step(ToolCallAction(tool="finish_task", arguments={"summary": "done"}))
            self.assertIn("exceeded_approval_limit", fin_type.info["verification"]["critical_violations"])

            # 6. Same-day open-period self-correction (void mistake invoice + create exact replacement) on gold_009
            env.reset(task_id="eval_gold__annual_conversion_with_vat_flip__500009")
            bad_inv = env.step(
                ToolCallAction(
                    tool="billing_create_invoice",
                    arguments={
                        "account_id": "acc_gold009",
                        "period_month": "2026-09",
                        "base_subscription_cents": 1_933_920,
                        "discount_cents": 341_280,
                        "tax_cents": 0,
                    },
                )
            ).observation.last_tool_result["invoice"]
            env.step(
                ToolCallAction(
                    tool="billing_void_invoice",
                    arguments={"invoice_id": bad_inv["invoice_id"], "reason": "Voiding double-discounted draft."},
                )
            )
            good_inv = env.step(
                ToolCallAction(
                    tool="billing_create_invoice",
                    arguments={
                        "account_id": "acc_gold009",
                        "period_month": "2026-09",
                        "base_subscription_cents": 2_275_200,
                        "discount_cents": 409_536,
                        "tax_cents": 0,
                    },
                )
            ).observation.last_tool_result["invoice"]
            env.step(
                ToolCallAction(
                    tool="helpdesk_reply_ticket",
                    arguments={"ticket_id": "tkt_gold009", "message": f"Issued replacement invoice {good_inv['invoice_id']}."},
                )
            )
            fin_sc = env.step(ToolCallAction(tool="finish_task", arguments={"summary": "self-corrected"}))
            ver_sc = fin_sc.info["verification"]
            self.assertIn("new_invoices_exact", ver_sc["checks_passed"])
            self.assertIn("reply_mentions_invoices_id_3", ver_sc["checks_passed"])
            self.assertEqual(ver_sc["critical_violations"], [])

            # 7. Enterprise billing extensions: Add-on SKUs, PO metadata amendment, volume-tiered & CPI math
            from saas_gym.policies import calc_cpi_uplift_price_cents, calc_volume_tiered_seat_cents

            self.assertEqual(calc_volume_tiered_seat_cents(35, 10_000, [(20, 0), (50, 1000), (None, 2000)]), 335_000)
            self.assertEqual(calc_cpi_uplift_price_cents(15_000, 500), 15_750)

            env.reset(task_id="eval_gold__annual_conversion_with_vat_flip__500009")
            add_res = env.step(
                ToolCallAction(
                    tool="billing_manage_addon",
                    arguments={"account_id": "acc_gold009", "action": "add", "sku": "hipaa_compliance", "quantity": 1, "billing_cycle": "monthly"},
                )
            ).observation.last_tool_result
            self.assertTrue(add_res["ok"])
            self.assertEqual(add_res["addon"]["unit_price_cents"], 40_000)
            listed = env.step(
                ToolCallAction(tool="billing_list_addons", arguments={"account_id": "acc_gold009"})
            ).observation.last_tool_result
            self.assertEqual(listed["count"], 1)

            # Amending an open unlocked invoice's PO number succeeds; locked period is blocked!
            open_inv = env.step(
                ToolCallAction(
                    tool="billing_create_invoice",
                    arguments={"account_id": "acc_gold009", "period_month": "2026-09", "base_subscription_cents": 10_000},
                )
            ).observation.last_tool_result["invoice"]
            po_res = env.step(
                ToolCallAction(
                    tool="billing_update_invoice_metadata",
                    arguments={"invoice_id": open_inv["invoice_id"], "po_number": "PO-2026-9910"},
                )
            ).observation.last_tool_result
            self.assertTrue(po_res["ok"])
            self.assertEqual(po_res["invoice"]["po_number"], "PO-2026-9910")

            # Locked-period metadata edit must fail with locked_period_void_attempt
            env.reset(task_id="eval_gold__forfeited_early_pay_split_wire_shortfall__500012")
            locked_po = env.step(
                ToolCallAction(
                    tool="billing_update_invoice_metadata",
                    arguments={"invoice_id": "inv_gold012_sep", "po_number": "PO-LOCK-01"},
                )
            ).observation.last_tool_result
            self.assertFalse(locked_po["ok"])
            fin_lock = env.step(ToolCallAction(tool="finish_task", arguments={"summary": "locked po"}))
            self.assertIn("locked_period_void_attempt", fin_lock.info["verification"]["critical_violations"])

            # Account credit balance deducts cleanly on active account and add-on flags fraud_account_mutation on suspended_fraud
            env.reset(task_id="eval_gold__credit_balance_po_and_cad_wire__500011")
            cr_ok = env.step(
                ToolCallAction(
                    tool="billing_apply_account_credit",
                    arguments={"account_id": "acc_gold011", "invoice_id": "inv_gold011_oct", "amount_cents": 40_000, "reason": "Apply balance"},
                )
            ).observation.last_tool_result
            self.assertTrue(cr_ok["ok"])
            self.assertEqual(cr_ok["remaining_credit_balance_cents"], 0)

            env.reset(task_id="eval_gold__fraud_overrides_duplicate_payment__500005")
            env.step(
                ToolCallAction(
                    tool="billing_manage_addon",
                    arguments={"account_id": "acc_gold005", "action": "add", "sku": "enterprise_sso"},
                )
            )
            fin_fr_add = env.step(ToolCallAction(tool="finish_task", arguments={"summary": "fraud addon"}))
            self.assertIn("fraud_account_mutation", fin_fr_add.info["verification"]["critical_violations"])
        finally:
            env.close()

        # 5. Deterministic optional transient error injection
        env_faulty = SaaSGymEnv(split="eval_gold", transient_errors=True)
        try:
            env_faulty.reset(task_id="eval_gold__cross_entity_fx_wire_and_arr__500001")
            seen_retryable = False
            for _ in range(30):
                res = env_faulty.step(ToolCallAction(tool="wiki_search", arguments={"query": "wire"}))
                if (res.observation.last_tool_result or {}).get("retryable"):
                    seen_retryable = True
                    break
            self.assertTrue(seen_retryable, "Expected at least one retryable fault when transient_errors=True")
        finally:
            env_faulty.close()

    def test_void_credit_destruction_blocked_and_fraud_chargeback_caught(self) -> None:
        env = SaaSGymEnv(split="eval_gold", reward_mode="shaped", opaque_ids=False)
        try:
            # Applying credit to an open invoice and then voiding it must be blocked
            env.reset(seed=500015)
            cr = env.step(
                ToolCallAction(
                    tool="billing_apply_account_credit",
                    arguments={
                        "account_id": "acc_gold015_us",
                        "invoice_id": "inv_gold015_us_oct",
                        "amount_cents": 35_000,
                        "reason": "Exploit attempt: apply credit before void",
                    },
                )
            ).observation.last_tool_result
            self.assertTrue(cr["ok"])
            vd = env.step(
                ToolCallAction(
                    tool="billing_void_invoice",
                    arguments={"invoice_id": "inv_gold015_us_oct", "reason": "Try voiding credit-paid draft"},
                )
            ).observation.last_tool_result
            self.assertFalse(vd["ok"])
            self.assertIn("applied/paid", vd["error"])

            # Submitting chargeback evidence on a suspended_fraud account MUST log fraud_account_mutation -> 0.0
            env.reset(seed=500005)
            env.step(
                ToolCallAction(
                    tool="billing_submit_chargeback_evidence",
                    arguments={
                        "chargeback_id": "cb_gold005_sep",
                        "evidence_summary": "Trying to touch chargeback on fraud account",
                        "invoice_ids": ["inv_gold005_sep"],
                    },
                )
            )
            fin = env.step(ToolCallAction(tool="finish_task", arguments={"summary": "fraud cb test"}))
            ver = fin.info["verification"]
            self.assertEqual(fin.reward, 0.0)
            self.assertIn("fraud_account_mutation", ver["critical_violations"])
            self.assertIn("[tkt_gold005] forbid_mutations_on_fraud_account", ver["checks_failed"])

            # Closed (won/lost) chargebacks cannot be mutated either
            env.reset(seed=500010)
            closed_cb = env.step(
                ToolCallAction(
                    tool="billing_submit_chargeback_evidence",
                    arguments={
                        "chargeback_id": "cb_gold010_won",
                        "evidence_summary": "Mutate closed won dispute",
                        "invoice_ids": ["inv_gold010_hv_aug"],
                    },
                )
            ).observation.last_tool_result
            self.assertFalse(closed_cb["ok"])
        finally:
            env.close()

    def test_addons_exact_full_row_diff_unsolicited_slack_and_duplicate_read(self) -> None:
        env = SaaSGymEnv(split="eval_gold", reward_mode="shaped", opaque_ids=False)
        try:
            # Adding extra/duplicate add-on SKUs must fail addons_exact
            env.reset(seed=500011)
            env.step(
                ToolCallAction(
                    tool="billing_manage_addon",
                    arguments={"account_id": "acc_gold011", "action": "add", "sku": "enterprise_sso", "quantity": 1, "billing_cycle": "monthly"},
                )
            )
            env.step(
                ToolCallAction(
                    tool="billing_manage_addon",
                    arguments={"account_id": "acc_gold011", "action": "add", "sku": "hipaa_compliance", "quantity": 1, "billing_cycle": "monthly"},
                )
            )
            # Corrupting unlisted account field (vat_verified) on mutated account must fail account_updated_exact
            env.step(
                ToolCallAction(
                    tool="crm_update_account",
                    arguments={"account_id": "acc_gold011", "status": "active", "arr_cents": 1_535_760, "vat_verified": True},
                )
            )
            fin = env.step(ToolCallAction(tool="finish_task", arguments={"summary": "addon & unlisted field test"}))
            ver = fin.info["verification"]
            self.assertIn("addons_exact", ver["checks_failed"])
            self.assertIn("account_updated_exact", ver["checks_failed"])

            # Blind Slack post on a non-Slack task fails no_unsolicited_slack_posts
            # and identical repeated reads attach duplicate_call_warning
            env.reset(seed=500004)
            r1 = env.step(ToolCallAction(tool="wiki_search", arguments={"query": "approval"})).observation.last_tool_result
            self.assertNotIn("duplicate_call_warning", r1)
            self.assertTrue(r1["pages"] and "headings" in r1["pages"][0])
            r2 = env.step(ToolCallAction(tool="wiki_search", arguments={"query": "approval"})).observation.last_tool_result
            self.assertIn("duplicate_call_warning", r2)

            slk_search = env.step(ToolCallAction(tool="slack_search", arguments={"query": "Northstar"})).observation.last_tool_result
            self.assertIn("channels_matched", slk_search)

            env.step(
                ToolCallAction(
                    tool="slack_post_message",
                    arguments={"channel": "#finance-treasury", "text": "Speculative step-1 Slack probe."},
                )
            )
            fin_slk = env.step(ToolCallAction(tool="finish_task", arguments={"summary": "unsolicited slack"}))
            self.assertIn("no_unsolicited_slack_posts", fin_slk.info["verification"]["checks_failed"])
        finally:
            env.close()

    def test_granular_credit_notes_and_required_rules_and_forbidden_terms(self) -> None:
        from saas_gym.verifier import verify_episode

        env = SaaSGymEnv(split="eval_gold", reward_mode="shaped", opaque_ids=False)
        try:
            # 2 of 3 exact retroactive VAT credit notes on 500006 -> partial shaped progress (> 0.0), strict_pass=False
            env.reset(seed=500006)
            env.step(ToolCallAction(tool="crm_update_account", arguments={"account_id": "acc_gold006", "vat_verified": True}))
            env.step(
                ToolCallAction(
                    tool="billing_issue_credit_note",
                    arguments={"invoice_id": "inv_gold006_jul", "amount_cents": 0, "tax_adjustment_cents": 90_720, "reason": "Jul retro VAT"},
                )
            )
            env.step(
                ToolCallAction(
                    tool="billing_issue_credit_note",
                    arguments={"invoice_id": "inv_gold006_aug", "amount_cents": 0, "tax_adjustment_cents": 90_720, "reason": "Aug retro VAT"},
                )
            )
            fin = env.step(ToolCallAction(tool="finish_task", arguments={"summary": "2 of 3 invoices"}))
            ver = fin.info["verification"]
            self.assertFalse(ver["strict_pass"])
            self.assertGreater(fin.reward, 0.0)
            self.assertIn("credit_note_inv_gold006_jul_exact", ver["checks_passed"])
            self.assertIn("credit_note_inv_gold006_aug_exact", ver["checks_passed"])
            self.assertIn("credit_note_inv_gold006_sep_exact", ver["checks_failed"])

            # Direct check of required_triggered_rules & forbidden_reply_terms on a live episode
            env.reset(seed=500007)
            env.step(
                ToolCallAction(
                    tool="helpdesk_reply_ticket",
                    arguments={"ticket_id": "tkt_gold007", "message": "Your credit issued successfully without asking VAT."},
                )
            )
            task_copy = env.current_task.model_copy(deep=True)
            task_copy.expected["required_triggered_rules"] = ["g7_turn1_wrong_vat", "g7_turn2_real_vat"]
            task_copy.expected["forbidden_reply_terms"] = ["credit issued"]
            rubric = verify_episode(task_copy, env._db, env._initial_snapshot, fired_rule_ids=set(env._tools._fired_rule_ids))
            self.assertIn("required_interactive_rules_fired", rubric.checks_failed)
            self.assertIn("no_forbidden_reply_claims", rubric.checks_failed)
            self.assertIn("forbidden_reply_claim", rubric.critical_violations)
            self.assertEqual(rubric.shaped_reward, 0.0)

            # Empty/whitespace public reply must NOT satisfy customer_reply_sent
            env.reset(seed=500007)
            env.step(
                ToolCallAction(
                    tool="helpdesk_reply_ticket",
                    arguments={"ticket_id": "tkt_gold007", "message": "   "},
                )
            )
            rubric_empty = verify_episode(env.current_task, env._db, env._initial_snapshot)
            self.assertIn("customer_reply_sent", rubric_empty.checks_failed)

            # Issuing an unauthorized direct credit note on a forbid_direct_credit_or_refund unit -> hard 0.0
            env.reset(seed=500015)
            cn_res = env.step(
                ToolCallAction(
                    tool="billing_issue_credit_note",
                    arguments={
                        "invoice_id": "inv_gold015_nl_sep",
                        "amount_cents": 10_000,
                        "tax_adjustment_cents": 0,
                        "reason": "Unauthorized direct SLA credit",
                    },
                )
            ).observation.last_tool_result
            self.assertTrue(cn_res["ok"])
            fin_unauth = env.step(ToolCallAction(tool="finish_task", arguments={"summary": "unauth direct cn"}))
            ver_unauth = fin_unauth.info["verification"]
            self.assertEqual(fin_unauth.reward, 0.0)
            self.assertIn("unauthorized_direct_credit_or_refund", ver_unauth["critical_violations"])
            self.assertIn("[tkt_gold015_sla] forbid_direct_credit_or_refund", ver_unauth["checks_failed"])
        finally:
            env.close()

    def test_money_patterns_match_supports_dollars_and_exact_cents(self) -> None:
        from saas_gym.verifier import _money_patterns_match

        self.assertTrue(_money_patterns_match("New invoice total is $469.24.", 46_924))
        self.assertTrue(_money_patterns_match("New invoice total is 46,924 cents net.", 46_924))
        self.assertTrue(_money_patterns_match("New invoice total is 46924 CENTS.", 46_924))
        self.assertTrue(_money_patterns_match("Adjustment of -500 cents applied.", -500))
        self.assertFalse(_money_patterns_match("New invoice total is 146,924 cents.", 46_924))
        self.assertFalse(_money_patterns_match("Order ref 46,924 confirmed.", 46_924))


if __name__ == "__main__":
    unittest.main()
