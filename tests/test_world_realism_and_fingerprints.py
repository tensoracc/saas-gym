"""Phase 3 (Structural Lock 3) tests for per-episode living world realism, temporal causality,
zero lexical/domain/timestamp fingerprints, complete non-PK & runtime aliasing, and LRU speed.
"""

from __future__ import annotations

import json
import re
import threading
import time
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from saas_gym.aliasing import _compile_replacer, _remap_text
from saas_gym.env import SaaSGymEnv
from saas_gym.models import ToolCallAction
from saas_gym.world_base import _load_world_corpus, _simulate_company_world


class TestWorldRealismAndFingerprints(unittest.TestCase):
    def test_cross_episode_crm_and_slack_overlap_strictly_bounded(self) -> None:
        env = SaaSGymEnv(split="eval_gold", reward_mode="binary", opaque_ids=True)
        try:
            crm_sets: list[set[str]] = []
            slack_sets: list[set[str]] = []
            for seed in range(500001, 500011):
                env.reset(seed=seed)
                snap = env._db.snapshot(include_audit=False)
                crm_sets.append({a["name"] for a in snap["accounts"]})
                slack_sets.append({m["text"] for m in snap["slack_messages"]})

            crm_overlaps: list[float] = []
            slack_overlaps: list[float] = []
            for i in range(len(crm_sets)):
                for j in range(i + 1, len(crm_sets)):
                    crm_overlaps.append(len(crm_sets[i] & crm_sets[j]) / len(crm_sets[i] | crm_sets[j]))
                    slack_overlaps.append(len(slack_sets[i] & slack_sets[j]) / len(slack_sets[i] | slack_sets[j]))

            self.assertLess(max(crm_overlaps), 0.35, f"Max CRM overlap too high: {max(crm_overlaps):.3f}")
            self.assertLess(max(slack_overlaps), 0.20, f"Max Slack overlap too high: {max(slack_overlaps):.3f}")
        finally:
            env.close()

    def test_strict_temporal_causality_and_zero_stale_2026_on_future_anchor(self) -> None:
        # 1. Check early-month leap-year anchor (2028-02-02) for 0 future rows and 0 stale "2026"
        w = _simulate_company_world("2028-02-02", world_seed=777123)
        anchor = "2028-02-02"
        date_checks = [
            ("invoices", "issued_date"),
            ("credit_notes", "created_date"),
            ("refunds", "created_date"),
            ("chargebacks", "opened_date"),
            ("approval_requests", "created_date"),
            ("usage_events", "event_date"),
            ("tickets", "created_date"),
            ("sla_incidents", "incident_date"),
        ]
        for tbl, col in date_checks:
            for row in w[tbl]:
                val = str(row.get(col) or "")[:10]
                if val:
                    self.assertLessEqual(val, anchor, f"Future date in {tbl}.{col}: {val} > {anchor}")
        for tbl, col in (("ticket_messages", "created_at"), ("slack_messages", "timestamp"), ("accounting_periods", "closed_at")):
            for row in w[tbl]:
                val = str(row.get(col) or "")[:10]
                if val:
                    self.assertLessEqual(val, anchor, f"Future timestamp in {tbl}.{col}: {val} > {anchor}")

        # 1b. Check zero stale hardcoded "2026" in string/date fields on a later future anchor (2029-09-15 -> prev_yr=2028)
        w_2029 = _simulate_company_world("2029-09-15", world_seed=777124)
        op_tables = (
            "accounts", "contracts", "invoices", "credit_notes", "refunds", "chargebacks",
            "tickets", "ticket_messages", "slack_messages", "sla_incidents", "approval_requests",
        )
        for tbl in op_tables:
            for row in w_2029[tbl]:
                for k, v in row.items():
                    if isinstance(v, str) and k not in ("wire_reference", "po_number"):
                        self.assertIsNone(
                            re.search(r"\b2026\b", v),
                            f"Stale '2026' leaked into {tbl}.{k}={v!r} on anchor=2029-09-15",
                        )

        # 2. Check all 15 eval_gold episodes for 0 background future rows
        env = SaaSGymEnv(split="eval_gold", reward_mode="binary", opaque_ids=True)
        try:
            for t in env.list_tasks():
                env.reset(task_id=t["task_id"])
                cur = env.current_task.current_date
                snap = env._db.snapshot(include_audit=False)
                for tbl, col in (("usage_events", "event_date"), ("tickets", "created_date"), ("chargebacks", "opened_date")):
                    for row in snap[tbl]:
                        val = str(row.get(col) or "")[:10]
                        if val:
                            self.assertLessEqual(val, cur, f"{t['task_id']}: future {tbl}.{col}={val} > {cur}")
        finally:
            env.close()

    def test_zero_lexical_domain_timestamp_and_stem_fingerprints(self) -> None:
        env = SaaSGymEnv(split="eval_gold", reward_mode="binary", opaque_ids=True)
        try:
            catalog_by_seed = {t["seed"]: t for t in env.list_tasks()}
            for seed in range(500001, 500016):
                r0 = env.reset(seed=seed)
                task = env.current_task
                snap = env._db.snapshot(include_audit=False)

                # list_tasks() salt-0 parity
                cat = catalog_by_seed[seed]
                self.assertEqual(cat["ticket_id"], r0.observation.ticket_id)
                self.assertEqual(cat["ticket_ids"], r0.observation.ticket_ids)
                self.assertEqual(cat["target_account_id"], task.target_account_id)

                # Zero _bg_, idem_bg_, WIRE-BG-, _{seed}, or *hq. domain leaks across operational tables
                op_blob = json.dumps({k: v for k, v in snap.items() if k != "wiki_pages"})
                self.assertNotIn("idem_bg_", op_blob)
                self.assertNotIn("WIRE-BG-", op_blob)
                self.assertNotIn(f"_{seed}", op_blob)
                self.assertNotIn("_bg_", op_blob)
                for c in snap["contacts"]:
                    self.assertNotIn("hq.", c["email"].lower(), f"Fingerprinted hq. domain in {c['email']}")
                for u in snap["usage_events"]:
                    self.assertRegex(u["idempotency_key"], r"^idk_[0-9a-f]{8}$")

                # Dynamic stem exclusion: zero background account collides on first-word stem with scenario accounts
                scenario_acc_ids = {a["account_id"] for a in task.initial_data.get("accounts", [])}
                scenario_stems = {
                    a["name"].split()[0].lower()
                    for a in snap["accounts"]
                    if a["account_id"] in scenario_acc_ids
                }
                bg_stems = {
                    a["name"].split()[0].lower()
                    for a in snap["accounts"]
                    if a["account_id"] not in scenario_acc_ids
                }
                self.assertEqual(scenario_stems & bg_stems, set(), f"Seed {seed}: stem collision {scenario_stems & bg_stems}")

                # :00Z timestamp fingerprint rate strictly < 5% across ticket_messages + slack_messages
                all_ts = [m["created_at"] for m in snap["ticket_messages"]] + [m["timestamp"] for m in snap["slack_messages"]]
                zero_sec = sum(1 for ts in all_ts if str(ts).endswith(":00Z"))
                self.assertLess(zero_sec / max(1, len(all_ts)), 0.05, f"Seed {seed}: :00Z rate too high ({zero_sec}/{len(all_ts)})")

                # Background noise floor has open CBs, pending approvals, and recent open tickets
                bg_open_cbs = [c for c in snap["chargebacks"] if c["status"] == "open" and c["account_id"] not in scenario_acc_ids]
                bg_pend_aprs = [a for a in snap["approval_requests"] if a["status"] == "pending" and a["account_id"] not in scenario_acc_ids]
                bg_open_tkts = [t for t in snap["tickets"] if t["status"] == "open" and t["account_id"] not in scenario_acc_ids]
                self.assertGreaterEqual(len(bg_open_cbs), 1)
                self.assertGreaterEqual(len(bg_pend_aprs), 1)
                self.assertGreaterEqual(len(bg_open_tkts), 2)
        finally:
            env.close()

    def test_runtime_next_id_aliasing_hyphen_bare_keys_and_concurrency_reset_speed(self) -> None:
        # 1. Hyphenated & bare-key remapping in prose
        pat, lkp, has_non_u = _compile_replacer({"WIRE-BG-001-2": "SWIFT-GL-482910", "barekey": "idk_a1b2c3d4"})
        remapped = _remap_text("Settled WIRE-BG-001-2 with barekey today.", pat, lkp, has_non_u)
        self.assertEqual(remapped, "Settled SWIFT-GL-482910 with idk_a1b2c3d4 today.")

        # 2. Runtime _next_id emits uniform 8-hex-char opaque IDs under opaque_ids=True
        env = SaaSGymEnv(split="eval_gold", reward_mode="binary", opaque_ids=True)
        try:
            r0 = env.reset(seed=500004)
            tkt_id = r0.observation.ticket_id
            acc_id = env.current_task.target_account_id
            invs = env.step(ToolCallAction(tool="billing_list_invoices", arguments={"account_id": acc_id})).observation.last_tool_result["invoices"]
            cn = env.step(
                ToolCallAction(tool="billing_issue_credit_note", arguments={"invoice_id": invs[0]["invoice_id"], "amount_cents": 500, "reason": "rt id"})
            ).observation.last_tool_result["credit_note"]
            self.assertRegex(cn["credit_note_id"], r"^cn_[0-9a-f]{8}$")
            msg = env.step(
                ToolCallAction(tool="helpdesk_reply_ticket", arguments={"ticket_id": tkt_id, "message": "Runtime opaque test."})
            ).observation.last_tool_result["message"]
            self.assertRegex(msg["message_id"], r"^msg_[0-9a-f]{8}$")
            slk = env.step(
                ToolCallAction(tool="slack_post_message", arguments={"channel": "#revops", "text": "Runtime opaque slack."})
            ).observation.last_tool_result["message"]
            self.assertRegex(slk["msg_id"], r"^slk_[0-9a-f]{8}$")
            self.assertRegex(r0.observation.episode_id, r"^ep_[0-9a-f]{10}$")
        finally:
            env.close()

        # 3. 8-worker concurrency soak: steady-state mean_reset_ms < 20ms
        probe = SaaSGymEnv(split="eval_gold", reward_mode="binary", opaque_ids=True)
        tids = [t["task_id"] for t in probe.list_tasks()]
        probe.close()
        barrier = threading.Barrier(8)

        def _worker(worker_idx: int) -> list[float]:
            w_env = SaaSGymEnv(split="eval_gold", reward_mode="binary", opaque_ids=True)
            latencies: list[float] = []
            try:
                subset = [tids[(worker_idx + k) % len(tids)] for k in range(5)]
                # Warm episode templates once, then synchronize all 8 workers for steady-state soak
                for tid in subset:
                    w_env.reset(task_id=tid)
                barrier.wait()
                for _ in range(5):
                    for tid in subset:
                        t0 = time.perf_counter()
                        w_env.reset(task_id=tid)
                        latencies.append((time.perf_counter() - t0) * 1000.0)
            finally:
                w_env.close()
            return latencies

        with ThreadPoolExecutor(max_workers=8) as ex:
            all_lats = [ms for chunk in ex.map(_worker, range(8)) for ms in chunk]
        mean_ms = sum(all_lats) / len(all_lats)
        self.assertLess(mean_ms, 20.0, f"8-worker steady-state mean_reset_ms={mean_ms:.2f}ms >= 20ms")

    def test_zero_within_episode_slack_or_ticket_skeleton_repetition(self) -> None:
        corpus_raw = (Path(__file__).resolve().parents[1] / "saas_gym" / "world_corpus.json").read_text(encoding="utf-8")
        self.assertIsNone(
            re.search(r"\b(202[5-9]|FY2[5-9])\b", corpus_raw, re.I),
            "Hardcoded 2025-2029/FY25-FY29 year leaked into world_corpus.json",
        )
        corpus = _load_world_corpus()
        self.assertGreaterEqual(len(corpus.get("slack_threads", [])), 180)
        self.assertGreaterEqual(sum(len(v) for v in corpus.get("event_tickets", {}).values()), 70)
        self.assertGreaterEqual(len(corpus.get("open_tickets", [])), 20)
        self.assertGreaterEqual(len(corpus.get("sla_incidents", [])), 12)

        def _norm_skeleton(text: str, companies: list[str]) -> str:
            s = text
            for name in sorted(companies, key=len, reverse=True):
                s = s.replace(name, "<CO>")
            s = re.sub(r"\binv_bg_[0-9_]+\b", "<INV>", s)
            s = re.sub(r"\b(?:SWIFT|CHAPS|SEPA|EFT)-[A-Z]{2}-\d+\b", "<WIRE>", s)
            s = re.sub(r"\bPO-\d{4}-\d+\b", "<PO>", s)
            s = re.sub(r"\b(?:US|GB|DE|FR|NL|CA)\d{8,10}\b", "<VAT>", s)
            s = re.sub(r"\$\d[\d,]*(?:\.\d{2})?", "<AMT>", s)
            s = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", "<DATE>", s)
            s = re.sub(r"\b\d{4}-\d{2}\b", "<YM>", s)
            s = re.sub(r"\b20\d{2}\b", "<YR>", s)
            s = re.sub(r"\b\d+\b", "<N>", s)
            s = re.sub(r"\b(?:starter|growth|enterprise)\b", "<TIER>", s, flags=re.I)
            s = re.sub(r"\b(?:US|GB|DE|FR|NL|CA)\b", "<CC>", s)
            return re.sub(r"\s+", " ", s).strip().lower()

        cases = [
            ("2026-05-15", 600001),
            ("2026-08-20", 600042),
            ("2027-02-10", 600077),
            ("2028-02-02", 777123),
            ("2029-09-15", 777124),
        ]
        for anchor, seed in cases:
            w = _simulate_company_world(anchor, world_seed=seed)
            companies = [a["name"] for a in w["accounts"]]
            tkt_dups = {
                k: v for k, v in Counter(_norm_skeleton(t["subject"], companies) for t in w["tickets"]).items() if v > 1
            }
            slk_dups = {
                k: v for k, v in Counter(_norm_skeleton(m["text"], companies) for m in w["slack_messages"]).items() if v > 1
            }
            self.assertEqual(tkt_dups, {}, f"{anchor}/{seed}: repeated ticket subject skeletons {tkt_dups}")
            self.assertEqual(slk_dups, {}, f"{anchor}/{seed}: repeated Slack message skeletons {slk_dups}")
            ch_counts = Counter(m["channel"] for m in w["slack_messages"])
            self.assertEqual(len(ch_counts), 6, f"{anchor}/{seed}: missing Slack channels")
            self.assertGreaterEqual(min(ch_counts.values()), 6, f"{anchor}/{seed}: sparse Slack channel {ch_counts}")
            self.assertEqual(len({s["region"] for s in w["sla_incidents"]}), 3, f"{anchor}/{seed}: duplicate SLA regions")


if __name__ == "__main__":
    unittest.main()
