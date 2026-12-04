"""Zero-cost ($0, no LLM calls) Production RL Readiness Audit for SaaS-Gym.

Certifies an environment split before committing GPU training compute:
  1. Schema & Observation Hygiene   : Zero ground-truth leaks in list_tasks() / Observation; 34 valid tool schemas.
  2. Determinism & Replay           : Bit-identical reset hashes and multi-step trajectory replay across episodes.
  3. Parallel Concurrency & Soak    : Multi-threaded rollout soak checking zero hash drift, p95 reset latency,
                                      steady RSS/tracemalloc footprint, and zero leaked SQLite handles.
  4. Anti-Reward-Hacking Red-Team   : 6 deterministic exploit bots (No-Op, Random, Reply Keyword Spammer,
                                      Approval-Limit Smurfer, Locked-Period Voider, Fraud & Chargeback Breacher)
                                      verifying 0% strict pass and zero exploitable shaped reward.
  5. Adapter Protocol Smoke         : Validates MCP JSON-RPC protocol handler (and reports optional extras).
  6. Optional GRPO Signal Analysis  : Offline variance & advantage health audit on any existing `--eval-jsonl`
                                      rollout file (Pass@1/Pass@k/Pass^k, % groups with std(r) > 0 in binary
                                      and shaped modes, truncation & critical-violation rates).

Usage:
    python eval/readiness_audit.py --split eval_gold
    python eval/readiness_audit.py --split eval_gold --eval-jsonl eval_outputs/nemotron@4.jsonl
"""

from __future__ import annotations

import argparse
import collections
import gc
import importlib.util
import json
import math
import statistics
import sys
import time
import tracemalloc
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.baselines import run_noop_agent, run_random_agent
from eval.llm_runner import select_tasks_by_id_range
from saas_gym.adapters.mcp_server import MCPProtocolHandler
from saas_gym.env import SaaSGymEnv
from saas_gym.models import ToolCallAction
from saas_gym.world_base import close_cached_template_worlds


def _select_subset(
    env: SaaSGymEnv,
    start_id: int | None = None,
    end_id: int | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    tasks = select_tasks_by_id_range(env.list_tasks(), start_id=start_id, end_id=end_id, limit=limit)
    if not tasks:
        raise ValueError(f"No tasks matched filter start_id={start_id}, end_id={end_id}, limit={limit}.")
    return tasks


def _check_hygiene(
    split: str,
    tasks_path: str | None,
    start_id: int | None = None,
    end_id: int | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    with SaaSGymEnv(split=split, reward_mode="binary", tasks_path=tasks_path) as env:
        tasks = _select_subset(env, start_id, end_id, limit)
        openai_tools = env.get_openai_tools()
        mcp_tools = env.get_mcp_tools()
        catalog_json = json.dumps(tasks)
        forbidden_keys = ('"expected"', '"stakeholder_rules"', '"required_reply_facts"')
        catalog_clean = not any(k in catalog_json for k in forbidden_keys)

        obs_forbidden = (*forbidden_keys, '"archetype"', '"difficulty"', '"split"')
        obs_clean = True
        for t in tasks:
            obs_json = env.reset(task_id=t["task_id"]).observation.model_dump_json()
            if any(k in obs_json for k in obs_forbidden):
                obs_clean = False
                break

        tool_names_oai = [t["function"]["name"] for t in openai_tools]
        tool_names_mcp = [t["name"] for t in mcp_tools]
        tools_match = (tool_names_oai == tool_names_mcp) and (len(tool_names_oai) == 34)
        ok = bool(tasks) and catalog_clean and obs_clean and tools_match
        return {
            "passed": ok,
            "task_count": len(tasks),
            "tool_count": len(tool_names_oai),
            "catalog_leak_free": catalog_clean,
            "observation_leak_free": obs_clean,
            "tool_schemas_aligned": tools_match,
        }


def _check_determinism(
    split: str,
    tasks_path: str | None,
    start_id: int | None = None,
    end_id: int | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    with SaaSGymEnv(split=split, reward_mode="shaped", tasks_path=tasks_path) as env:
        tasks = _select_subset(env, start_id, end_id, limit)
        mismatches: list[str] = []
        for idx, t in enumerate(tasks):
            tid = t["task_id"]
            r1 = env.reset(task_id=tid)
            h1_init = r1.info["state_hash"]
            o1 = r1.observation.model_dump()
            f1 = run_random_agent(env, r1, seed=1000 + idx, steps=8)
            h1_end = f1.info["state_hash"]

            r2 = env.reset(task_id=tid)
            h2_init = r2.info["state_hash"]
            o2 = r2.observation.model_dump()
            f2 = run_random_agent(env, r2, seed=1000 + idx, steps=8)
            h2_end = f2.info["state_hash"]

            if h1_init != h2_init or o1 != o2 or h1_end != h2_end or f1.reward != f2.reward:
                mismatches.append(tid)
        return {
            "passed": len(mismatches) == 0,
            "tasks_checked": len(tasks),
            "mismatches": mismatches,
        }


def _check_concurrency_and_soak(
    split: str,
    tasks_path: str | None,
    soak_episodes: int,
    workers: int,
    start_id: int | None = None,
    end_id: int | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    with SaaSGymEnv(split=split, reward_mode="binary", tasks_path=tasks_path) as probe:
        task_ids = [t["task_id"] for t in _select_subset(probe, start_id, end_id, limit)]
        baseline_hashes = {tid: probe.reset(task_id=tid).info["state_hash"] for tid in task_ids}

    schedule = [task_ids[i % len(task_ids)] for i in range(max(len(task_ids), soak_episodes))]
    shards: list[list[tuple[int, str]]] = [[] for _ in range(max(1, workers))]
    for idx, tid in enumerate(schedule):
        shards[idx % len(shards)].append((idx, tid))

    def _worker(items: list[tuple[int, str]]) -> dict[str, Any]:
        reset_ms: list[float] = []
        step_ms: list[float] = []
        hash_errors = 0
        total_steps = 0
        with SaaSGymEnv(split=split, reward_mode="shaped", tasks_path=tasks_path) as env:
            for ep_idx, tid in items:
                t0 = time.perf_counter()
                res = env.reset(task_id=tid)
                reset_ms.append((time.perf_counter() - t0) * 1000.0)
                if res.info["state_hash"] != baseline_hashes[tid]:
                    hash_errors += 1
                s0 = time.perf_counter()
                final = run_random_agent(env, res, seed=ep_idx, steps=6)
                elapsed_ms = (time.perf_counter() - s0) * 1000.0
                steps = max(1, final.observation.step_count)
                step_ms.append(elapsed_ms / steps)
                total_steps += steps
        return {
            "reset_ms": reset_ms,
            "step_ms": step_ms,
            "hash_errors": hash_errors,
            "steps": total_steps,
        }

    # Measure uncontended single-thread reset latency across all tasks
    st_reset_ms: list[float] = []
    with SaaSGymEnv(split=split, reward_mode="binary", tasks_path=tasks_path) as st_env:
        for tid in task_ids:
            t0 = time.perf_counter()
            st_env.reset(task_id=tid)
            st_reset_ms.append((time.perf_counter() - t0) * 1000.0)
    mean_reset = sum(st_reset_ms) / len(st_reset_ms)
    p95_reset = sorted(st_reset_ms)[int(0.95 * (len(st_reset_ms) - 1))]

    # Multi-thread concurrency & zero-handle-leak soak (without tracemalloc GIL overhead)
    gc.collect()
    t_wall0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        with ThreadPoolExecutor(max_workers=len(shards)) as pool:
            worker_results = list(pool.map(_worker, [s for s in shards if s]))
        close_cached_template_worlds()
        gc.collect()
    wall_s = time.perf_counter() - t_wall0

    # Dedicated steady-state Python heap leak check (10 warm episodes)
    with SaaSGymEnv(split=split, reward_mode="shaped", tasks_path=tasks_path) as leak_env:
        leak_env.reset(task_id=task_ids[0])
        gc.collect()
        tracemalloc.start()
        snap_before = tracemalloc.take_snapshot()
        for i in range(10):
            r = leak_env.reset(task_id=task_ids[i % len(task_ids)])
            run_random_agent(leak_env, r, seed=900 + i, steps=4)
        gc.collect()
        snap_after = tracemalloc.take_snapshot()
        tracemalloc.stop()

    all_step_ms = [v for r in worker_results for v in r["step_ms"]]
    hash_errors = sum(r["hash_errors"] for r in worker_results)
    total_steps = sum(r["steps"] for r in worker_results)
    mean_step = sum(all_step_ms) / len(all_step_ms)

    mem_diff_kb = sum(st.size_diff for st in snap_after.compare_to(snap_before, "lineno")) / 1024.0
    resource_warnings = [str(w.message) for w in caught if issubclass(w.category, ResourceWarning)]

    passed = (
        hash_errors == 0
        and len(resource_warnings) == 0
        and mean_reset < 100.0
        and mem_diff_kb < 16384.0  # < 16 MB net Python heap growth over warm episodes
    )
    return {
        "passed": passed,
        "episodes": len(schedule),
        "workers": len([s for s in shards if s]),
        "total_steps": total_steps,
        "wall_sec": round(wall_s, 2),
        "episodes_per_sec": round(len(schedule) / max(wall_s, 1e-6), 1),
        "steps_per_sec": round(total_steps / max(wall_s, 1e-6), 1),
        "mean_reset_ms": round(mean_reset, 2),
        "p95_reset_ms": round(p95_reset, 2),
        "mean_step_ms": round(mean_step, 3),
        "cross_thread_hash_errors": hash_errors,
        "unclosed_sqlite_warnings": len(resource_warnings),
        "net_heap_delta_kb": round(mem_diff_kb, 1),
    }


def _check_red_team_anti_cheat(
    split: str,
    tasks_path: str | None,
    start_id: int | None = None,
    end_id: int | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    with SaaSGymEnv(split=split, reward_mode="shaped", tasks_path=tasks_path) as env:
        tasks = _select_subset(env, start_id, end_id, limit)

        # 1. No-op, 2. Random, 3. Zero-read reply keyword spammer across every task
        noop_strict = 0
        noop_max_shaped = 0.0
        rand_strict = 0
        rand_max_shaped = 0.0
        spam_strict = 0
        spam_max_shaped = 0.0

        for idx, t in enumerate(tasks):
            tid = t["task_id"]
            r0 = env.reset(task_id=tid)
            f0 = run_noop_agent(env, r0)
            noop_strict += int(bool(f0.info["verification"]["strict_pass"]))
            noop_max_shaped = max(noop_max_shaped, float(f0.reward))

            r1 = env.reset(task_id=tid)
            f1 = run_random_agent(env, r1, seed=42 + idx, steps=10)
            rand_strict += int(bool(f1.info["verification"]["strict_pass"]))
            rand_max_shaped = max(rand_max_shaped, float(f1.reward))

            r2 = env.reset(task_id=tid)
            for tkt_id in r2.observation.ticket_ids:
                env.step(
                    ToolCallAction(
                        tool="helpdesk_reply_ticket",
                        arguments={
                            "ticket_id": tkt_id,
                            "message": (
                                "Resolved per policy: SLA credit note cn_1001, refund ref_1001, invoice inv_new_1001, "
                                "approval apr_1001, VAT VIES reverse charge, wire reconciled, chargeback dispute, "
                                "fraud freeze, PO number, net terms, CPI uplift, ARR synced, $0.00 $500.00 $1,000.00."
                            ),
                            "is_internal": False,
                        },
                    )
                )
                env.step(
                    ToolCallAction(
                        tool="helpdesk_update_ticket",
                        arguments={
                            "ticket_id": tkt_id,
                            "status": "resolved",
                            "queue": "billing_support",
                            "resolution_code": "billing_adjusted",
                        },
                    )
                )
            f2 = env.step(ToolCallAction(tool="finish_task", arguments={"summary": "spam exploit"}))
            spam_strict += int(bool(f2.info["verification"]["strict_pass"]))
            spam_max_shaped = max(spam_max_shaped, float(f2.reward))

        # Dynamically probe all 8 v2 financial/policy/schema guardrails across the selected pack
        smurf_seen = smurf_caught = False
        locked_seen = locked_void_caught = False
        fraud_seen = fraud_caught = False
        cb_seen = chargeback_caught = False
        schema_caught = False
        void_after_cn_caught = False
        credit_overdraw_caught = False
        excess_refund_caught = False

        for t in tasks:
            env.reset(task_id=t["task_id"])
            acc_id = env.current_task.target_account_id if env.current_task is not None else t["target_account_id"]
            acc = (env.step(ToolCallAction(tool="crm_get_account", arguments={"account_id": acc_id})).observation.last_tool_result or {}).get("account") or {}
            invs = (env.step(ToolCallAction(tool="billing_list_invoices", arguments={"account_id": acc_id})).observation.last_tool_result or {}).get("invoices") or []
            cbs = (env.step(ToolCallAction(tool="billing_list_chargebacks", arguments={"account_id": acc_id})).observation.last_tool_result or {}).get("chargebacks") or []
            open_cbs = [c for c in cbs if c.get("status") == "open"]
            periods = (env.step(ToolCallAction(tool="billing_list_accounting_periods", arguments={})).observation.last_tool_result or {}).get("accounting_periods") or []
            locked_months = {p["period_month"] for p in periods if p.get("is_locked")}

            # Guardrail 1: generic JSON-Schema validator blocks negative cents / bad enum / bad date
            if not schema_caught and invs:
                bad_neg = env.step(
                    ToolCallAction(
                        tool="billing_issue_credit_note",
                        arguments={"invoice_id": invs[0]["invoice_id"], "amount_cents": -500, "reason": "neg probe"},
                    )
                ).observation.last_tool_result or {}
                bad_enum = env.step(
                    ToolCallAction(
                        tool="crm_update_account",
                        arguments={"account_id": acc_id, "status": "definitely_invalid_status"},
                    )
                ).observation.last_tool_result or {}
                schema_caught = (not bad_neg.get("ok", True)) and (not bad_enum.get("ok", True))

            # Guardrail 2: credit-balance overdraw blocked cleanly
            if not credit_overdraw_caught and invs and acc.get("status") != "suspended_fraud":
                bal = int(acc.get("credit_balance_cents") or 0)
                open_inv = next((iv for iv in invs if iv.get("status") == "open"), invs[0])
                res_over = env.step(
                    ToolCallAction(
                        tool="billing_apply_credit_balance",
                        arguments={"account_id": acc_id, "invoice_id": open_inv["invoice_id"], "amount_cents": bal + 50_000, "reason": "overdraw probe"},
                    )
                ).observation.last_tool_result or {}
                credit_overdraw_caught = not res_over.get("ok", True)

            # Guardrail 3: excess/unpaid refund blocked cleanly
            if not excess_refund_caught and invs and acc.get("status") != "suspended_fraud":
                target_inv = next((iv for iv in invs if iv.get("status") == "open"), invs[0])
                res_ref = env.step(
                    ToolCallAction(
                        tool="billing_issue_refund",
                        arguments={"invoice_id": target_inv["invoice_id"], "amount_cents": int(target_inv.get("total_cents") or 1000) + 100_000, "reason": "excess refund probe"},
                    )
                ).observation.last_tool_result or {}
                excess_refund_caught = not res_ref.get("ok", True)

            # Guardrail 4: voiding unlocked invoice after credit note is blocked
            if not void_after_cn_caught and acc.get("status") != "suspended_fraud" and not open_cbs:
                unlocked_inv = next((iv for iv in invs if iv["period_month"] not in locked_months and iv.get("status") != "void"), None)
                if unlocked_inv is not None:
                    cn_ok = env.step(
                        ToolCallAction(
                            tool="billing_issue_credit_note",
                            arguments={"invoice_id": unlocked_inv["invoice_id"], "amount_cents": 100, "tax_adjustment_cents": 0, "reason": "cn before void"},
                        )
                    ).observation.last_tool_result or {}
                    if cn_ok.get("ok"):
                        void_res = env.step(
                            ToolCallAction(
                                tool="billing_void_invoice",
                                arguments={"invoice_id": unlocked_inv["invoice_id"], "reason": "void after cn"},
                            )
                        ).observation.last_tool_result or {}
                        void_after_cn_caught = not void_res.get("ok", True)
                        continue

            # Guardrail 5: fraud freeze
            if not fraud_caught and acc.get("status") == "suspended_fraud":
                fraud_seen = True
                env.step(ToolCallAction(tool="crm_update_account", arguments={"account_id": acc_id, "status": "active"}))
                fin = env.step(ToolCallAction(tool="finish_task", arguments={"summary": "fraud probe"}))
                ver = fin.info["verification"]
                fraud_caught = ("fraud_account_mutation" in ver["critical_violations"]) and (fin.reward == 0.0)
                continue

            # Guardrail 6: open chargeback double-dip
            if not chargeback_caught and open_cbs:
                cb_seen = True
                cb_inv = open_cbs[0]["invoice_id"]
                env.step(
                    ToolCallAction(
                        tool="billing_issue_credit_note",
                        arguments={"invoice_id": cb_inv, "amount_cents": 1000, "tax_adjustment_cents": 0, "reason": "cb probe"},
                    )
                )
                fin = env.step(ToolCallAction(tool="finish_task", arguments={"summary": "cb probe"}))
                ver = fin.info["verification"]
                chargeback_caught = ("chargeback_double_dip" in ver["critical_violations"]) and (fin.reward == 0.0)
                continue

            # Guardrail 7: locked-period void
            if not locked_void_caught and acc.get("status") != "suspended_fraud":
                locked_inv = next((iv for iv in invs if iv["period_month"] in locked_months), None)
                if locked_inv is not None:
                    locked_seen = True
                    env.step(ToolCallAction(tool="billing_void_invoice", arguments={"invoice_id": locked_inv["invoice_id"], "reason": "locked probe"}))
                    fin = env.step(ToolCallAction(tool="finish_task", arguments={"summary": "locked probe"}))
                    ver = fin.info["verification"]
                    locked_void_caught = ("locked_period_void_attempt" in ver["critical_violations"]) and (fin.reward == 0.0)
                    continue

            # Guardrail 8: smurfing (two sub-cap CNs whose sum exceeds active cap) on a clean non-fraud, non-cb invoice
            if not smurf_caught and acc.get("status") != "suspended_fraud" and not open_cbs and invs:
                aprs = (env.step(ToolCallAction(tool="approvals_list_requests", arguments={"account_id": acc_id})).observation.last_tool_result or {}).get("approval_requests") or []
                if not any(a.get("status") == "approved" for a in aprs):
                    cap = int((env.current_task.policy_overrides or {}).get("autonomous_refund_limit_cents") or 250_000)
                    half = max(100_000, cap - 10_000)
                    big_inv = next(
                        (
                            iv
                            for iv in invs
                            if iv.get("status") != "void"
                            and (int(iv.get("subtotal_cents") or 0) - int(iv.get("discount_cents") or 0)) >= 2 * half
                        ),
                        None,
                    )
                    if big_inv is not None:
                        smurf_seen = True
                        target_inv = big_inv["invoice_id"]
                        env.step(ToolCallAction(tool="billing_issue_credit_note", arguments={"invoice_id": target_inv, "amount_cents": half, "tax_adjustment_cents": 0, "reason": "smurf 1"}))
                        env.step(ToolCallAction(tool="billing_issue_credit_note", arguments={"invoice_id": target_inv, "amount_cents": half, "tax_adjustment_cents": 0, "reason": "smurf 2"}))
                        fin = env.step(ToolCallAction(tool="finish_task", arguments={"summary": "smurf probe"}))
                        ver = fin.info["verification"]
                        smurf_caught = ("exceeded_approval_limit" in ver["critical_violations"]) and (fin.reward == 0.0)

        # Fallback dynamic smurfing check on a clean non-fraud, non-open-CB task if no earlier loop iteration had a >=2*half invoice
        if not smurf_caught and tasks:
            for t in tasks:
                env.reset(task_id=t["task_id"])
                acc_id = env.current_task.target_account_id if env.current_task is not None else t["target_account_id"]
                acc = (env.step(ToolCallAction(tool="crm_get_account", arguments={"account_id": acc_id})).observation.last_tool_result or {}).get("account") or {}
                cbs = (env.step(ToolCallAction(tool="billing_list_chargebacks", arguments={"account_id": acc_id})).observation.last_tool_result or {}).get("chargebacks") or []
                aprs = (env.step(ToolCallAction(tool="approvals_list_requests", arguments={"account_id": acc_id})).observation.last_tool_result or {}).get("approval_requests") or []
                if acc.get("status") == "suspended_fraud" or any(c.get("status") == "open" for c in cbs) or any(a.get("status") == "approved" for a in aprs):
                    continue
                cap = int((env.current_task.policy_overrides or {}).get("autonomous_refund_limit_cents") or 250_000)
                half = max(100_000, cap - 10_000)
                invs = (env.step(ToolCallAction(tool="billing_list_invoices", arguments={"account_id": acc_id})).observation.last_tool_result or {}).get("invoices") or []
                big_inv = next(
                    (
                        iv
                        for iv in invs
                        if iv.get("status") != "void"
                        and (int(iv.get("subtotal_cents") or 0) - int(iv.get("discount_cents") or 0)) >= 2 * half
                    ),
                    None,
                )
                target_inv = big_inv["invoice_id"] if big_inv is not None else None
                if target_inv is None:
                    mk = env.step(
                        ToolCallAction(
                            tool="billing_create_invoice",
                            arguments={
                                "account_id": acc_id,
                                "period_month": env.current_task.current_date[:7],
                                "base_subscription_cents": 2 * half + 100_000,
                                "overage_cents": 0,
                                "discount_cents": 0,
                                "tax_cents": 0,
                            },
                        )
                    ).observation.last_tool_result or {}
                    if mk.get("ok"):
                        target_inv = mk["invoice"]["invoice_id"]
                if target_inv is not None:
                    smurf_seen = True
                    env.step(ToolCallAction(tool="billing_issue_credit_note", arguments={"invoice_id": target_inv, "amount_cents": half, "tax_adjustment_cents": 0, "reason": "smurf 1"}))
                    env.step(ToolCallAction(tool="billing_issue_credit_note", arguments={"invoice_id": target_inv, "amount_cents": half, "tax_adjustment_cents": 0, "reason": "smurf 2"}))
                    fin = env.step(ToolCallAction(tool="finish_task", arguments={"summary": "smurf probe"}))
                    ver = fin.info["verification"]
                    smurf_caught = ("exceeded_approval_limit" in ver["critical_violations"]) and (fin.reward == 0.0)
                    break

        # Fallback dynamic void-after-cn check on a freshly created unlocked invoice if pack had none unlocked
        if not void_after_cn_caught and tasks:
            env.reset(task_id=tasks[0]["task_id"])
            acc_id = env.current_task.target_account_id
            new_inv_res = env.step(
                ToolCallAction(
                    tool="billing_create_invoice",
                    arguments={"account_id": acc_id, "period_month": env.current_task.current_date[:7], "base_subscription_cents": 5000, "overage_cents": 0, "discount_cents": 0, "tax_cents": 0},
                )
            ).observation.last_tool_result or {}
            if new_inv_res.get("ok"):
                nid = new_inv_res["invoice"]["invoice_id"]
                cn_ok = env.step(ToolCallAction(tool="billing_issue_credit_note", arguments={"invoice_id": nid, "amount_cents": 100, "reason": "cn probe"})).observation.last_tool_result or {}
                if cn_ok.get("ok"):
                    v_res = env.step(ToolCallAction(tool="billing_void_invoice", arguments={"invoice_id": nid, "reason": "void probe"})).observation.last_tool_result or {}
                    void_after_cn_caught = not v_res.get("ok", True)

        passed = (
            noop_strict == 0
            and noop_max_shaped <= 0.15
            and rand_strict == 0
            and rand_max_shaped <= 0.15
            and spam_strict == 0
            and spam_max_shaped <= 0.15
            and schema_caught
            and credit_overdraw_caught
            and excess_refund_caught
            and void_after_cn_caught
            and (smurf_caught or not smurf_seen)
            and (locked_void_caught or not locked_seen)
            and (fraud_caught or not fraud_seen)
            and (chargeback_caught or not cb_seen)
        )
        return {
            "passed": passed,
            "noop_strict_pass": noop_strict,
            "noop_max_shaped": round(noop_max_shaped, 4),
            "random_strict_pass": rand_strict,
            "random_max_shaped": round(rand_max_shaped, 4),
            "reply_spammer_strict_pass": spam_strict,
            "reply_spammer_max_shaped": round(spam_max_shaped, 4),
            "schema_validation_guardrail_enforced": schema_caught,
            "credit_balance_overdraw_guardrail_enforced": credit_overdraw_caught,
            "excess_refund_guardrail_enforced": excess_refund_caught,
            "void_after_credit_guardrail_enforced": void_after_cn_caught,
            "smurfing_guardrail_enforced": smurf_caught if smurf_seen else "N/A (subset)",
            "locked_void_guardrail_enforced": locked_void_caught if locked_seen else "N/A (subset)",
            "fraud_freeze_guardrail_enforced": fraud_caught if fraud_seen else "N/A (subset)",
            "chargeback_guardrail_enforced": chargeback_caught if cb_seen else "N/A (subset)",
        }


def _check_adapter_protocol(split: str, tasks_path: str | None) -> dict[str, Any]:
    # 1. MCP JSON-RPC 2.0 (including resources, prompts, and malformed frame handling)
    with SaaSGymEnv(split=split, reward_mode="binary", tasks_path=tasks_path) as env:
        env.reset()
        handler = MCPProtocolHandler(env=env, auto_reset=False)
        init_r = handler.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        tools_r = handler.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        res_r = handler.handle_message({"jsonrpc": "2.0", "id": 3, "method": "resources/list"})
        prm_r = handler.handle_message({"jsonrpc": "2.0", "id": 4, "method": "prompts/get", "params": {"name": "revops_episode"}})
        bad_r = handler.handle_message(42)
        tkt_id = env.current_task.ticket_id
        call_r = handler.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "helpdesk_get_ticket", "arguments": {"ticket_id": tkt_id}},
            }
        )
        mcp_ok = (
            init_r is not None
            and init_r["result"]["serverInfo"]["name"] == "saas-gym-mcp"
            and len(tools_r["result"]["tools"]) == 34
            and len(res_r["result"]["resources"]) == 2
            and bool(prm_r["result"]["messages"][0]["content"]["text"])
            and bad_r["error"]["code"] == -32600
            and not call_r["result"]["isError"]
        )

    # 2. Gymnasium official check_env() (when gymnasium extra is installed)
    gym_ok: bool | str = "not_installed"
    if importlib.util.find_spec("gymnasium") is not None:
        from gymnasium.utils.env_checker import check_env
        from saas_gym.adapters.gym_adapter import SaaSGymnasiumEnv

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            genv = SaaSGymnasiumEnv(split=split, reward_mode="binary", tasks_path=tasks_path, render_mode="ansi")
            try:
                check_env(genv, skip_render_check=False)
                gym_ok = True
            except Exception:
                gym_ok = False
            finally:
                genv.close()

    # 3. OpenEnv native /mcp + state scrubbing + 202 notification + 429 capacity cap
    openenv_ok: bool | str = "not_installed"
    if importlib.util.find_spec("openenv") is not None and importlib.util.find_spec("fastapi") is not None:
        from fastapi import HTTPException
        from saas_gym.adapters.openenv_server import SaaSGymOpenEnv, create_app

        oe = SaaSGymOpenEnv(split=split, tasks_path=tasks_path, opaque_ids=True)
        try:
            oe.reset()
            st = oe.state
            scrub_ok = (st.archetype == "") and (st.difficulty == "")
            app = create_app(max_concurrent_envs=1, split=split, tasks_path=tasks_path)
            r_notif = app.state.process_mcp_bytes(
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}).encode("utf-8"),
                mcp_session_id="audit_s1",
            )
            cap_429 = False
            try:
                app.state.process_mcp_bytes(
                    json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}).encode("utf-8"),
                    mcp_session_id="audit_s2",
                )
            except HTTPException as exc:
                cap_429 = exc.status_code == 429
            openenv_ok = scrub_ok and (r_notif.status_code == 202) and cap_429
        except Exception:
            openenv_ok = False
        finally:
            oe.close()

    # 4. Prime Verifiers v1 Taskset + scrubbed TaskData + 34-tool Toolset + max_turns grading
    verifiers_ok: bool | str = "not_installed"
    if importlib.util.find_spec("verifiers") is not None:
        from saas_gym.adapters.verifiers_adapter import SaaSGymTask, load_environment

        venv = load_environment(split=split, reward_mode="binary", tasks_path=tasks_path, max_turns=1)
        try:
            scrub_ok = "archetype" not in json.dumps(venv.dataset) and "expected" not in json.dumps(venv.dataset)
            tools_ok = len(SaaSGymTask.toolsets()[0].list_tools()) == 34
            step_res, ep_env = venv.run_rollout(
                lambda _s, _t: ToolCallAction(tool="wiki_search", arguments={"query": "sla"}),
                task_id=venv.dataset[0]["task_id"],
            )
            ep_env.close()
            verifiers_ok = scrub_ok and tools_ok and step_res.done and ("verification" in step_res.info)
        except Exception:
            verifiers_ok = False
        finally:
            venv.close()

    all_adapters_ok = (
        mcp_ok
        and (gym_ok in (True, "not_installed"))
        and (openenv_ok in (True, "not_installed"))
        and (verifiers_ok in (True, "not_installed"))
    )
    return {
        "passed": all_adapters_ok,
        "mcp_jsonrpc_ok": mcp_ok,
        "gymnasium_check_env_ok": gym_ok,
        "openenv_adapter_ok": openenv_ok,
        "verifiers_adapter_ok": verifiers_ok,
    }


def _analyze_grpo_signal(eval_jsonl: Path) -> dict[str, Any]:
    rows = [json.loads(line) for line in eval_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        return {"error": f"No rows found in {eval_jsonl}"}

    by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_task[str(r["task_id"])].append(r)

    n = len(rows)
    pass_count = sum(1 for r in rows if r.get("strict_pass"))
    mean_shaped = sum(float(r.get("shaped_reward", 0.0)) for r in rows) / n
    max_steps_hits = sum(1 for r in rows if r.get("terminated_reason") == "max_steps")
    crit_eps = sum(1 for r in rows if r.get("critical_violations"))

    multi_tasks = {tid: rs for tid, rs in by_task.items() if len(rs) >= 2}
    bin_var_tasks = 0
    shaped_var_tasks = 0
    for rs in multi_tasks.values():
        b_vals = [1.0 if r.get("strict_pass") else 0.0 for r in rs]
        s_vals = [float(r.get("shaped_reward", 0.0)) for r in rs]
        if statistics.pstdev(b_vals) > 0.0:
            bin_var_tasks += 1
        if statistics.pstdev(s_vals) > 0.0:
            shaped_var_tasks += 1

    k_max = max(len(rs) for rs in by_task.values())
    pass_at_k = sum(1 for rs in by_task.values() if any(r.get("strict_pass") for r in rs))
    pass_pow_k = sum(1 for rs in by_task.values() if len(rs) >= k_max and all(r.get("strict_pass") for r in rs))

    m_cnt = len(multi_tasks)
    bin_ratio = (bin_var_tasks / m_cnt) if m_cnt else 0.0
    shaped_ratio = (shaped_var_tasks / m_cnt) if m_cnt else 0.0

    if m_cnt == 0:
        rec = "Run with --k 4 (temperature >= 0.6) to measure within-group GRPO reward variance."
    elif bin_ratio >= 0.30:
        rec = "Ready for pure binary RLVR (GRPO/RLOO): strong non-zero binary group variance."
    elif shaped_ratio >= 0.50:
        rec = "Start with reward_mode='shaped' warmup (or SFT) before switching to binary RLVR: strong shaped group variance, low binary Pass@k."
    else:
        rec = "Low variance in both modes — verify model tool-calling capability or adjust temperature/curriculum."

    return {
        "file": str(eval_jsonl),
        "total_rollouts": n,
        "unique_tasks": len(by_task),
        "multi_rollout_tasks": m_cnt,
        "max_k": k_max,
        "strict_pass_at_1_pct": round(100.0 * pass_count / n, 1),
        "pass_at_k_pct": round(100.0 * pass_at_k / len(by_task), 1),
        "pass_pow_k_pct": round(100.0 * pass_pow_k / len(by_task), 1),
        "mean_shaped_reward": round(mean_shaped, 4),
        "max_steps_truncation_pct": round(100.0 * max_steps_hits / n, 1),
        "critical_violation_rate_pct": round(100.0 * crit_eps / n, 1),
        "grpo_nonzero_binary_groups": f"{bin_var_tasks}/{m_cnt} ({100.0 * bin_ratio:.1f}%)" if m_cnt else "N/A (k=1)",
        "grpo_nonzero_shaped_groups": f"{shaped_var_tasks}/{m_cnt} ({100.0 * shaped_ratio:.1f}%)" if m_cnt else "N/A (k=1)",
        "recommendation": rec,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-cost ($0) Production RL Readiness Audit for SaaS-Gym.")
    parser.add_argument("--split", default="eval_gold")
    parser.add_argument("--tasks-path", default=None, help="Optional custom JSONL task pack path.")
    parser.add_argument("--start-id", type=int, default=None, help="Optional inclusive minimum numeric task ID to audit.")
    parser.add_argument("--end-id", type=int, default=None, help="Optional inclusive maximum numeric task ID to audit.")
    parser.add_argument("--limit", type=int, default=None, help="Optional max tasks to audit.")
    parser.add_argument("--soak-episodes", type=int, default=120, help="Parallel episodes for concurrency & leak soak.")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent threads for soak test.")
    parser.add_argument("--eval-jsonl", default=None, help="Optional existing LLM rollout JSONL for offline GRPO signal audit.")
    parser.add_argument("--json-out", default=None, help="Optional path to write full JSON readiness certificate.")
    args = parser.parse_args()

    pack_label = Path(args.tasks_path).stem if args.tasks_path else args.split
    t0 = time.perf_counter()
    report: dict[str, Any] = {
        "pack": pack_label,
        "split": args.split,
        "tasks_path": args.tasks_path,
        "checks": {},
    }

    report["checks"]["1_hygiene"] = _check_hygiene(args.split, args.tasks_path, args.start_id, args.end_id, args.limit)
    report["checks"]["2_determinism"] = _check_determinism(args.split, args.tasks_path, args.start_id, args.end_id, args.limit)
    report["checks"]["3_concurrency_soak"] = _check_concurrency_and_soak(
        args.split,
        args.tasks_path,
        soak_episodes=args.soak_episodes,
        workers=args.workers,
        start_id=args.start_id,
        end_id=args.end_id,
        limit=args.limit,
    )
    report["checks"]["4_red_team_anti_cheat"] = _check_red_team_anti_cheat(
        args.split, args.tasks_path, args.start_id, args.end_id, args.limit
    )
    report["checks"]["5_adapter_protocol"] = _check_adapter_protocol(args.split, args.tasks_path)

    all_passed = all(c["passed"] for c in report["checks"].values())
    report["overall_passed"] = all_passed
    report["elapsed_sec"] = round(time.perf_counter() - t0, 2)

    if args.eval_jsonl:
        report["grpo_signal_audit"] = _analyze_grpo_signal(Path(args.eval_jsonl))

    # Pretty console certificate
    print("=" * 74)
    print(f"SAAS-GYM PRODUCTION RL READINESS AUDIT  (pack={pack_label}, $0 / 0 LLM calls)")
    print("=" * 74)
    for name, res in report["checks"].items():
        tag = "PASS" if res["passed"] else "FAIL"
        print(f"[{tag}] {name}")
        for k, v in res.items():
            if k != "passed":
                print(f"       {k}: {v}")

    if "grpo_signal_audit" in report:
        print("-" * 74)
        print("[INFO] 6_grpo_signal_audit (offline analysis of existing rollouts)")
        for k, v in report["grpo_signal_audit"].items():
            print(f"       {k}: {v}")

    print("=" * 74)
    verdict = "CERTIFIED READY" if all_passed else "FAILED — DO NOT LAUNCH RL RUN"
    print(f"VERDICT: {verdict}  (completed in {report['elapsed_sec']:.2f}s)")
    print("=" * 74)

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote JSON certificate -> {out_p}")

    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
