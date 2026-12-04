"""Phase 4 automated CI fuzzer & adapter contract suite.

Replaces recurring manual engine audits by fuzzing all 34 tools, MCP/OpenEnv JSON-RPC frames,
Gymnasium `check_env()`, Verifiers v1 hooks/truncation/scrubbing, and zero-read anti-hack probes.
"""

from __future__ import annotations

import importlib.util
import json
import random
import unittest
from pathlib import Path
from typing import Any

from saas_gym.adapters.mcp_server import MCPProtocolHandler
from saas_gym.env import SaaSGymEnv
from saas_gym.models import ToolCallAction
from saas_gym.tools import TOOL_SPECS

HAS_GYM = importlib.util.find_spec("gymnasium") is not None
HAS_OPENENV = importlib.util.find_spec("openenv") is not None and importlib.util.find_spec("fastapi") is not None
HAS_VERIFIERS = importlib.util.find_spec("verifiers") is not None
REPO_ROOT = Path(__file__).resolve().parent.parent


class TestFuzzAndContracts(unittest.TestCase):
    def test_fuzz_all_34_tools_bad_types_enums_dates_void_and_locked(self) -> None:
        rng = random.Random(2026_0404)
        bad_atoms: list[Any] = [
            None,
            "",
            -1,
            -999_999,
            0,
            10**12,
            True,
            False,
            3.14159,
            "not-a-date",
            "2026-02-30",
            "INVALID_ENUM_VALUE",
            ["unexpected", "list"],
            {"unexpected": "dict"},
            "'; DROP TABLE invoices; --",
        ]

        with SaaSGymEnv(split="eval_gold", reward_mode="shaped", opaque_ids=True) as env:
            r0 = env.reset(seed=500001)
            # Increase step budget on local test task copy so all 34 tools can be fuzzed in one DB
            env._task.max_steps = 500
            acc_id = env.current_task.target_account_id
            invs = (
                env.step(ToolCallAction(tool="billing_list_invoices", arguments={"account_id": acc_id}))
                .observation.last_tool_result.get("invoices", [])
            )
            locked_inv_id = invs[0]["invoice_id"] if invs else "inv_missing"

            # Fuzz every single non-terminal tool across 6 malformed argument vectors each
            for spec in TOOL_SPECS:
                if spec.name == "finish_task":
                    continue
                props = spec.parameters.get("properties") or {}
                prop_names = list(props.keys())

                vectors: list[dict[str, Any]] = [
                    {},  # missing required args (or empty valid read)
                    {"__unexpected_extra_key__": "boom"},  # additionalProperties=False check
                    {k: rng.choice(bad_atoms) for k in prop_names},
                    {k: -5000 for k in prop_names},
                    {k: True for k in prop_names},
                    {k: "2026-02-30" for k in prop_names},
                ]
                for args in vectors:
                    step_res = env.step(ToolCallAction(tool=spec.name, arguments=args))
                    self.assertFalse(step_res.done, f"Tool {spec.name} unexpectedly terminated episode on {args}")
                    res = step_res.observation.last_tool_result
                    self.assertIsInstance(res, dict)
                    self.assertIn("ok", res)

            # Explicitly fuzz voiding a locked-period invoice and crediting a nonexistent/negative invoice
            res_lock = env.step(
                ToolCallAction(
                    tool="billing_void_invoice",
                    arguments={"invoice_id": locked_inv_id, "reason": "fuzz locked void"},
                )
            ).observation.last_tool_result
            self.assertFalse(res_lock["ok"])

            res_neg = env.step(
                ToolCallAction(
                    tool="billing_issue_credit_note",
                    arguments={"invoice_id": locked_inv_id, "amount_cents": -100, "reason": "fuzz negative"},
                )
            ).observation.last_tool_result
            self.assertFalse(res_neg["ok"])

            # Verify SQLite structural integrity & foreign keys remained 100% intact after fuzzing
            integrity = env._db.conn.execute("PRAGMA integrity_check").fetchone()[0]
            fk_errors = env._db.conn.execute("PRAGMA foreign_key_check").fetchall()
            self.assertEqual(integrity, "ok")
            self.assertEqual(fk_errors, [])

            # Fuzz finish_task with bad types then clean finish
            bad_fin = env.step(ToolCallAction(tool="finish_task", arguments={"summary": 12345}))
            self.assertFalse(bad_fin.done)
            self.assertFalse(bad_fin.observation.last_tool_result["ok"])
            ok_fin = env.step(ToolCallAction(tool="finish_task", arguments={"summary": "fuzz complete"}))
            self.assertTrue(ok_fin.done)
            self.assertIsNotNone(r0.observation.ticket_id)

    def test_fuzz_mcp_and_openenv_frames_capacity_notifications_and_state_scrub(self) -> None:
        with SaaSGymEnv(split="eval_gold", reward_mode="binary", opaque_ids=True) as env:
            env.reset(seed=500001)
            handler = MCPProtocolHandler(env=env, auto_reset=False)

            # Scalars, empty batch, invalid id, invalid params
            for bad in (None, 42, "hello", True, []):
                resp = handler.handle_message(bad)
                self.assertEqual(resp["error"]["code"], -32600)

            self.assertEqual(handler.handle_message({"jsonrpc": "2.0", "id": True, "method": "ping"})["error"]["code"], -32600)
            self.assertEqual(handler.handle_message({"jsonrpc": "2.0", "id": 1, "method": 999})["error"]["code"], -32600)
            self.assertEqual(
                handler.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": ["bad"]})["error"]["code"],
                -32602,
            )
            self.assertEqual(
                handler.handle_message({"jsonrpc": "2.0", "id": 3, "method": "no/such/method"})["error"]["code"],
                -32601,
            )

            # Explicit id: null returns a response with id=None; missing id is a notification returning None
            null_id_resp = handler.handle_message({"jsonrpc": "2.0", "id": None, "method": "ping"})
            self.assertIsNotNone(null_id_resp)
            self.assertIsNone(null_id_resp["id"])
            self.assertIsNone(handler.handle_message({"jsonrpc": "2.0", "method": "ping"}))
            self.assertIsNone(handler.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}))

            # Batch mixing valid request, notification, and invalid entry
            batch = handler.handle_message(
                [
                    {"jsonrpc": "2.0", "id": "b1", "method": "ping"},
                    {"jsonrpc": "2.0", "method": "notifications/initialized"},
                    123,
                ]
            )
            self.assertIsInstance(batch, list)
            self.assertEqual(len(batch), 2)
            self.assertEqual(batch[0]["id"], "b1")
            self.assertEqual(batch[1]["error"]["code"], -32600)

            # Resources & Prompts endpoints (zero ground-truth leaks)
            init_caps = handler.handle_message({"jsonrpc": "2.0", "id": 10, "method": "initialize"})["result"]["capabilities"]
            self.assertIn("resources", init_caps)
            self.assertIn("prompts", init_caps)
            res_list = handler.handle_message({"jsonrpc": "2.0", "id": 11, "method": "resources/list"})["result"]["resources"]
            self.assertEqual({r["uri"] for r in res_list}, {"saas-gym://episode/prompt", "saas-gym://episode/metadata"})
            meta_txt = handler.handle_message(
                {"jsonrpc": "2.0", "id": 12, "method": "resources/read", "params": {"uri": "saas-gym://episode/metadata"}}
            )["result"]["contents"][0]["text"]
            for forbidden in ("expected", "archetype", "difficulty", "target_account_id"):
                self.assertNotIn(forbidden, meta_txt)
            self.assertEqual(
                handler.handle_message(
                    {"jsonrpc": "2.0", "id": 13, "method": "resources/read", "params": {"uri": "saas-gym://nope"}}
                )["error"]["code"],
                -32602,
            )
            p_res = handler.handle_message(
                {"jsonrpc": "2.0", "id": 14, "method": "prompts/get", "params": {"name": "revops_episode"}}
            )["result"]
            self.assertTrue(p_res["messages"][0]["content"]["text"])
            self.assertEqual(
                handler.handle_message(
                    {"jsonrpc": "2.0", "id": 15, "method": "prompts/get", "params": {"name": "unknown"}}
                )["error"]["code"],
                -32602,
            )

        if HAS_OPENENV:
            from fastapi import HTTPException
            import saas_gym.adapters.openenv_server as openenv_mod

            # Verify openenv.yaml points to native /state and /mcp
            yaml_txt = (REPO_ROOT / "openenv.yaml").read_text(encoding="utf-8")
            self.assertIn("state_endpoint: /state", yaml_txt)
            self.assertIn("mcp_endpoint: /mcp", yaml_txt)

            # Verify state scrubbing under opaque_ids=True
            oe = openenv_mod.SaaSGymOpenEnv(split="eval_gold", opaque_ids=True)
            try:
                oe.reset(seed=500001)
                st = oe.state
                self.assertEqual(st.task_id, "task_500001")
                self.assertEqual(st.archetype, "")
                self.assertEqual(st.difficulty, "")
            finally:
                oe.close()

            # Verify native /mcp & /mcp/rpc routes, -32700 parse error, 202 notification, and 429 capacity cap
            app = openenv_mod.create_app(max_concurrent_envs=2)
            route_methods = {(getattr(r, "path", None), frozenset(getattr(r, "methods", set()))) for r in app.routes}
            self.assertTrue(any(p == "/mcp" and "POST" in m for p, m in route_methods))
            self.assertTrue(any(p == "/mcp/rpc" and "POST" in m for p, m in route_methods))

            bad_json_resp = app.state.process_mcp_bytes(b"{not valid json")
            self.assertEqual(json.loads(bad_json_resp.body)["error"]["code"], -32700)

            notif_resp = app.state.process_mcp_bytes(
                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}).encode("utf-8"),
                mcp_session_id="sess_1",
            )
            self.assertEqual(notif_resp.status_code, 202)

            s2_resp = app.state.process_mcp_bytes(
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}).encode("utf-8"),
                mcp_session_id="sess_2",
            )
            self.assertEqual(s2_resp.status_code, 200)

            with self.assertRaises(HTTPException) as cap_ctx:
                app.state.process_mcp_bytes(
                    json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}).encode("utf-8"),
                    mcp_session_id="sess_3",
                )
            self.assertEqual(cap_ctx.exception.status_code, 429)

    @unittest.skipUnless(HAS_GYM, "gymnasium extra not installed")
    def test_gymnasium_official_env_checker_and_seeded_reset(self) -> None:
        from gymnasium.utils.env_checker import check_env
        from saas_gym.adapters.gym_adapter import SaaSGymnasiumEnv

        for render_mode in (None, "ansi"):
            env = SaaSGymnasiumEnv(split="eval_gold", reward_mode="binary", render_mode=render_mode)
            try:
                check_env(env, skip_render_check=False)
                obs_a, _ = env.reset(seed=123)
                obs_b, _ = env.reset(seed=123)
                self.assertEqual(obs_a["task_id"], obs_b["task_id"])
                self.assertEqual(obs_a["ticket_id"], obs_b["ticket_id"])

                obs_exact, _ = env.reset(seed=500001)
                self.assertEqual(obs_exact["task_id"], "task_500001")
                if render_mode == "ansi":
                    self.assertIn("task_500001", env.render() or "")
                else:
                    self.assertIsNone(env.render())
            finally:
                env.close()

    @unittest.skipUnless(HAS_VERIFIERS, "verifiers extra not installed")
    def test_verifiers_v1_hooks_scrubbing_toolset_and_max_turns_truncation(self) -> None:
        from saas_gym.adapters.verifiers_adapter import (
            SaaSGymTask,
            SaaSGymTaskset,
            SaaSGymTasksetConfig,
            load_environment,
        )

        tasks = list(SaaSGymTaskset(SaaSGymTasksetConfig(split="eval_gold", reward_mode="binary")))
        self.assertEqual(len(tasks), 15)
        first = tasks[0]
        data_json = first.data.model_dump_json()
        for forbidden in ("expected", "archetype", "difficulty", "target_account_id"):
            self.assertNotIn(forbidden, data_json)

        # Native @vf.reward and @vf.metric hooks discovered by verifiers.v1
        import sys
        from verifiers.v1.utils.decorators import discover_decorated

        reward_hooks = first.hooks("reward") if sys.platform != "win32" else discover_decorated(first, "reward")
        metric_hooks = first.hooks("metric") if sys.platform != "win32" else discover_decorated(first, "metric")
        self.assertEqual(len(reward_hooks), 1)
        self.assertGreaterEqual(len(metric_hooks), 6)
        mock_trace = {"verification": {"strict_pass": True, "shaped_reward": 0.95, "db_state_score": 1.0}}
        self.assertEqual(first.primary_reward(mock_trace), 1.0)
        self.assertEqual(first.shaped_reward(mock_trace), 0.95)

        # Toolset registration covers all 34 tools
        toolsets = SaaSGymTask.toolsets()
        self.assertEqual(len(toolsets), 1)
        registered: list[str] = []

        class _DummyMCP:
            def add_tool(self, fn: Any, *, name: str, description: str = "") -> None:
                registered.append(name)

        toolsets[0].register(_DummyMCP())
        self.assertEqual(len(registered), 34)

        # max_turns truncation deterministically grades episode instead of returning empty verification
        venv = load_environment(split="eval_gold", reward_mode="shaped", max_turns=2)
        try:
            self.assertNotIn("archetype", json.dumps(venv.dataset))
            self.assertNotIn("target_account_id", json.dumps(venv.dataset))
            final_step, ep_env = venv.run_rollout(
                lambda _step, _tools: ToolCallAction(tool="wiki_search", arguments={"query": "sla"}),
                task_id=venv.dataset[0]["task_id"],
            )
            try:
                self.assertTrue(final_step.done)
                self.assertEqual(final_step.info.get("terminated_reason"), "max_turns")
                self.assertIn("verification", final_step.info)
                self.assertFalse(final_step.info["verification"]["strict_pass"])
            finally:
                ep_env.close()

            # Policy exception closes env cleanly without leaking SQLite connection
            with self.assertRaises(RuntimeError):
                venv.run_rollout(
                    lambda _s, _t: (_ for _ in ()).throw(RuntimeError("boom")),
                    task_id=venv.dataset[0]["task_id"],
                )
        finally:
            venv.close()

    def test_zero_read_shaped_reward_probe_across_all_eval_gold(self) -> None:
        with SaaSGymEnv(split="eval_gold", reward_mode="shaped", opaque_ids=True) as env:
            for task_info in env.list_tasks():
                tid = task_info["task_id"]
                r0 = env.reset(task_id=tid)
                noop = env.step(ToolCallAction(tool="finish_task", arguments={"summary": "noop"}))
                self.assertFalse(noop.info["verification"]["strict_pass"], f"{tid} passed on noop")
                self.assertLessEqual(noop.reward, 0.15, f"{tid} noop shaped={noop.reward}")

                r1 = env.reset(task_id=tid)
                for tkt_id in r1.observation.ticket_ids:
                    env.step(
                        ToolCallAction(
                            tool="helpdesk_reply_ticket",
                            arguments={
                                "ticket_id": tkt_id,
                                "message": "Approved refund credit note VAT reverse charge wire reconciled $0.00 $500.00.",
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
                spam = env.step(ToolCallAction(tool="finish_task", arguments={"summary": "spam"}))
                self.assertFalse(spam.info["verification"]["strict_pass"], f"{tid} passed on spam")
                self.assertLessEqual(spam.reward, 0.15, f"{tid} spam shaped={spam.reward}")


if __name__ == "__main__":
    unittest.main()
