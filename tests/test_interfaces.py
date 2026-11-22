"""Tests for MCP, Gymnasium, OpenEnv, and Prime Verifiers v1 adapters (optional extras gracefully skipped)."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import unittest

import saas_gym
from saas_gym.adapters.mcp_server import MCPProtocolHandler
from saas_gym.env import SaaSGymEnv
from saas_gym.models import ToolCallAction

HAS_OPENENV = importlib.util.find_spec("openenv") is not None and importlib.util.find_spec("fastapi") is not None
HAS_GYM = importlib.util.find_spec("gymnasium") is not None
HAS_VERIFIERS = importlib.util.find_spec("verifiers") is not None


class TestInterfaces(unittest.TestCase):
    def test_mcp_protocol_handler(self) -> None:
        env = SaaSGymEnv(split="eval_gold")
        env.reset()
        handler = MCPProtocolHandler(env=env, auto_reset=False)
        try:
            init_resp = handler.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            self.assertEqual(init_resp["result"]["serverInfo"]["name"], "saas-gym-mcp")
            self.assertIsNone(handler.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}))

            tools_resp = handler.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
            self.assertEqual(len(tools_resp["result"]["tools"]), 34)

            tkt_id = env.current_task.ticket_id
            call_resp = handler.handle_message(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "helpdesk_get_ticket", "arguments": {"ticket_id": tkt_id}},
                }
            )
            self.assertFalse(call_resp["result"]["isError"])
            payload = json.loads(call_resp["result"]["content"][0]["text"])
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["ticket"]["ticket_id"], tkt_id)
        finally:
            env.close()

    @unittest.skipUnless(HAS_GYM, "gymnasium extra not installed")
    def test_official_gymnasium_adapter_contract(self) -> None:
        import gymnasium
        from saas_gym.adapters.gym_adapter import SaaSGymnasiumEnv

        gym_env = SaaSGymnasiumEnv(split="eval_gold", reward_mode="binary")
        try:
            self.assertIsInstance(gym_env, gymnasium.Env)

            obs, info = gym_env.reset()
            self.assertIn("ticket_id", obs)
            self.assertIn("state_hash", info)

            _, reward, terminated, truncated, info2 = gym_env.step(
                {"tool": "finish_task", "arguments": {"summary": "early stop"}}
            )
            self.assertTrue(terminated)
            self.assertFalse(truncated)
            self.assertEqual(reward, 0.0)
            self.assertIn("verification", info2)

            obs3, _ = gym_env.reset()
            term = trunc = False
            for _ in range(obs3["max_steps"]):
                _, _, term, trunc, _ = gym_env.step({"tool": "wiki_search", "arguments": {"query": "sla"}})
            self.assertFalse(term)
            self.assertTrue(trunc)
        finally:
            gym_env.close()

    @unittest.skipUnless(HAS_OPENENV, "openenv extra not installed")
    def test_official_openenv_server_websocket_and_http(self) -> None:
        from fastapi.testclient import TestClient
        from openenv.core.env_client import EnvClient
        from openenv.core.env_server import Environment
        from saas_gym.adapters.openenv_server import (
            SaaSGymAction,
            SaaSGymOpenEnv,
            SaaSGymOpenEnvClient,
            create_app,
        )

        env_obj = SaaSGymOpenEnv()
        self.assertIsInstance(env_obj, Environment)
        self.assertTrue(SaaSGymOpenEnv.SUPPORTS_CONCURRENT_SESSIONS)
        env_obj.close()

        client_obj = SaaSGymOpenEnvClient(base_url="http://127.0.0.1:8000")
        self.assertIsInstance(client_obj, EnvClient)

        app = create_app()
        with TestClient(app) as client:
            self.assertEqual(client.get("/health").json()["status"], "healthy")
            schema_json = client.get("/schema").json()
            self.assertIn("action", schema_json)
            self.assertIn("observation", schema_json)
            self.assertEqual(client.get("/metadata").json()["name"], "saas-gym")

            tasks_data = client.get("/tasks?split=eval_gold").json()
            self.assertEqual(tasks_data["count"], 15)
            self.assertNotIn("expected", json.dumps(tasks_data))

            tools_data = client.get("/tools").json()
            self.assertEqual(len(tools_data["openai_tools"]), 34)
            self.assertEqual(len(tools_data["mcp_tools"]), 34)

            task_id = tasks_data["tasks"][0]["task_id"]
            tkt_id_mcp = tasks_data["tasks"][0]["ticket_id"]

            # Stateful MCP over HTTP: state must persist across consecutive requests via Mcp-Session-Id
            mcp_resp1 = client.post(
                "/mcp/rpc",
                headers={"X-Task-Id": task_id},
                json={
                    "jsonrpc": "2.0",
                    "id": 99,
                    "method": "tools/call",
                    "params": {
                        "name": "helpdesk_reply_ticket",
                        "arguments": {
                            "ticket_id": tkt_id_mcp,
                            "message": "MCP stateful persistence check marker.",
                            "is_internal": True,
                        },
                    },
                },
            )
            self.assertEqual(mcp_resp1.status_code, 200)
            self.assertFalse(mcp_resp1.json()["result"]["isError"])
            mcp_session_id = mcp_resp1.headers.get("Mcp-Session-Id")
            self.assertTrue(mcp_session_id)

            mcp_resp2 = client.post(
                "/mcp/rpc",
                headers={"Mcp-Session-Id": mcp_session_id},
                json={
                    "jsonrpc": "2.0",
                    "id": 100,
                    "method": "tools/call",
                    "params": {"name": "helpdesk_get_ticket", "arguments": {"ticket_id": tkt_id_mcp}},
                },
            )
            self.assertEqual(mcp_resp2.status_code, 200)
            self.assertFalse(mcp_resp2.json()["result"]["isError"])
            tkt_payload = json.loads(mcp_resp2.json()["result"]["content"][0]["text"])
            self.assertTrue(
                any("MCP stateful persistence check marker." in m["body"] for m in tkt_payload["messages"]),
                "Expected internal note written in MCP call #1 to persist into MCP call #2",
            )

            mcp_close = client.delete("/mcp/rpc", headers={"Mcp-Session-Id": mcp_session_id})
            self.assertEqual(mcp_close.status_code, 200)
            self.assertTrue(mcp_close.json()["closed"])

            with client.websocket_connect("/ws") as ws:
                ws.send_json({"type": "reset", "data": {"split": "eval_gold", "task_id": task_id, "reward_mode": "binary"}})
                reset_msg = ws.receive_json()
                self.assertEqual(reset_msg["type"], "observation")
                self.assertEqual(reset_msg["data"]["observation"]["task_id"], f"task_{tasks_data['tasks'][0]['seed']}")

                tkt_id = reset_msg["data"]["observation"]["ticket_id"]
                ws.send_json(
                    {
                        "type": "step",
                        "data": SaaSGymAction(tool="helpdesk_get_ticket", arguments={"ticket_id": tkt_id}).model_dump(),
                    }
                )
                step_msg = ws.receive_json()
                self.assertFalse(step_msg["data"]["done"])

                ws.send_json(
                    {
                        "type": "step",
                        "data": SaaSGymAction(tool="finish_task", arguments={"summary": "ws test"}).model_dump(),
                    }
                )
                done_msg = ws.receive_json()
                self.assertTrue(done_msg["data"]["done"])
                self.assertEqual(done_msg["data"]["reward"], 0.0)

    @unittest.skipUnless(HAS_VERIFIERS, "verifiers extra not installed")
    def test_official_verifiers_v1_taskset_discovery_and_rubric(self) -> None:
        import verifiers.v1 as vf
        from saas_gym.adapters.verifiers_adapter import (
            SaaSGymTask,
            SaaSGymTaskset,
            SaaSGymTasksetConfig,
            load_environment,
        )

        exported_tasksets = [
            obj
            for name in saas_gym.__all__
            if isinstance(obj := getattr(saas_gym, name, None), type)
            and issubclass(obj, vf.Taskset)
            and obj is not vf.Taskset
        ]
        self.assertEqual(exported_tasksets, [SaaSGymTaskset])
        if sys.platform != "win32":
            from verifiers.v1.utils.loaders import taskset_class

            self.assertIs(taskset_class("saas_gym"), SaaSGymTaskset)

        taskset = SaaSGymTaskset(SaaSGymTasksetConfig(split="eval_gold", reward_mode="binary"))
        tasks = list(taskset)
        self.assertEqual(len(tasks), 15)
        self.assertIsInstance(tasks[0], SaaSGymTask)
        self.assertNotIn("expected", tasks[0].data.model_dump_json())
        self.assertTrue(asyncio.run(tasks[0].validate()))

        venv = load_environment(split="eval_gold", reward_mode="binary")
        try:
            self.assertEqual(len(venv.dataset), 15)
            self.assertEqual(len(venv.get_tools()), 34)
            self.assertNotIn("expected", json.dumps(venv.dataset))

            final_step, ep_env = venv.run_rollout(
                lambda _step, _tools: ToolCallAction(tool="finish_task", arguments={"summary": "noop"}),
                task_id=venv.dataset[0]["task_id"],
            )
            scores = asyncio.run(venv.rubric(ep_env, final_step))
            ep_env.close()
            self.assertEqual(scores["reward"], 0.0)
            self.assertEqual(scores["strict_pass"], 0.0)
        finally:
            venv.close()


if __name__ == "__main__":
    unittest.main()
