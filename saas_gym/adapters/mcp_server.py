"""Pure-Python MCP (Model Context Protocol) JSON-RPC 2.0 server and protocol handler."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from saas_gym.env import SaaSGymEnv
from saas_gym.models import ToolCallAction
from saas_gym.tools import get_mcp_tool_schemas


class MCPProtocolHandler:
    """Stateless-capable JSON-RPC 2.0 MCP message dispatcher over a SaaSGymEnv session."""

    PROTOCOL_VERSION = "2024-11-05"

    def __init__(self, env: SaaSGymEnv | None = None, auto_reset: bool = True) -> None:
        self.env = env or SaaSGymEnv()
        if auto_reset and self.env.current_task is None:
            self.env.reset()

    def handle_message(self, request: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 request dict and return response dict (or None for notifications)."""
        req_id = request.get("id")
        method = request.get("method")
        params = request.get("params") or {}

        if not isinstance(method, str):
            return self._error(req_id, -32600, "Invalid Request: missing method.")

        if method == "notifications/initialized":
            return None

        if method == "initialize":
            return self._result(
                req_id,
                {
                    "protocolVersion": self.PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "saas-gym-mcp", "version": "1.0.0"},
                },
            )

        if method == "ping":
            return self._result(req_id, {})

        if method == "tools/list":
            return self._result(req_id, {"tools": get_mcp_tool_schemas()})

        if method == "tools/call":
            tool_name = params.get("name")
            arguments = params.get("arguments") or {}
            if not isinstance(tool_name, str) or not isinstance(arguments, dict):
                return self._error(req_id, -32602, "Invalid params for tools/call.")

            step_res = self.env.step(ToolCallAction(tool=tool_name, arguments=arguments))
            tool_payload = step_res.observation.last_tool_result or {}
            is_error = not bool(tool_payload.get("ok", True))
            return self._result(
                req_id,
                {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(tool_payload, ensure_ascii=False),
                        }
                    ],
                    "isError": is_error,
                    "_meta": {
                        "episode_id": step_res.observation.episode_id,
                        "step_count": step_res.observation.step_count,
                        "done": step_res.done,
                        "reward": step_res.reward,
                        "info": step_res.info,
                    },
                },
            )

        if req_id is None:
            return None
        return self._error(req_id, -32601, f"Method not found: {method}")

    @staticmethod
    def _result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _error(req_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def run_stdio_server(
    split: str = "eval_gold",
    task_id: str | None = None,
    seed: int | None = None,
    reward_mode: str = "binary",
) -> None:
    """Run blocking line-delimited JSON-RPC 2.0 MCP server on stdin/stdout."""
    env = SaaSGymEnv(split=split, reward_mode=reward_mode)  # type: ignore[arg-type]
    env.reset(task_id=task_id, seed=seed)
    handler = MCPProtocolHandler(env=env, auto_reset=False)

    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError as exc:
                resp = MCPProtocolHandler._error(None, -32700, f"Parse error: {exc}")
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
                continue

            resp = handler.handle_message(req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SaaS-Gym MCP stdio server.")
    parser.add_argument("--split", default="eval_gold")
    parser.add_argument("--task-id", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--reward-mode", default="binary", choices=["binary", "shaped"])
    args = parser.parse_args()
    run_stdio_server(
        split=args.split,
        task_id=args.task_id,
        seed=args.seed,
        reward_mode=args.reward_mode,
    )


if __name__ == "__main__":
    main()
