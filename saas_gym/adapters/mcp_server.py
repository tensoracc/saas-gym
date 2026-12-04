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
    """Crash-proof JSON-RPC 2.0 MCP message dispatcher over a SaaSGymEnv session."""

    PROTOCOL_VERSION = "2024-11-05"

    def __init__(self, env: SaaSGymEnv | None = None, auto_reset: bool = True) -> None:
        self.env = env or SaaSGymEnv()
        if auto_reset and self.env.current_task is None:
            self.env.reset()

    def handle_message(self, request: Any) -> dict[str, Any] | list[dict[str, Any]] | None:
        """Process a JSON-RPC 2.0 message or batch and return response(s), or None for notifications."""
        if isinstance(request, list):
            if not request:
                return self._error(None, -32600, "Invalid Request: empty JSON-RPC batch.")
            responses = [resp for item in request if (resp := self._handle_single(item)) is not None]
            return responses or None
        return self._handle_single(request)

    def _handle_single(self, request: Any) -> dict[str, Any] | None:
        if not isinstance(request, dict):
            return self._error(None, -32600, "Invalid Request: expected a JSON object.")

        has_id = "id" in request
        req_id = request.get("id")
        if has_id and req_id is not None and (isinstance(req_id, bool) or not isinstance(req_id, (str, int))):
            return self._error(None, -32600, "Invalid Request: 'id' must be string, integer, or null.")

        method = request.get("method")
        if not isinstance(method, str) or not method:
            return self._error(req_id if has_id else None, -32600, "Invalid Request: missing or invalid method.")

        raw_params = request.get("params")
        if raw_params is not None and not isinstance(raw_params, dict):
            return None if not has_id else self._error(req_id, -32602, "Invalid params: expected JSON object.")
        params: dict[str, Any] = raw_params or {}

        if method == "notifications/initialized" or method.startswith("notifications/"):
            return None

        try:
            resp = self._dispatch(method, params, req_id, has_id)
        except Exception as exc:
            return None if not has_id else self._error(req_id, -32603, f"Internal error: {exc}")
        return resp if has_id else None

    def _dispatch(self, method: str, params: dict[str, Any], req_id: Any, has_id: bool) -> dict[str, Any] | None:
        if method == "initialize":
            return self._result(
                req_id,
                {
                    "protocolVersion": self.PROTOCOL_VERSION,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                        "prompts": {"listChanged": False},
                    },
                    "serverInfo": {"name": "saas-gym-mcp", "version": "1.0.0"},
                },
            )

        if method == "ping":
            return self._result(req_id, {})

        if method == "tools/list":
            return self._result(req_id, {"tools": get_mcp_tool_schemas()})

        if method == "tools/call":
            tool_name = params.get("name")
            arguments = params.get("arguments")
            if arguments is None:
                arguments = {}
            if not isinstance(tool_name, str) or not tool_name or not isinstance(arguments, dict):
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

        if method == "resources/list":
            return self._result(
                req_id,
                {
                    "resources": [
                        {
                            "uri": "saas-gym://episode/prompt",
                            "name": "Episode Prompt",
                            "description": "Active RevOps task prompt for the current episode.",
                            "mimeType": "text/plain",
                        },
                        {
                            "uri": "saas-gym://episode/metadata",
                            "name": "Episode Metadata",
                            "description": "Non-spoiler metadata for the current episode (ticket IDs, date, max steps).",
                            "mimeType": "application/json",
                        },
                    ]
                },
            )

        if method == "resources/read":
            uri = params.get("uri")
            if not isinstance(uri, str) or not uri:
                return self._error(req_id, -32602, "Invalid params for resources/read: missing 'uri'.")
            task = self.env.current_task
            if task is None:
                return self._error(req_id, -32603, "No active episode loaded.")
            if uri == "saas-gym://episode/prompt":
                return self._result(
                    req_id,
                    {"contents": [{"uri": uri, "mimeType": "text/plain", "text": task.prompt}]},
                )
            if uri == "saas-gym://episode/metadata":
                meta = {
                    "episode_id": self.env._episode_id,
                    "task_id": f"task_{task.seed}" if (self.env.opaque_task_id or self.env.opaque_ids) else task.task_id,
                    "ticket_id": task.ticket_id,
                    "ticket_ids": task.ticket_ids or [task.ticket_id],
                    "current_date": task.current_date,
                    "max_steps": task.max_steps,
                    "is_multi_ticket": len(task.ticket_ids) > 1,
                }
                return self._result(
                    req_id,
                    {
                        "contents": [
                            {
                                "uri": uri,
                                "mimeType": "application/json",
                                "text": json.dumps(meta, ensure_ascii=False),
                            }
                        ]
                    },
                )
            return self._error(req_id, -32602, f"Unknown resource URI: {uri}")

        if method == "prompts/list":
            return self._result(
                req_id,
                {
                    "prompts": [
                        {
                            "name": "revops_episode",
                            "description": "Active SaaS-Gym RevOps task prompt for the current episode.",
                            "arguments": [],
                        }
                    ]
                },
            )

        if method == "prompts/get":
            name = params.get("name")
            if name != "revops_episode":
                return self._error(req_id, -32602, f"Unknown prompt: {name!r}")
            task = self.env.current_task
            if task is None:
                return self._error(req_id, -32603, "No active episode loaded.")
            return self._result(
                req_id,
                {
                    "description": "Active SaaS-Gym RevOps task prompt.",
                    "messages": [
                        {
                            "role": "user",
                            "content": {"type": "text", "text": task.prompt},
                        }
                    ],
                },
            )

        if not has_id:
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
    tasks_path: str | None = None,
) -> None:
    """Run blocking line-delimited JSON-RPC 2.0 MCP server on stdin/stdout."""
    env = SaaSGymEnv(split=split, reward_mode=reward_mode, tasks_path=tasks_path)  # type: ignore[arg-type]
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
    parser.add_argument("--tasks-path", default=None, help="Optional path to a custom JSONL task pack.")
    parser.add_argument("--task-id", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--reward-mode", default="binary", choices=["binary", "shaped"])
    args = parser.parse_args()
    run_stdio_server(
        split=args.split,
        task_id=args.task_id,
        seed=args.seed,
        reward_mode=args.reward_mode,
        tasks_path=args.tasks_path,
    )


if __name__ == "__main__":
    main()
