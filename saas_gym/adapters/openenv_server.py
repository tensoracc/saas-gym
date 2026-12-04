"""Official OpenEnv (`openenv-core`) server, Environment subclass, and EnvClient."""

from __future__ import annotations

import argparse
import atexit
import json
import os
import threading
import time
import uuid
from typing import Any, Dict, Literal, Optional

import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from openenv.core.client_types import StepResult as OpenEnvStepResult
from openenv.core.env_client import EnvClient
from openenv.core.env_server import (
    Action,
    Environment,
    Observation,
    State,
    create_app as openenv_create_app,
)
from openenv.core.env_server.types import EnvironmentMetadata
from pydantic import Field

from saas_gym.adapters.mcp_server import MCPProtocolHandler
from saas_gym.env import SaaSGymEnv
from saas_gym.models import ToolCallAction
from saas_gym.tools import get_mcp_tool_schemas, get_openai_tool_schemas, get_tool_names


def _env_defaults() -> dict[str, Any]:
    """Read server defaults from SAAS_GYM_* environment variables."""
    split = os.getenv("SAAS_GYM_SPLIT", "eval_gold")
    reward_mode = os.getenv("SAAS_GYM_REWARD_MODE", "binary")
    if reward_mode not in ("binary", "shaped"):
        reward_mode = "binary"
    tasks_path = os.getenv("SAAS_GYM_TASKS_PATH") or None
    raw_max = os.getenv("SAAS_GYM_MAX_CONCURRENT_ENVS", "32")
    try:
        max_concurrent = max(1, int(raw_max))
    except ValueError:
        max_concurrent = 32
    opaque_raw = os.getenv("SAAS_GYM_OPAQUE_IDS", "1").strip().lower()
    opaque_ids = opaque_raw not in ("0", "false", "no", "off")
    return {
        "split": split,
        "reward_mode": reward_mode,
        "tasks_path": tasks_path,
        "max_concurrent_envs": max_concurrent,
        "opaque_ids": opaque_ids,
    }


class SaaSGymAction(Action):
    """OpenEnv Action executing one RevOps tool call."""

    tool: str = Field(..., description="Exact RevOps tool name to invoke.")
    arguments: Dict[str, Any] = Field(
        default_factory=dict,
        description="JSON arguments passed to the tool.",
    )


class SaaSGymObservation(Observation):
    """OpenEnv Observation returned by SaaSGymOpenEnv.reset() and step()."""

    episode_id: str = ""
    task_id: str = ""
    step_count: int = 0
    max_steps: int = 30
    ticket_id: str = ""
    ticket_ids: list[str] = Field(default_factory=list)
    prompt: str = ""
    last_tool: Optional[str] = None
    last_tool_result: Optional[Dict[str, Any]] = None
    available_tools: list[str] = Field(default_factory=get_tool_names)
    info: Dict[str, Any] = Field(default_factory=dict)


class SaaSGymState(State):
    """OpenEnv State tracking the current episode (ground-truth scrubbed under opaque_ids=True)."""

    task_id: str = ""
    archetype: str = ""
    difficulty: str = ""
    split: str = "eval_gold"
    seed: int = 0
    max_steps: int = 40
    done: bool = False
    terminated_reason: Optional[str] = None
    reward: float = 0.0


class SaaSGymOpenEnv(Environment[SaaSGymAction, SaaSGymObservation, SaaSGymState]):
    """Official openenv-core Environment implementation wrapping SaaSGymEnv."""

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(
        self,
        split: Optional[str] = None,
        reward_mode: Optional[Literal["binary", "shaped"]] = None,
        tasks_path: Optional[str] = None,
        opaque_ids: Optional[bool] = None,
    ) -> None:
        super().__init__()
        defaults = _env_defaults()
        self._default_split: str = split if split is not None else defaults["split"]
        self._default_reward_mode: Literal["binary", "shaped"] = (
            reward_mode if reward_mode is not None else defaults["reward_mode"]
        )
        self._tasks_path: Optional[str] = tasks_path if tasks_path is not None else defaults["tasks_path"]
        self._opaque_ids: bool = opaque_ids if opaque_ids is not None else defaults["opaque_ids"]
        self._env = SaaSGymEnv(
            split=self._default_split,
            reward_mode=self._default_reward_mode,
            tasks_path=self._tasks_path,
            opaque_ids=self._opaque_ids,
        )

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        **kwargs: Any,
    ) -> SaaSGymObservation:
        split = kwargs.get("split", self._default_split)
        reward_mode = kwargs.get("reward_mode", self._default_reward_mode)
        task_id = kwargs.get("task_id")
        archetype = kwargs.get("archetype")

        if split != self._env.split or reward_mode != self._env.reward_mode:
            self._env.close()
            self._env = SaaSGymEnv(
                split=split,
                reward_mode=reward_mode,
                tasks_path=self._tasks_path,
                opaque_ids=self._opaque_ids,
            )

        res = self._env.reset(
            task_id=task_id,
            seed=seed,
            archetype=archetype,
            episode_id=episode_id,
        )
        return self._to_observation(res)

    def step(
        self,
        action: SaaSGymAction,
        timeout_s: Optional[float] = None,
        **kwargs: Any,
    ) -> SaaSGymObservation:
        if self._env.current_task is None:
            self._env.reset()
        res = self._env.step(ToolCallAction(tool=action.tool, arguments=action.arguments))
        return self._to_observation(res)

    @property
    def state(self) -> SaaSGymState:
        if self._env.current_task is None:
            return SaaSGymState(episode_id=None, step_count=0)
        st = self._env.state()
        scrub = self._env.opaque_ids or self._env.opaque_task_id
        return SaaSGymState(
            episode_id=st.episode_id,
            step_count=st.step_count,
            task_id=f"task_{st.seed}" if scrub else st.task_id,
            archetype="" if scrub else st.archetype,
            difficulty="" if scrub else st.difficulty,
            split=st.split,
            seed=st.seed,
            max_steps=st.max_steps,
            done=st.done,
            terminated_reason=st.terminated_reason,
            reward=st.reward,
        )

    def get_metadata(self) -> EnvironmentMetadata:
        return EnvironmentMetadata(
            name="saas-gym",
            description=(
                "Enterprise B2B SaaS RevOps, Billing & Support Ops RL Environment "
                "with deterministic integer-cent SQLite verification."
            ),
            version="1.0.0",
            author="SaaS-Gym",
        )

    def close(self) -> None:
        self._env.close()

    @staticmethod
    def _to_observation(res: Any) -> SaaSGymObservation:
        obs = res.observation
        return SaaSGymObservation(
            done=res.done,
            reward=res.reward,
            metadata=obs.metadata,
            episode_id=obs.episode_id,
            task_id=obs.task_id,
            step_count=obs.step_count,
            max_steps=obs.max_steps,
            ticket_id=obs.ticket_id,
            ticket_ids=obs.ticket_ids,
            prompt=obs.prompt,
            last_tool=obs.last_tool,
            last_tool_result=obs.last_tool_result,
            available_tools=obs.available_tools,
            info=res.info,
        )


def create_app(
    max_concurrent_envs: Optional[int] = None,
    *,
    split: Optional[str] = None,
    reward_mode: Optional[Literal["binary", "shaped"]] = None,
    tasks_path: Optional[str] = None,
    opaque_ids: Optional[bool] = None,
) -> FastAPI:
    """Create an official OpenEnv FastAPI + WebSocket app with /tasks, /tools, and native /mcp routes."""
    defaults = _env_defaults()
    eff_max = max(1, max_concurrent_envs if max_concurrent_envs is not None else defaults["max_concurrent_envs"])
    eff_split = split if split is not None else defaults["split"]
    eff_reward: Literal["binary", "shaped"] = reward_mode if reward_mode is not None else defaults["reward_mode"]
    eff_tasks_path = tasks_path if tasks_path is not None else defaults["tasks_path"]
    eff_opaque = opaque_ids if opaque_ids is not None else defaults["opaque_ids"]

    class _ConfiguredSaaSGymOpenEnv(SaaSGymOpenEnv):
        SUPPORTS_CONCURRENT_SESSIONS: bool = True

        def __init__(self) -> None:
            super().__init__(
                split=eff_split,
                reward_mode=eff_reward,
                tasks_path=eff_tasks_path,
                opaque_ids=eff_opaque,
            )

    app = openenv_create_app(
        _ConfiguredSaaSGymOpenEnv,
        SaaSGymAction,
        SaaSGymObservation,
        env_name="saas-gym",
        max_concurrent_envs=eff_max,
    )

    # Replace openenv-core's default stateless POST /mcp route with our stateful MCPProtocolHandler
    app.router.routes = [
        r
        for r in app.router.routes
        if not (getattr(r, "path", None) == "/mcp" and "POST" in (getattr(r, "methods", None) or set()))
    ]

    @app.get("/tasks")
    def list_tasks(split: str = eff_split) -> dict[str, Any]:
        try:
            env = SaaSGymEnv(split=split, tasks_path=eff_tasks_path, opaque_ids=eff_opaque)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        try:
            tasks = env.list_tasks()
        finally:
            env.close()
        return {"split": split, "count": len(tasks), "tasks": tasks}

    @app.get("/tools")
    def list_tools() -> dict[str, Any]:
        return {
            "openai_tools": get_openai_tool_schemas(),
            "mcp_tools": get_mcp_tool_schemas(),
        }

    mcp_table_lock = threading.Lock()
    mcp_sessions: dict[str, dict[str, Any]] = {}
    mcp_session_ttl_s = 1800.0

    def _evict_expired_locked(now: float) -> None:
        expired = [
            sid for sid, entry in mcp_sessions.items()
            if (now - entry["last_used"]) > mcp_session_ttl_s
        ]
        for sid in expired:
            entry = mcp_sessions.pop(sid, None)
            if entry is not None:
                with entry["lock"]:
                    entry["env"].close()

    def _process_mcp_bytes(
        raw_body: bytes,
        *,
        mcp_session_id: str | None = None,
        x_task_id: str | None = None,
        x_split: str = eff_split,
    ) -> Response:
        try:
            payload = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            return JSONResponse(
                content=MCPProtocolHandler._error(None, -32700, f"Parse error: {exc}"),
                status_code=200,
            )

        now = time.monotonic()
        with mcp_table_lock:
            entry = mcp_sessions.get(mcp_session_id) if mcp_session_id else None
            if entry is None:
                _evict_expired_locked(now)
                if len(mcp_sessions) >= eff_max:
                    raise HTTPException(
                        status_code=429,
                        detail=f"Maximum concurrent MCP sessions ({eff_max}) reached.",
                    )
                sid = mcp_session_id or uuid.uuid4().hex
                try:
                    env = SaaSGymEnv(
                        split=x_split,
                        reward_mode=eff_reward,
                        tasks_path=eff_tasks_path,
                        opaque_ids=eff_opaque,
                    )
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
                except FileNotFoundError as exc:
                    raise HTTPException(status_code=404, detail=str(exc)) from exc
                try:
                    env.reset(task_id=x_task_id)
                except KeyError as exc:
                    env.close()
                    raise HTTPException(status_code=404, detail=str(exc)) from exc
                handler = MCPProtocolHandler(env=env, auto_reset=False)
                entry = {"env": env, "handler": handler, "lock": threading.Lock(), "last_used": now}
                mcp_sessions[sid] = entry
            else:
                sid = mcp_session_id  # type: ignore[assignment]
                entry["last_used"] = now

        with entry["lock"]:
            resp = entry["handler"].handle_message(payload)

        if resp is None:
            return Response(status_code=202, headers={"Mcp-Session-Id": sid})
        return JSONResponse(content=resp, status_code=200, headers={"Mcp-Session-Id": sid})

    async def _handle_mcp_post(
        request: Request,
        mcp_session_id: str | None = Header(default=None, alias="Mcp-Session-Id"),
        x_task_id: str | None = Header(default=None, alias="X-Task-Id"),
        x_split: str = Header(default=eff_split, alias="X-Split"),
    ) -> Response:
        return _process_mcp_bytes(
            await request.body(),
            mcp_session_id=mcp_session_id,
            x_task_id=x_task_id,
            x_split=x_split,
        )

    app.state.process_mcp_bytes = _process_mcp_bytes

    def _handle_mcp_delete(
        mcp_session_id: str | None = Header(default=None, alias="Mcp-Session-Id"),
    ) -> dict[str, Any]:
        closed = False
        entry: dict[str, Any] | None = None
        if mcp_session_id:
            with mcp_table_lock:
                entry = mcp_sessions.pop(mcp_session_id, None)
        if entry is not None:
            with entry["lock"]:
                entry["env"].close()
            closed = True
        return {"closed": closed, "session_id": mcp_session_id}

    app.add_api_route("/mcp", _handle_mcp_post, methods=["POST"])
    app.add_api_route("/mcp/rpc", _handle_mcp_post, methods=["POST"])
    app.add_api_route("/mcp", _handle_mcp_delete, methods=["DELETE"])
    app.add_api_route("/mcp/rpc", _handle_mcp_delete, methods=["DELETE"])

    def _close_mcp_sessions() -> None:
        with mcp_table_lock:
            entries = list(mcp_sessions.values())
            mcp_sessions.clear()
        for entry in entries:
            with entry["lock"]:
                entry["env"].close()

    atexit.register(_close_mcp_sessions)
    return app


_DEFAULT_APP: FastAPI | None = None


def __getattr__(name: str) -> Any:
    """Lazily instantiate default ASGI app only when explicitly accessed (e.g. by uvicorn)."""
    global _DEFAULT_APP
    if name == "app":
        if _DEFAULT_APP is None:
            _DEFAULT_APP = create_app()
        return _DEFAULT_APP
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class SaaSGymOpenEnvClient(EnvClient[SaaSGymAction, SaaSGymObservation, SaaSGymState]):
    """Official openenv-core WebSocket EnvClient (supports async with, .sync(), from_env, from_docker_image)."""

    def _step_payload(self, action: SaaSGymAction | dict[str, Any]) -> Dict[str, Any]:
        if isinstance(action, SaaSGymAction):
            return action.model_dump()
        return SaaSGymAction.model_validate(action).model_dump()

    def _parse_result(self, payload: Dict[str, Any]) -> OpenEnvStepResult[SaaSGymObservation]:
        obs_raw = payload.get("observation", payload)
        obs = SaaSGymObservation.model_validate(obs_raw)
        reward = payload.get("reward", obs.reward)
        done = bool(payload.get("done", obs.done))
        return OpenEnvStepResult(observation=obs, reward=reward, done=done)

    def _parse_state(self, payload: Dict[str, Any]) -> SaaSGymState:
        return SaaSGymState.model_validate(payload)


def main() -> None:
    defaults = _env_defaults()
    parser = argparse.ArgumentParser(description="Run official OpenEnv server for SaaS-Gym.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--split", default=defaults["split"])
    parser.add_argument("--reward-mode", default=defaults["reward_mode"], choices=["binary", "shaped"])
    parser.add_argument("--tasks-path", default=defaults["tasks_path"])
    parser.add_argument("--max-concurrent-envs", type=int, default=defaults["max_concurrent_envs"])
    parser.add_argument("--readable-ids", action="store_true", help="Disable opaque ID aliasing for local debugging.")
    args = parser.parse_args()
    app_instance = create_app(
        max_concurrent_envs=args.max_concurrent_envs,
        split=args.split,
        reward_mode=args.reward_mode,
        tasks_path=args.tasks_path,
        opaque_ids=not args.readable_ids,
    )
    uvicorn.run(app_instance, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
