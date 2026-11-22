"""Official OpenEnv (`openenv-core`) server, Environment subclass, and EnvClient."""

from __future__ import annotations

import argparse
import atexit
import threading
import time
import uuid
from typing import Any, Dict, Literal, Optional

import uvicorn
from fastapi import FastAPI, Header, Response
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
    """OpenEnv State tracking the current episode."""

    task_id: str = ""
    archetype: str = ""
    difficulty: str = "hard"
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
        split: str = "eval_gold",
        reward_mode: Literal["binary", "shaped"] = "binary",
        tasks_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        self._default_split = split
        self._default_reward_mode: Literal["binary", "shaped"] = reward_mode
        self._tasks_path = tasks_path
        self._env = SaaSGymEnv(split=split, reward_mode=reward_mode, tasks_path=tasks_path)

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
        return SaaSGymState(
            episode_id=st.episode_id,
            step_count=st.step_count,
            task_id=st.task_id,
            archetype=st.archetype,
            difficulty=st.difficulty,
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
                "Multi-system B2B SaaS Billing, RevOps & Support Escalation RLVR environment "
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


def create_app(max_concurrent_envs: int = 32) -> FastAPI:
    """Create an official OpenEnv FastAPI + WebSocket app with extra /tasks, /tools, and /mcp routes."""
    app = openenv_create_app(
        SaaSGymOpenEnv,
        SaaSGymAction,
        SaaSGymObservation,
        env_name="saas-gym",
        max_concurrent_envs=max_concurrent_envs,
    )

    @app.get("/tasks")
    def list_tasks(split: str = "eval_gold") -> dict[str, Any]:
        env = SaaSGymEnv(split=split)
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

    mcp_lock = threading.Lock()
    mcp_sessions: dict[str, dict[str, Any]] = {}
    mcp_session_ttl_s = 1800.0

    def _evict_mcp_sessions_locked(now: float) -> None:
        expired = [
            sid for sid, entry in mcp_sessions.items()
            if (now - entry["last_used"]) > mcp_session_ttl_s
        ]
        for sid in expired:
            entry = mcp_sessions.pop(sid, None)
            if entry is not None:
                entry["env"].close()
        while len(mcp_sessions) >= max_concurrent_envs:
            oldest_sid = min(mcp_sessions, key=lambda sid: mcp_sessions[sid]["last_used"])
            entry = mcp_sessions.pop(oldest_sid)
            entry["env"].close()

    @app.post("/mcp/rpc")
    def mcp_rpc(
        payload: dict[str, Any],
        response: Response,
        mcp_session_id: str | None = Header(default=None, alias="Mcp-Session-Id"),
        x_task_id: str | None = Header(default=None, alias="X-Task-Id"),
        x_split: str = Header(default="eval_gold", alias="X-Split"),
    ) -> dict[str, Any]:
        now = time.monotonic()
        with mcp_lock:
            entry = mcp_sessions.get(mcp_session_id) if mcp_session_id else None
            if entry is None:
                _evict_mcp_sessions_locked(now)
                sid = mcp_session_id or uuid.uuid4().hex
                env = SaaSGymEnv(split=x_split)
                env.reset(task_id=x_task_id)
                handler = MCPProtocolHandler(env=env, auto_reset=False)
                entry = {"env": env, "handler": handler, "last_used": now}
                mcp_sessions[sid] = entry
            else:
                sid = mcp_session_id  # type: ignore[assignment]
                entry["last_used"] = now
            resp = entry["handler"].handle_message(payload)
        response.headers["Mcp-Session-Id"] = sid
        return resp or {"jsonrpc": "2.0", "id": payload.get("id"), "result": {}}

    @app.delete("/mcp/rpc")
    def mcp_rpc_close(
        mcp_session_id: str | None = Header(default=None, alias="Mcp-Session-Id"),
    ) -> dict[str, Any]:
        closed = False
        if mcp_session_id:
            with mcp_lock:
                entry = mcp_sessions.pop(mcp_session_id, None)
                if entry is not None:
                    entry["env"].close()
                    closed = True
        return {"closed": closed, "session_id": mcp_session_id}

    def _close_mcp_sessions() -> None:
        with mcp_lock:
            for entry in mcp_sessions.values():
                entry["env"].close()
            mcp_sessions.clear()

    atexit.register(_close_mcp_sessions)

    return app


app = create_app()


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
    parser = argparse.ArgumentParser(description="Run official OpenEnv server for SaaS-Gym.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run("saas_gym.adapters.openenv_server:app", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
