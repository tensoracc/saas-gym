"""Official Prime Intellect `verifiers.v1` Taskset, Toolset, reward/metric hooks, and convenience runner."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from typing import Any, Callable, Literal

import verifiers.v1 as vf
from pydantic import Field

from saas_gym.env import SaaSGymEnv
from saas_gym.models import StepResult, ToolCallAction
from saas_gym.tools import get_mcp_tool_schemas, get_openai_tool_schemas, get_tool_names
from saas_gym.verifier import verify_episode

# verifiers.v1.Toolset imports POSIX fcntl on import; degrade gracefully on Windows while staying native on POSIX
try:
    _VF_TOOLSET_BASE: type = vf.Toolset
    _VF_TOOLSET_CONFIG_BASE: type = vf.ToolsetConfig
    _HAS_NATIVE_VF_TOOLSET = True
except (ImportError, ModuleNotFoundError):
    _VF_TOOLSET_BASE = object
    _VF_TOOLSET_CONFIG_BASE = object
    _HAS_NATIVE_VF_TOOLSET = False


class SaaSGymToolsetConfig(_VF_TOOLSET_CONFIG_BASE):  # type: ignore[misc,valid-type]
    """Configuration for the SaaS-Gym 34-tool RevOps MCP Toolset."""

    split: str = "eval_gold"
    reward_mode: Literal["binary", "shaped"] = "binary"
    tasks_path: str | None = None
    opaque_ids: bool = True


class SaaSGymToolset(_VF_TOOLSET_BASE):  # type: ignore[misc,valid-type]
    """Native verifiers.v1 Toolset registering all 34 SaaS-Gym tools onto an MCPServer."""

    def __init__(self, config: SaaSGymToolsetConfig | None = None) -> None:
        self.config = config or SaaSGymToolsetConfig()
        if _HAS_NATIVE_VF_TOOLSET:
            super().__init__(self.config)  # type: ignore[misc]

    def list_tools(self) -> list[dict[str, Any]]:
        return get_mcp_tool_schemas()

    def register(self, mcp: Any) -> None:
        """Register all 34 SaaS-Gym tools on a verifiers/FastMCP server instance."""
        for schema in get_mcp_tool_schemas():
            tool_name = schema["name"]
            desc = schema.get("description") or ""

            def _make_handler(name: str) -> Callable[..., Any]:
                def _tool_fn(state: Any = None, **kwargs: Any) -> str:
                    env: SaaSGymEnv | None = state.get("env") if isinstance(state, dict) else getattr(state, "env", None)
                    if env is None:
                        return json.dumps({"ok": False, "error": "No active SaaSGymEnv bound to rollout state."})
                    res = env.step(ToolCallAction(tool=name, arguments=kwargs))
                    return json.dumps(res.observation.last_tool_result or {}, ensure_ascii=False)

                _tool_fn.__name__ = name
                return _tool_fn

            handler = self._with_state(_make_handler(tool_name)) if hasattr(self, "_with_state") else _make_handler(tool_name)
            mcp.add_tool(handler, name=tool_name, description=desc)


class SaaSGymTaskData(vf.TaskData):
    """Frozen Prime Intellect verifiers.v1 TaskData for a single RevOps episode (ground-truth scrubbed)."""

    task_id: str
    split: str
    seed: int
    ticket_id: str
    ticket_ids: list[str] = Field(default_factory=list)
    current_date: str
    max_steps: int
    reward_mode: Literal["binary", "shaped"] = "binary"
    tasks_path: str | None = None
    opaque_ids: bool = True


class SaaSGymTasksetConfig(vf.TasksetConfig):
    """Configuration for loading SaaSGymTaskset via verifiers.v1 CLI or Python."""

    split: str = "eval_gold"
    reward_mode: Literal["binary", "shaped"] = "binary"
    tasks_path: str | None = None
    opaque_ids: bool = True


def _extract_verification(trace: Any) -> dict[str, Any]:
    if isinstance(trace, dict):
        if "verification" in trace and isinstance(trace["verification"], dict):
            return trace["verification"]
        if "strict_pass" in trace:
            return trace
    for attr in ("metadata", "info", "state"):
        obj = getattr(trace, attr, None)
        if isinstance(obj, dict) and isinstance(obj.get("verification"), dict):
            return obj["verification"]
    return {}


class SaaSGymTask(vf.Task[SaaSGymTaskData]):
    """Official verifiers.v1 Task with native @vf.reward / @vf.metric hooks and async SQLite validation."""

    @property
    def key(self) -> str:
        return self.data.task_id

    @classmethod
    def toolsets(cls, config: Any = None) -> list[Any]:
        ts_cfg = getattr(config, "toolset", None)
        return [SaaSGymToolset(ts_cfg if isinstance(ts_cfg, SaaSGymToolsetConfig) else SaaSGymToolsetConfig())]

    @vf.reward(weight=1.0)
    def primary_reward(self, trace: Any) -> float:
        ver = _extract_verification(trace)
        if not ver:
            return 0.0
        if self.data.reward_mode == "shaped":
            return float(ver.get("shaped_reward", 0.0))
        return 1.0 if ver.get("strict_pass") else 0.0

    @vf.metric
    def strict_pass(self, trace: Any) -> float:
        return 1.0 if _extract_verification(trace).get("strict_pass") else 0.0

    @vf.metric
    def shaped_reward(self, trace: Any) -> float:
        return float(_extract_verification(trace).get("shaped_reward", 0.0))

    @vf.metric
    def db_state_score(self, trace: Any) -> float:
        return float(_extract_verification(trace).get("db_state_score", 0.0))

    @vf.metric
    def policy_compliance_score(self, trace: Any) -> float:
        return float(_extract_verification(trace).get("policy_compliance_score", 0.0))

    @vf.metric
    def workflow_ticket_score(self, trace: Any) -> float:
        return float(_extract_verification(trace).get("workflow_ticket_score", 0.0))

    @vf.metric
    def communication_accuracy_score(self, trace: Any) -> float:
        return float(_extract_verification(trace).get("communication_accuracy_score", 0.0))

    def _validate_sync(self) -> bool:
        env = SaaSGymEnv(
            split=self.data.split,
            reward_mode="binary",
            tasks_path=self.data.tasks_path,
            opaque_ids=self.data.opaque_ids,
        )
        try:
            reset_res = env.reset(task_id=self.data.task_id)
            obs = reset_res.observation
            if not obs.prompt or len(obs.available_tools) != len(get_tool_names()):
                return False
            noop = env.step(ToolCallAction(tool="finish_task", arguments={"summary": "integrity_check"}))
            ver = noop.info.get("verification") or {}
            return bool(noop.done and noop.reward == 0.0 and ver.get("strict_pass") is False)
        finally:
            env.close()

    async def validate(self, runtime: Any = None) -> bool | None:
        """Model-free integrity check offloaded to a worker thread so SQLite never blocks the event loop."""
        return await asyncio.to_thread(self._validate_sync)


class SaaSGymTaskset(vf.Taskset[SaaSGymTask, SaaSGymTasksetConfig]):
    """Official Prime Intellect verifiers.v1 Taskset discovered via `vf.load_taskset`."""

    def load(self) -> Iterator[SaaSGymTask]:
        env = SaaSGymEnv(
            split=self.config.split,
            reward_mode=self.config.reward_mode,
            tasks_path=self.config.tasks_path,
            opaque_ids=self.config.opaque_ids,
        )
        try:
            for t in env._tasks:
                r = env.reset(task_id=t.task_id)
                yield SaaSGymTask(
                    SaaSGymTaskData(
                        id=t.task_id,
                        name=f"task_{t.seed}" if self.config.opaque_ids else t.task_id,
                        description=f"SaaS-Gym RevOps episode (seed={t.seed})",
                        prompt=r.observation.prompt,
                        task_id=t.task_id,
                        split=t.split,
                        seed=t.seed,
                        ticket_id=r.observation.ticket_id,
                        ticket_ids=list(r.observation.ticket_ids),
                        current_date=t.current_date,
                        max_steps=t.max_steps,
                        reward_mode=self.config.reward_mode,
                        tasks_path=self.config.tasks_path,
                        opaque_ids=self.config.opaque_ids,
                    ),
                    self.config.task,
                )
        finally:
            env.close()


def _grade_episode_sync(episode_env: SaaSGymEnv, final_step: StepResult | None, reward_mode: str) -> dict[str, float]:
    verification = (final_step.info.get("verification") if final_step else None) or episode_env._last_verification
    if not verification and episode_env._db is not None and episode_env._task is not None and episode_env._initial_snapshot is not None:
        rubric = verify_episode(
            episode_env._task,
            episode_env._db,
            episode_env._initial_snapshot,
            fired_rule_ids=set(episode_env._tools._fired_rule_ids) if episode_env._tools is not None else set(),
        )
        verification = rubric.model_dump()
        episode_env._last_verification = verification
    if not verification:
        return {
            "reward": 0.0,
            "strict_pass": 0.0,
            "db_state_score": 0.0,
            "policy_compliance_score": 0.0,
            "workflow_ticket_score": 0.0,
            "communication_accuracy_score": 0.0,
        }
    reward = (
        (1.0 if verification["strict_pass"] else 0.0)
        if reward_mode == "binary"
        else float(verification["shaped_reward"])
    )
    return {
        "reward": float(reward),
        "strict_pass": 1.0 if verification["strict_pass"] else 0.0,
        "db_state_score": float(verification["db_state_score"]),
        "policy_compliance_score": float(verification["policy_compliance_score"]),
        "workflow_ticket_score": float(verification["workflow_ticket_score"]),
        "communication_accuracy_score": float(verification["communication_accuracy_score"]),
    }


class VerifiersSaaSGymEnv:
    """Convenience runner bridging SaaSGymTaskset with direct rollout & rubric evaluation."""

    def __init__(
        self,
        split: str = "eval_gold",
        reward_mode: Literal["binary", "shaped"] = "binary",
        max_turns: int | None = None,
        tasks_path: str | None = None,
        opaque_ids: bool = True,
    ) -> None:
        self.split = split
        self.reward_mode: Literal["binary", "shaped"] = reward_mode
        self.max_turns = max_turns
        self.tasks_path = tasks_path
        self.opaque_ids = opaque_ids
        self.taskset = SaaSGymTaskset(
            SaaSGymTasksetConfig(
                split=split,
                reward_mode=reward_mode,
                tasks_path=tasks_path,
                opaque_ids=opaque_ids,
            )
        )
        self.tools = get_openai_tool_schemas()
        self.dataset: list[dict[str, Any]] = [
            {
                "task_id": task.data.task_id,
                "prompt": task.data.prompt,
                "info": {
                    "task_id": task.data.task_id,
                    "split": task.data.split,
                    "seed": task.data.seed,
                    "ticket_id": task.data.ticket_id,
                    "ticket_ids": task.data.ticket_ids,
                    "current_date": task.data.current_date,
                    "max_steps": self.max_turns or task.data.max_steps,
                },
            }
            for task in self.taskset
        ]

    def get_tools(self) -> list[dict[str, Any]]:
        return self.tools

    def new_episode_env(self) -> SaaSGymEnv:
        return SaaSGymEnv(
            split=self.split,
            reward_mode=self.reward_mode,
            tasks_path=self.tasks_path,
            opaque_ids=self.opaque_ids,
        )

    def run_rollout(
        self,
        policy_fn: Callable[[StepResult, list[dict[str, Any]]], ToolCallAction | dict[str, Any]],
        task_id: str | None = None,
        seed: int | None = None,
    ) -> tuple[StepResult, SaaSGymEnv]:
        """Run a multi-turn rollout with safe exception cleanup and deterministic max_turns truncation grading."""
        env = self.new_episode_env()
        try:
            step_res = env.reset(task_id=task_id, seed=seed)
            max_turns = self.max_turns or step_res.observation.max_steps
            for _ in range(max_turns):
                if step_res.done:
                    break
                action = policy_fn(step_res, self.tools)
                step_res = env.step(action)

            # Grade early max_turns truncation deterministically so rubric() never silently returns 0.0
            if not step_res.done and env._db is not None and env._task is not None and env._initial_snapshot is not None:
                rubric = verify_episode(
                    env._task,
                    env._db,
                    env._initial_snapshot,
                    fired_rule_ids=set(env._tools._fired_rule_ids) if env._tools is not None else set(),
                )
                ver_dict = rubric.model_dump()
                env._done = True
                env._terminated_reason = "max_turns"
                env._last_verification = ver_dict
                reward = (
                    (1.0 if rubric.strict_pass else 0.0)
                    if self.reward_mode == "binary"
                    else float(rubric.shaped_reward)
                )
                env._reward = reward
                info = dict(step_res.info)
                info.update(
                    {
                        "terminated_reason": "max_turns",
                        "verification": ver_dict,
                        "state_hash": env._db.state_hash(),
                    }
                )
                step_res = StepResult(
                    observation=step_res.observation.model_copy(update={"done": True}),
                    reward=reward,
                    done=True,
                    info=info,
                )
            return step_res, env
        except Exception:
            env.close()
            raise

    async def rubric(self, episode_env: SaaSGymEnv, final_step: StepResult | None = None) -> dict[str, float]:
        """Compute Prime-style scalar rubric metrics offloaded to a worker thread."""
        return await asyncio.to_thread(_grade_episode_sync, episode_env, final_step, self.reward_mode)

    def close(self) -> None:
        pass


def load_environment(
    split: str = "eval_gold",
    reward_mode: Literal["binary", "shaped"] = "binary",
    max_turns: int | None = None,
    tasks_path: str | None = None,
    opaque_ids: bool = True,
    **_: Any,
) -> VerifiersSaaSGymEnv:
    """Convenience entrypoint returning a VerifiersSaaSGymEnv backed by SaaSGymTaskset."""
    return VerifiersSaaSGymEnv(
        split=split,
        reward_mode=reward_mode,
        max_turns=max_turns,
        tasks_path=tasks_path,
        opaque_ids=opaque_ids,
    )


__all__ = [
    "SaaSGymTask",
    "SaaSGymTaskData",
    "SaaSGymTaskset",
    "SaaSGymTasksetConfig",
    "SaaSGymToolset",
    "SaaSGymToolsetConfig",
    "VerifiersSaaSGymEnv",
    "load_environment",
]
