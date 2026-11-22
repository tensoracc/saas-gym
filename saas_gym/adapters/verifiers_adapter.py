"""Official Prime Intellect `verifiers.v1` Taskset plugin + standalone convenience wrapper."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Callable, Literal

import verifiers.v1 as vf

from saas_gym.env import SaaSGymEnv
from saas_gym.models import StepResult, ToolCallAction
from saas_gym.tools import get_openai_tool_schemas, get_tool_names


class SaaSGymTaskData(vf.TaskData):
    """Frozen Prime Intellect verifiers.v1 TaskData for a single RevOps episode."""

    task_id: str
    archetype: str
    difficulty: Literal["easy", "medium", "hard"]
    split: str
    seed: int
    ticket_id: str
    target_account_id: str
    current_date: str
    max_steps: int
    reward_mode: Literal["binary", "shaped"] = "binary"
    tasks_path: str | None = None


class SaaSGymTasksetConfig(vf.TasksetConfig):
    """Configuration for loading SaaSGymTaskset via verifiers.v1 CLI or Python."""

    split: str = "eval_gold"
    reward_mode: Literal["binary", "shaped"] = "binary"
    tasks_path: str | None = None


class SaaSGymTask(vf.Task[SaaSGymTaskData]):
    """Official verifiers.v1 Task with model-free runtime integrity validation."""

    @property
    def key(self) -> str:
        return self.data.task_id

    async def validate(self, runtime: Any = None) -> bool | None:
        """Model-free integrity check used by `vf-validate`: verifies clean reset, tools, and zero No-Op score."""
        env = SaaSGymEnv(
            split=self.data.split,
            reward_mode="binary",
            tasks_path=self.data.tasks_path,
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


class SaaSGymTaskset(vf.Taskset[SaaSGymTask, SaaSGymTasksetConfig]):
    """Official Prime Intellect verifiers.v1 Taskset discovered via `vf.load_taskset`."""

    def load(self) -> Iterator[SaaSGymTask]:
        env = SaaSGymEnv(
            split=self.config.split,
            reward_mode=self.config.reward_mode,
            tasks_path=self.config.tasks_path,
        )
        try:
            for t in env._tasks:
                r = env.reset(task_id=t.task_id)
                active = env.current_task or t
                yield SaaSGymTask(
                    SaaSGymTaskData(
                        id=t.task_id,
                        name=t.task_id,
                        description=f"{t.archetype} ({t.difficulty})",
                        prompt=r.observation.prompt,
                        task_id=t.task_id,
                        archetype=t.archetype,
                        difficulty=t.difficulty,
                        split=t.split,
                        seed=t.seed,
                        ticket_id=r.observation.ticket_id,
                        target_account_id=active.target_account_id,
                        current_date=t.current_date,
                        max_steps=t.max_steps,
                        reward_mode=self.config.reward_mode,
                        tasks_path=self.config.tasks_path,
                    ),
                    self.config.task,
                )
        finally:
            env.close()


class VerifiersSaaSGymEnv:
    """Convenience runner bridging SaaSGymTaskset with direct rollout & rubric evaluation."""

    def __init__(
        self,
        split: str = "eval_gold",
        reward_mode: Literal["binary", "shaped"] = "binary",
        max_turns: int | None = None,
        tasks_path: str | None = None,
    ) -> None:
        self.split = split
        self.reward_mode: Literal["binary", "shaped"] = reward_mode
        self.max_turns = max_turns
        self.tasks_path = tasks_path
        self.taskset = SaaSGymTaskset(
            SaaSGymTasksetConfig(split=split, reward_mode=reward_mode, tasks_path=tasks_path)
        )
        self.tools = get_openai_tool_schemas()
        self.dataset: list[dict[str, Any]] = [
            {
                "task_id": task.data.task_id,
                "prompt": task.data.prompt,
                "info": {
                    "task_id": task.data.task_id,
                    "archetype": task.data.archetype,
                    "difficulty": task.data.difficulty,
                    "split": task.data.split,
                    "seed": task.data.seed,
                    "ticket_id": task.data.ticket_id,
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
        )

    def run_rollout(
        self,
        policy_fn: Callable[[StepResult, list[dict[str, Any]]], ToolCallAction | dict[str, Any]],
        task_id: str | None = None,
        seed: int | None = None,
    ) -> tuple[StepResult, SaaSGymEnv]:
        """Run a full multi-turn rollout with a caller-supplied policy callable."""
        env = self.new_episode_env()
        step_res = env.reset(task_id=task_id, seed=seed)
        max_turns = self.max_turns or step_res.observation.max_steps
        for _ in range(max_turns):
            if step_res.done:
                break
            action = policy_fn(step_res, self.tools)
            step_res = env.step(action)
        return step_res, env

    async def rubric(self, episode_env: SaaSGymEnv, final_step: StepResult | None = None) -> dict[str, float]:
        """Compute Prime-style scalar rubric metrics from a completed episode."""
        verification = (final_step.info.get("verification") if final_step else None) or episode_env._last_verification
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
            if self.reward_mode == "binary"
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

    def close(self) -> None:
        pass


def load_environment(
    split: str = "eval_gold",
    reward_mode: Literal["binary", "shaped"] = "binary",
    max_turns: int | None = None,
    tasks_path: str | None = None,
    **_: Any,
) -> VerifiersSaaSGymEnv:
    """Convenience entrypoint returning a VerifiersSaaSGymEnv backed by SaaSGymTaskset."""
    return VerifiersSaaSGymEnv(
        split=split,
        reward_mode=reward_mode,
        max_turns=max_turns,
        tasks_path=tasks_path,
    )


__all__ = [
    "SaaSGymTask",
    "SaaSGymTaskData",
    "SaaSGymTaskset",
    "SaaSGymTasksetConfig",
    "VerifiersSaaSGymEnv",
    "load_environment",
]
