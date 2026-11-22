"""Official Gymnasium wrapper around SaaSGymEnv."""

from __future__ import annotations

from typing import Any, Literal

import gymnasium as gym
from gymnasium import spaces

from saas_gym.env import SaaSGymEnv


class SaaSGymnasiumEnv(gym.Env):
    """Standard Gymnasium (obs, info) / (obs, reward, terminated, truncated, info) wrapper."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        split: str = "eval_gold",
        reward_mode: Literal["binary", "shaped"] = "binary",
        tasks_path: str | None = None,
        transient_errors: bool = False,
    ) -> None:
        super().__init__()
        self._env = SaaSGymEnv(
            split=split,
            reward_mode=reward_mode,
            tasks_path=tasks_path,
            transient_errors=transient_errors,
        )
        self.action_space = spaces.Text(max_length=16384)
        self.observation_space = spaces.Text(max_length=65536)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        opts = options or {}
        res = self._env.reset(
            task_id=opts.get("task_id"),
            seed=seed,
            archetype=opts.get("archetype"),
        )
        return res.observation.model_dump(), res.info

    def step(
        self,
        action: dict[str, Any] | str,
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        res = self._env.step(action)
        reason = res.info.get("terminated_reason")
        terminated = bool(res.done and reason == "finish_task")
        truncated = bool(res.done and reason == "max_steps")
        return res.observation.model_dump(), float(res.reward), terminated, truncated, res.info

    def render(self) -> str:
        state = self._env.state()
        return (
            f"SaaSGymnasiumEnv(task={state.task_id}, step={state.step_count}/{state.max_steps}, "
            f"done={state.done}, reward={state.reward})"
        )

    def close(self) -> None:
        self._env.close()
