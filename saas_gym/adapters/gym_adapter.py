"""Official Gymnasium wrapper around SaaSGymEnv."""

from __future__ import annotations

import json
import string
from typing import Any, Literal

import gymnasium as gym
from gymnasium import spaces

from saas_gym.env import SaaSGymEnv
from saas_gym.models import Observation


class _UTF8Text(spaces.Text):
    """Gymnasium Text space that samples printable ASCII and accepts any UTF-8 string within length bounds."""

    def __init__(self, max_length: int, min_length: int = 0) -> None:
        super().__init__(max_length=max_length, min_length=min_length, charset=string.printable)

    def contains(self, x: Any) -> bool:
        return isinstance(x, str) and self.min_length <= len(x) <= self.max_length


class SaaSGymnasiumEnv(gym.Env):
    """Standard Gymnasium (obs, info) / (obs, reward, terminated, truncated, info) wrapper."""

    metadata = {"render_modes": ["ansi"], "render_fps": 4}

    def __init__(
        self,
        split: str = "eval_gold",
        reward_mode: Literal["binary", "shaped"] = "binary",
        tasks_path: str | None = None,
        transient_errors: bool = False,
        ambiguous_write_timeouts: bool = False,
        opaque_ids: bool = True,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render_mode={render_mode!r}; expected one of {self.metadata['render_modes']}.")
        self.render_mode = render_mode
        self._env = SaaSGymEnv(
            split=split,
            reward_mode=reward_mode,
            tasks_path=tasks_path,
            transient_errors=transient_errors,
            ambiguous_write_timeouts=ambiguous_write_timeouts,
            opaque_ids=opaque_ids,
        )
        self.action_space = _UTF8Text(max_length=16384, min_length=0)
        self.observation_space = spaces.Dict(
            {
                "episode_id": _UTF8Text(max_length=128),
                "task_id": _UTF8Text(max_length=256),
                "step_count": spaces.Discrete(10_000),
                "max_steps": spaces.Discrete(10_000),
                "ticket_id": _UTF8Text(max_length=128),
                "ticket_ids_json": _UTF8Text(max_length=4096),
                "prompt": _UTF8Text(max_length=65536),
                "last_tool": _UTF8Text(max_length=128),
                "last_tool_result_json": _UTF8Text(max_length=262144),
                "available_tools_json": _UTF8Text(max_length=8192),
                "done": spaces.Discrete(2),
                "metadata_json": _UTF8Text(max_length=4096),
            }
        )

    @staticmethod
    def _format_obs(obs: Observation) -> dict[str, Any]:
        return {
            "episode_id": obs.episode_id,
            "task_id": obs.task_id,
            "step_count": int(obs.step_count),
            "max_steps": int(obs.max_steps),
            "ticket_id": obs.ticket_id,
            "ticket_ids_json": json.dumps(obs.ticket_ids, ensure_ascii=False),
            "prompt": obs.prompt,
            "last_tool": obs.last_tool or "",
            "last_tool_result_json": (
                json.dumps(obs.last_tool_result, ensure_ascii=False)
                if obs.last_tool_result is not None
                else ""
            ),
            "available_tools_json": json.dumps(obs.available_tools, ensure_ascii=False),
            "done": int(bool(obs.done)),
            "metadata_json": json.dumps(obs.metadata, ensure_ascii=False),
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        super().reset(seed=seed)
        opts = options or {}
        task_id = opts.get("task_id")
        archetype = opts.get("archetype")
        task_seed: int | None = None

        if task_id is None and archetype is None and seed is not None:
            if seed in self._env._tasks_by_seed:
                task_seed = seed
            else:
                idx = int(self.np_random.integers(0, len(self._env._tasks)))
                task_id = self._env._tasks[idx].task_id

        res = self._env.reset(
            task_id=task_id,
            seed=task_seed,
            archetype=archetype,
        )
        return self._format_obs(res.observation), res.info

    def step(
        self,
        action: dict[str, Any] | str,
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        res = self._env.step(action)
        reason = res.info.get("terminated_reason")
        terminated = bool(res.done and reason == "finish_task")
        truncated = bool(res.done and reason == "max_steps")
        return self._format_obs(res.observation), float(res.reward), terminated, truncated, res.info

    def render(self) -> str | None:
        if self.render_mode != "ansi":
            return None
        state = self._env.state()
        tid = f"task_{state.seed}" if (self._env.opaque_ids or self._env.opaque_task_id) else state.task_id
        return (
            f"SaaSGymnasiumEnv(task={tid}, step={state.step_count}/{state.max_steps}, "
            f"done={state.done}, reward={state.reward})"
        )

    def close(self) -> None:
        self._env.close()
