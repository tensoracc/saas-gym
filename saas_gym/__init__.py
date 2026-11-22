"""SaaS-Gym package (lazy exports SaaSGymTaskset for verifiers.v1 without requiring optional extras)."""

from __future__ import annotations

from typing import Any

from saas_gym.env import SaaSGymEnv
from saas_gym.models import (
    EnvState,
    Observation,
    RubricBreakdown,
    StepResult,
    TaskSpec,
    ToolCallAction,
)

__all__ = [
    "EnvState",
    "Observation",
    "SaaSGymEnv",
    "SaaSGymTaskset",
    "RubricBreakdown",
    "StepResult",
    "TaskSpec",
    "ToolCallAction",
]

__version__ = "1.0.0"


def __getattr__(name: str) -> Any:
    if name == "SaaSGymTaskset":
        from saas_gym.adapters.verifiers_adapter import SaaSGymTaskset

        return SaaSGymTaskset
    raise AttributeError(f"module 'saas_gym' has no attribute {name!r}")
