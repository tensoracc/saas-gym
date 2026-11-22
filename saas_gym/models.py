"""Canonical Pydantic v2 data models for the RevOps RL environment."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ToolCallAction(BaseModel):
    """Action submitted by an agent to execute a single environment tool call."""

    model_config = ConfigDict(extra="forbid")

    tool: str = Field(..., description="Exact name of the tool to invoke.")
    arguments: dict[str, Any] = Field(
        default_factory=dict,
        description="JSON-serializable keyword arguments for the tool.",
    )


class Observation(BaseModel):
    """Agent-visible observation returned after reset() and each step()."""

    model_config = ConfigDict(extra="ignore")

    episode_id: str
    task_id: str
    step_count: int
    max_steps: int
    ticket_id: str
    ticket_ids: list[str] = Field(default_factory=list)
    prompt: str
    last_tool: str | None = None
    last_tool_result: dict[str, Any] | None = None
    available_tools: list[str]
    done: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class EnvState(BaseModel):
    """Summary of the current episode execution state."""

    model_config = ConfigDict(extra="ignore")

    episode_id: str
    task_id: str
    archetype: str
    difficulty: Literal["easy", "medium", "hard"]
    split: str
    seed: int
    step_count: int
    max_steps: int
    done: bool
    terminated_reason: str | None = None
    reward: float = 0.0


class RubricBreakdown(BaseModel):
    """Deterministic multi-part rubric verification breakdown."""

    model_config = ConfigDict(extra="ignore")

    db_state_score: float
    policy_compliance_score: float
    workflow_ticket_score: float
    communication_accuracy_score: float
    strict_pass: bool
    shaped_reward: float
    checks_passed: list[str] = Field(default_factory=list)
    checks_failed: list[str] = Field(default_factory=list)
    critical_violations: list[str] = Field(default_factory=list)
    failure_categories: list[str] = Field(default_factory=list)


class StepResult(BaseModel):
    """Standard OpenEnv step/reset response payload."""

    model_config = ConfigDict(extra="ignore")

    observation: Observation
    reward: float = 0.0
    done: bool = False
    info: dict[str, Any] = Field(default_factory=dict)


class TaskSpec(BaseModel):
    """Complete serializable task specification for a single or multi-ticket episode."""

    model_config = ConfigDict(extra="ignore")

    task_id: str
    archetype: str
    difficulty: Literal["easy", "medium", "hard"]
    split: str
    seed: int
    max_steps: int
    prompt: str
    ticket_id: str
    ticket_ids: list[str] = Field(default_factory=list)
    target_account_id: str
    current_date: str
    initial_data: dict[str, list[dict[str, Any]]]
    stakeholder_rules: list[dict[str, Any]] = Field(default_factory=list)
    policy_overrides: dict[str, Any] = Field(default_factory=dict)
    expected: dict[str, Any]
