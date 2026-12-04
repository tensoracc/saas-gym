"""Core SaaSGymEnv execution engine managing isolated episodes and deterministic rewards."""

from __future__ import annotations

import hashlib
import importlib.resources as importlib_resources
import json
import re
from pathlib import Path
from typing import Any, Literal

from saas_gym.aliasing import alias_single_id, apply_bijection_to_db_and_task
from saas_gym.db import WorldDB
from saas_gym.models import EnvState, Observation, StepResult, TaskSpec, ToolCallAction
from saas_gym.tools import TOOL_SPEC_MAP, ToolRegistry, get_mcp_tool_schemas, get_openai_tool_schemas, get_tool_names
from saas_gym.verifier import verify_episode
from saas_gym.world_base import clone_or_build_episode_template

REPO_ROOT = Path(__file__).resolve().parent.parent
SPLIT_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def resolve_split_path(split: str) -> Path:
    """Safely resolve a split name to a local `data/` or wheel-packaged `saas_gym/data/` JSONL file."""
    if not isinstance(split, str) or not SPLIT_NAME_RE.fullmatch(split):
        raise ValueError(
            f"Invalid split name '{split}'. Split names may only contain letters, digits, underscores, and hyphens."
        )

    data_dir = (REPO_ROOT / "data").resolve()
    repo_candidate = (data_dir / f"{split}.jsonl").resolve()
    if not repo_candidate.is_relative_to(data_dir):
        raise ValueError(f"Invalid split path traversal rejected for split '{split}'.")
    if repo_candidate.exists():
        return repo_candidate

    try:
        pkg_data_dir = Path(str(importlib_resources.files("saas_gym").joinpath("data"))).resolve()
        pkg_candidate = (pkg_data_dir / f"{split}.jsonl").resolve()
        if pkg_candidate.is_relative_to(pkg_data_dir) and pkg_candidate.exists():
            return pkg_candidate
    except Exception:
        pass

    raise FileNotFoundError(
        f"Task split file not found: {repo_candidate}. "
        f"Pass `tasks_path='/path/to/tasks.jsonl'` or place `{split}.jsonl` under `data/`."
    )


def load_tasks_jsonl(path: Path) -> list[TaskSpec]:
    """Load TaskSpec records from a UTF-8 JSONL file."""
    tasks: list[TaskSpec] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                tasks.append(TaskSpec.model_validate_json(line))
    return tasks


class SaaSGymEnv:
    """Enterprise B2B SaaS RevOps, Billing & Support Ops RL Environment."""

    def __init__(
        self,
        split: str = "eval_gold",
        reward_mode: Literal["binary", "shaped"] = "binary",
        tasks_path: str | Path | None = None,
        transient_errors: bool = False,
        ambiguous_write_timeouts: bool = False,
        opaque_task_id: bool = True,
        opaque_ids: bool = True,
    ) -> None:
        self.split = split
        self.reward_mode: Literal["binary", "shaped"] = reward_mode
        self.transient_errors: bool = bool(transient_errors)
        self.ambiguous_write_timeouts: bool = bool(ambiguous_write_timeouts)
        self.opaque_task_id: bool = bool(opaque_task_id)
        self.opaque_ids: bool = bool(opaque_ids)

        if tasks_path is not None:
            resolved_path = Path(tasks_path)
            if not resolved_path.exists():
                raise FileNotFoundError(
                    f"Task split file not found: {resolved_path}. "
                    f"Pass a valid `tasks_path='/path/to/tasks.jsonl'`."
                )
        else:
            resolved_path = resolve_split_path(split)

        self._tasks: list[TaskSpec] = load_tasks_jsonl(resolved_path)
        if not self._tasks:
            raise ValueError(f"No tasks found in {resolved_path}.")

        self._tasks_by_id: dict[str, TaskSpec] = {t.task_id: t for t in self._tasks}
        self._tasks_by_seed: dict[int, TaskSpec] = {t.seed: t for t in self._tasks}

        self._db: WorldDB | None = None
        self._tools: ToolRegistry | None = None
        self._task: TaskSpec | None = None
        self._initial_snapshot: dict[str, list[dict[str, Any]]] | None = None
        self._episode_id: str = ""
        self._step_count: int = 0
        self._done: bool = False
        self._terminated_reason: str | None = None
        self._reward: float = 0.0
        self._last_verification: dict[str, Any] | None = None
        self._cached_canonical_hash: str = ""

    @property
    def current_task(self) -> TaskSpec | None:
        return self._task

    def list_tasks(self) -> list[dict[str, Any]]:
        """Return public non-ground-truth task metadata."""
        out: list[dict[str, Any]] = []
        for t in self._tasks:
            raw_tkts = t.ticket_ids or [t.ticket_id]
            if self.opaque_ids:
                tkt_id = alias_single_id(t.ticket_id, "tkt", t.seed)
                tkt_ids = [alias_single_id(x, "tkt", t.seed) for x in raw_tkts]
                acc_id = alias_single_id(t.target_account_id, "acc", t.seed)
            else:
                tkt_id = t.ticket_id
                tkt_ids = raw_tkts
                acc_id = t.target_account_id
            out.append(
                {
                    "task_id": t.task_id,
                    "archetype": t.archetype,
                    "difficulty": t.difficulty,
                    "split": t.split,
                    "seed": t.seed,
                    "ticket_id": tkt_id,
                    "ticket_ids": tkt_ids,
                    "target_account_id": acc_id,
                    "current_date": t.current_date,
                    "max_steps": t.max_steps,
                    "is_multi_ticket": len(raw_tkts) > 1,
                    "is_interactive": bool(t.stakeholder_rules),
                }
            )
        return out

    def get_openai_tools(self) -> list[dict[str, Any]]:
        return get_openai_tool_schemas()

    def get_mcp_tools(self) -> list[dict[str, Any]]:
        return get_mcp_tool_schemas()

    def db_state_hash(self) -> str:
        if self._db is None:
            raise RuntimeError("Environment has not been reset.")
        return self._db.state_hash()

    def reset(
        self,
        task_id: str | None = None,
        seed: int | None = None,
        archetype: str | None = None,
        episode_id: str | None = None,
    ) -> StepResult:
        """Initialize or reset the environment to a clean isolated episode."""
        task: TaskSpec
        if task_id is not None:
            if task_id not in self._tasks_by_id:
                raise KeyError(f"Task '{task_id}' not found in split '{self.split}'.")
            task = self._tasks_by_id[task_id]
        elif seed is not None:
            if seed not in self._tasks_by_seed:
                raise KeyError(f"Seed '{seed}' not found in split '{self.split}'.")
            task = self._tasks_by_seed[seed]
        elif archetype is not None:
            matching = [t for t in self._tasks if t.archetype == archetype]
            if not matching:
                raise KeyError(f"Archetype '{archetype}' not found in split '{self.split}'.")
            task = matching[0]
        else:
            task = self._tasks[0]

        new_db = WorldDB(init_schema=False)
        task_fp = hashlib.sha256(task.model_dump_json().encode("utf-8")).hexdigest()[:24]
        ep_cache_key = f"{task_fp}:{int(self.opaque_ids)}"

        def _build_episode_template() -> tuple[Any, dict[str, Any]]:
            tpl_db = WorldDB(init_schema=False)
            try:
                tpl_db.load_initial_data(
                    task.initial_data,
                    base_anchor_date=task.current_date,
                    policy_overrides=task.policy_overrides or None,
                    world_seed=task.seed,
                )
                built_task = task
                id_map: dict[str, str] = {}
                if self.opaque_ids:
                    built_task, id_map = apply_bijection_to_db_and_task(
                        tpl_db,
                        task,
                        seed=task.seed,
                    )
                tpl_snap = tpl_db.snapshot(include_audit=False)
                meta = {
                    "task_json": built_task.model_dump_json(),
                    "id_alias_map": id_map,
                    "state_hash": tpl_db.state_hash(snapshot=tpl_snap),
                    "canonical_state_hash": tpl_db.canonical_state_hash(),
                    "initial_snapshot": tpl_snap,
                }
            except Exception:
                tpl_db.close()
                raise
            # Transfer sqlite connection ownership cleanly to the shared template pool
            tpl_db._finalizer.detach()
            return tpl_db.conn, meta

        try:
            ep_meta = clone_or_build_episode_template(
                ep_cache_key,
                new_db.conn,
                _build_episode_template,
            )
            active_task = TaskSpec.model_validate_json(ep_meta["task_json"])
        except Exception:
            new_db.close()
            raise

        if self._db is not None:
            self._db.close()
        self._db = new_db
        self._id_alias_map: dict[str, str] = dict(ep_meta["id_alias_map"])

        self._initial_snapshot = ep_meta["initial_snapshot"]
        self._tools = ToolRegistry(
            self._db,
            current_date=active_task.current_date,
            stakeholder_rules=active_task.stakeholder_rules,
            transient_errors=self.transient_errors,
            ambiguous_write_timeouts=self.ambiguous_write_timeouts,
            policy_overrides=active_task.policy_overrides or None,
            fault_seed=active_task.seed,
            opaque_ids=self.opaque_ids,
        )
        self._task = active_task
        if episode_id is not None:
            self._episode_id = episode_id
        elif self.opaque_task_id or self.opaque_ids:
            self._episode_id = f"ep_{hashlib.sha256(f'ep:{active_task.seed}'.encode()).hexdigest()[:10]}"
        else:
            self._episode_id = f"ep_{active_task.seed}"
        self._step_count = 0
        self._done = False
        self._terminated_reason = None
        self._reward = 0.0
        self._last_verification = None

        obs_task_id = f"task_{active_task.seed}" if (self.opaque_task_id or self.opaque_ids) else active_task.task_id
        obs = Observation(
            episode_id=self._episode_id,
            task_id=obs_task_id,
            step_count=0,
            max_steps=active_task.max_steps,
            ticket_id=active_task.ticket_id,
            ticket_ids=active_task.ticket_ids or [active_task.ticket_id],
            prompt=active_task.prompt,
            last_tool=None,
            last_tool_result=None,
            available_tools=get_tool_names(),
            done=False,
            metadata={
                "current_date": active_task.current_date,
                "is_multi_ticket": len(active_task.ticket_ids) > 1,
            },
        )
        self._cached_canonical_hash = ep_meta["canonical_state_hash"]
        return StepResult(
            observation=obs,
            reward=0.0,
            done=False,
            info={
                "state_hash": ep_meta["state_hash"],
                "canonical_state_hash": self._cached_canonical_hash,
            },
        )

    def step(self, action: ToolCallAction | dict[str, Any] | str) -> StepResult:
        """Execute one tool call action and advance the episode."""
        if self._db is None or self._tools is None or self._task is None or self._initial_snapshot is None:
            raise RuntimeError("Call reset() before step().")

        if self._done:
            obs_task_id = f"task_{self._task.seed}" if (self.opaque_task_id or self.opaque_ids) else self._task.task_id
            obs = Observation(
                episode_id=self._episode_id,
                task_id=obs_task_id,
                step_count=self._step_count,
                max_steps=self._task.max_steps,
                ticket_id=self._task.ticket_id,
                ticket_ids=self._task.ticket_ids or [self._task.ticket_id],
                prompt=self._task.prompt,
                last_tool=None,
                last_tool_result={"ok": False, "error": "Episode already terminated. Call reset()."},
                available_tools=get_tool_names(),
                done=True,
                metadata={
                    "current_date": self._task.current_date,
                    "is_multi_ticket": len(self._task.ticket_ids) > 1,
                },
            )
            return StepResult(
                observation=obs,
                reward=0.0,
                done=True,
                info={"terminated_reason": self._terminated_reason, "verification": self._last_verification},
            )

        parsed_action: ToolCallAction | None = None
        parse_error: str | None = None
        try:
            if isinstance(action, ToolCallAction):
                parsed_action = action
            elif isinstance(action, str):
                raw = json.loads(action)
                parsed_action = ToolCallAction.model_validate(raw)
            elif isinstance(action, dict):
                parsed_action = ToolCallAction.model_validate(action)
            else:
                parse_error = f"Unsupported action type: {type(action).__name__}"
        except Exception as exc:
            parse_error = f"Malformed action payload: {exc}"

        self._step_count += 1
        if parsed_action is None:
            tool_name = "invalid_action"
            tool_result: dict[str, Any] = {"ok": False, "error": parse_error or "Invalid action"}
            self._db.record_audit(self._step_count, tool_name, {}, False, tool_result["error"])
            finished = False
        else:
            tool_name = parsed_action.tool
            tool_result, finished = self._tools.execute(
                parsed_action.tool,
                parsed_action.arguments,
                self._step_count,
            )

        hit_max_steps = self._step_count >= self._task.max_steps
        is_terminal = finished or hit_max_steps

        spec = TOOL_SPEC_MAP.get(tool_name) if parsed_action is not None else None
        if (spec is not None and spec.is_write and not tool_result.get("ambiguous_commit")) or is_terminal:
            self._cached_canonical_hash = self._db.canonical_state_hash()
        info: dict[str, Any] = {
            "canonical_state_hash": self._cached_canonical_hash,
        }
        reward = 0.0
        if is_terminal:
            self._done = True
            self._terminated_reason = "finish_task" if finished else "max_steps"
            rubric = verify_episode(
                self._task,
                self._db,
                self._initial_snapshot,
                fired_rule_ids=set(self._tools._fired_rule_ids),
            )
            self._last_verification = rubric.model_dump()
            reward = (
                (1.0 if rubric.strict_pass else 0.0)
                if self.reward_mode == "binary"
                else rubric.shaped_reward
            )
            self._reward = reward
            info = {
                "terminated_reason": self._terminated_reason,
                "verification": self._last_verification,
                "state_hash": self._db.state_hash(),
                "canonical_state_hash": self._cached_canonical_hash,
            }

        obs_task_id = f"task_{self._task.seed}" if (self.opaque_task_id or self.opaque_ids) else self._task.task_id
        obs = Observation(
            episode_id=self._episode_id,
            task_id=obs_task_id,
            step_count=self._step_count,
            max_steps=self._task.max_steps,
            ticket_id=self._task.ticket_id,
            ticket_ids=self._task.ticket_ids or [self._task.ticket_id],
            prompt=self._task.prompt,
            last_tool=tool_name,
            last_tool_result=tool_result,
            available_tools=get_tool_names(),
            done=self._done,
            metadata={
                "current_date": self._task.current_date,
                "is_multi_ticket": len(self._task.ticket_ids) > 1,
            },
        )
        return StepResult(observation=obs, reward=reward, done=self._done, info=info)

    def state(self) -> EnvState:
        """Return current episode execution state."""
        if self._task is None:
            raise RuntimeError("Environment has not been reset.")
        return EnvState(
            episode_id=self._episode_id,
            task_id=self._task.task_id,
            archetype=self._task.archetype,
            difficulty=self._task.difficulty,
            split=self._task.split,
            seed=self._task.seed,
            step_count=self._step_count,
            max_steps=self._task.max_steps,
            done=self._done,
            terminated_reason=self._terminated_reason,
            reward=self._reward,
        )

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None

    def __enter__(self) -> SaaSGymEnv:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()
