"""Concurrent, rate-limited LLM benchmark runner for SaaSGymEnv (LiteLLM / OpenAI tool calling)."""

from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from saas_gym.env import SaaSGymEnv
from saas_gym.models import ToolCallAction

_LOG_LOCK = threading.Lock()


def _log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    with _LOG_LOCK:
        print(f"[{ts}] {msg}", flush=True)


def _short_task_label(task_id: str) -> str:
    parts = task_id.split("__")
    if len(parts) >= 3:
        return f"{parts[1][:24]}#{parts[2]}"
    return task_id[:32]


SYSTEM_PROMPT = """You are a B2B SaaS Revenue Operations and Billing Specialist.
Investigate the assigned support ticket(s) using the available workspace tools, follow all active corporate policies and signed contract terms, execute the required system updates accurately, send clear customer communications, update ticket status and resolution codes, and call `finish_task` when finished.
Batch independent read-only tool calls in parallel within a single turn to work efficiently, and never modify unrelated customer accounts."""


class _RateLimiter:
    """Thread-safe steady request pacer enforcing a requests-per-minute (RPM) cap."""

    def __init__(self, rpm: float) -> None:
        self._interval = (60.0 / rpm) if rpm > 0 else 0.0
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def acquire(self) -> None:
        if self._interval <= 0.0:
            return
        with self._lock:
            now = time.monotonic()
            wait = self._next_allowed - now
            if wait > 0:
                self._next_allowed += self._interval
            else:
                self._next_allowed = now + self._interval
                wait = 0.0
        if wait > 0:
            time.sleep(wait)


def _completion_with_retry(
    litellm_mod: Any,
    limiter: _RateLimiter | None,
    max_retries: int = 5,
    log_prefix: str = "",
    verbose: bool = True,
    **kwargs: Any,
) -> Any:
    """Call litellm.completion with RPM pacing and exponential backoff on 429 / timeout / transient errors."""
    backoff = 2.0
    for attempt in range(max_retries + 1):
        if limiter is not None:
            limiter.acquire()
        try:
            return litellm_mod.completion(**kwargs)
        except Exception as exc:
            msg = str(exc).lower()
            exc_name = type(exc).__name__.lower()
            is_retryable = any(
                tok in msg
                for tok in (
                    "429",
                    "rate limit",
                    "ratelimit",
                    "timeout",
                    "timed out",
                    "502",
                    "503",
                    "504",
                    "overloaded",
                    "connection",
                    "remotedisconnected",
                    "internal server error",
                )
            ) or any(
                tok in exc_name
                for tok in ("timeout", "ratelimit", "connection", "serviceunavailable", "internalservererror")
            )
            if not is_retryable or attempt == max_retries:
                raise
            sleep_s = backoff * random.uniform(0.75, 1.25)
            if verbose:
                _log(f"{log_prefix} | retry {attempt + 1}/{max_retries} in {sleep_s:.1f}s ({type(exc).__name__})")
            time.sleep(sleep_s)
            backoff = min(backoff * 2.0, 30.0)


def run_llm_episode(
    env: SaaSGymEnv,
    model: str,
    task_id: str,
    temperature: float = 0.0,
    limiter: _RateLimiter | None = None,
    rollout_idx: int = 0,
    verbose: bool = True,
    request_timeout: float = 180.0,
) -> dict[str, Any]:
    """Run one full multi-turn tool-calling rollout against LiteLLM."""
    import litellm

    ep_t0 = time.monotonic()
    label = _short_task_label(task_id)
    log_prefix = f"{label} [r{rollout_idx}]"
    reset_res = env.reset(task_id=task_id)
    obs = reset_res.observation
    tools = env.get_openai_tools()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": obs.prompt},
    ]

    if verbose:
        _log(f"START {log_prefix} | ticket={obs.ticket_id} | max_steps={obs.max_steps}")

    step_res = reset_res
    trace: list[dict[str, Any]] = []
    empty_turns = 0
    turn = 0
    prompt_tokens_total = 0
    completion_tokens_total = 0
    cost_usd_total = 0.0
    tool_calls_total = 0
    tool_errors_total = 0

    while not step_res.done:
        turn += 1
        turn_t0 = time.monotonic()
        completion_kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": temperature,
            "num_retries": 0,
            "drop_params": True,
        }
        if request_timeout > 0:
            completion_kwargs["timeout"] = request_timeout
        resp = _completion_with_retry(
            litellm,
            limiter=limiter,
            log_prefix=log_prefix,
            verbose=verbose,
            **completion_kwargs,
        )
        turn_sec = time.monotonic() - turn_t0
        usage = getattr(resp, "usage", None)
        p_tok = int(getattr(usage, "prompt_tokens", 0) or 0) if usage is not None else 0
        c_tok = int(getattr(usage, "completion_tokens", 0) or 0) if usage is not None else 0
        prompt_tokens_total += p_tok
        completion_tokens_total += c_tok
        try:
            cost_usd_total += float(litellm.completion_cost(completion_response=resp) or 0.0)
        except Exception:
            pass

        msg = resp.choices[0].message
        assistant_entry: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
        tool_calls = getattr(msg, "tool_calls", None) or []
        if tool_calls:
            empty_turns = 0
            assistant_entry["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in tool_calls
            ]
        messages.append(assistant_entry)

        if not tool_calls:
            empty_turns += 1
            if verbose:
                _log(f"  {log_prefix} | turn {turn:2d} | no tool calls ({turn_sec:.1f}s)")
            if empty_turns >= 2:
                step_res = env.step(
                    ToolCallAction(
                        tool="finish_task",
                        arguments={"summary": (msg.content or "Completed without explicit finish_task.")[:300]},
                    )
                )
                trace.append(
                    {
                        "step": step_res.observation.step_count,
                        "tool": "finish_task",
                        "arguments": {"summary": "(auto-finish after empty tool turns)"},
                        "ok": True,
                        "error": None,
                    }
                )
                break
            messages.append(
                {
                    "role": "user",
                    "content": "Please invoke a tool call or call `finish_task` when you have completed all actions.",
                }
            )
            continue

        called_names: list[str] = []
        for tc in tool_calls:
            if step_res.done:
                break
            tool_calls_total += 1
            raw_arg_str = tc.function.arguments if isinstance(tc.function.arguments, str) else ""
            parse_err: str | None = None
            parsed_args: Any = None
            try:
                parsed_args = json.loads(raw_arg_str or "{}")
            except json.JSONDecodeError as exc:
                parse_err = f"Invalid JSON in tool arguments: {exc}"
            if parse_err is None and not isinstance(parsed_args, dict):
                parse_err = f"Tool arguments must be a JSON object, got {type(parsed_args).__name__}."

            if parse_err is not None:
                # Pass malformed payload string so env records step/error cleanly without silent `{}` fallback
                step_res = env.step(f"MALFORMED_ARGS:{parse_err}")
                tool_res: dict[str, Any] = {"ok": False, "error": parse_err}
                ok = False
                args_logged: Any = raw_arg_str[:300]
            else:
                step_res = env.step(ToolCallAction(tool=tc.function.name, arguments=parsed_args))
                tool_res = step_res.observation.last_tool_result or {}
                ok = bool(tool_res.get("ok", True))
                args_logged = parsed_args

            if not ok:
                tool_errors_total += 1
            called_names.append(tc.function.name if ok else f"{tc.function.name}!")
            trace.append(
                {
                    "step": step_res.observation.step_count,
                    "tool": tc.function.name,
                    "arguments": args_logged,
                    "ok": ok,
                    "error": tool_res.get("error"),
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(tool_res, separators=(",", ":")),
                }
            )
        if verbose:
            tool_summary = ", ".join(called_names[:4])
            if len(called_names) > 4:
                tool_summary += f" (+{len(called_names) - 4})"
            tok_info = f" | tok={p_tok}+{c_tok}" if (p_tok or c_tok) else ""
            _log(
                f"  {log_prefix} | turn {turn:2d} | step {step_res.observation.step_count:2d}/{obs.max_steps} | "
                f"{tool_summary} ({turn_sec:.1f}s{tok_info})"
            )

    verification = step_res.info.get("verification") or {}
    env_state = env.state()
    return {
        "task_id": task_id,
        "model": model,
        "split": env.split,
        "temperature": temperature,
        "opaque_ids": env.opaque_ids,
        "rollout_idx": rollout_idx,
        "archetype": env_state.archetype,
        "difficulty": env_state.difficulty,
        "turns": turn,
        "steps": step_res.observation.step_count,
        "max_steps": obs.max_steps,
        "elapsed_sec": round(time.monotonic() - ep_t0, 2),
        "prompt_tokens": prompt_tokens_total,
        "completion_tokens": completion_tokens_total,
        "total_tokens": prompt_tokens_total + completion_tokens_total,
        "cost_usd": round(cost_usd_total, 6),
        "tool_calls_total": tool_calls_total,
        "tool_errors": tool_errors_total,
        "tool_error_rate": round(tool_errors_total / tool_calls_total, 4) if tool_calls_total else 0.0,
        "terminated_reason": step_res.info.get("terminated_reason"),
        "reward": step_res.reward,
        "strict_pass": bool(verification.get("strict_pass", False)),
        "shaped_reward": float(verification.get("shaped_reward", 0.0)),
        "db_state_score": float(verification.get("db_state_score", 0.0)),
        "policy_compliance_score": float(verification.get("policy_compliance_score", 0.0)),
        "workflow_ticket_score": float(verification.get("workflow_ticket_score", 0.0)),
        "communication_accuracy_score": float(verification.get("communication_accuracy_score", 0.0)),
        "critical_violations": verification.get("critical_violations", []),
        "checks_failed": verification.get("checks_failed", []),
        "failure_categories": verification.get("failure_categories", []),
        "trace": trace,
    }


def summarize_results(results: list[dict[str, Any]], k: int = 1) -> str:
    """Format a Markdown benchmark summary table (with per-difficulty, Pass@k/Pass^k, cost/tokens, and taxonomy)."""
    by_arch: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_diff: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    fail_tax: dict[str, int] = defaultdict(int)
    for r in results:
        by_arch[str(r.get("archetype", "unknown"))].append(r)
        by_diff[str(r.get("difficulty", "unknown"))].append(r)
        by_task[str(r["task_id"])].append(r)
        for cat in r.get("failure_categories") or []:
            fail_tax[str(cat)] += 1

    total = len(results)
    strict = sum(1 for r in results if r["strict_pass"])
    mean_shaped = sum(r["shaped_reward"] for r in results) / total if total else 0.0
    crit = sum(1 for r in results if r["critical_violations"])
    mean_steps = sum(r["steps"] for r in results) / total if total else 0.0
    mean_turns = sum(r.get("turns", 0) for r in results) / total if total else 0.0
    tot_tokens = sum(int(r.get("total_tokens", 0) or 0) for r in results)
    tot_cost = sum(float(r.get("cost_usd", 0.0) or 0.0) for r in results)
    tot_tc = sum(int(r.get("tool_calls_total", 0) or 0) for r in results)
    tot_te = sum(int(r.get("tool_errors", 0) or 0) for r in results)
    err_runs = sum(1 for r in results if r.get("terminated_reason") == "runner_error")

    lines = [
        "| Archetype | Rollouts | Strict Pass@1 | Mean Shaped Reward | Critical Violations | Avg Steps |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arch in sorted(by_arch):
        rows = by_arch[arch]
        n = len(rows)
        p = sum(1 for r in rows if r["strict_pass"])
        s = sum(r["shaped_reward"] for r in rows) / n
        c = sum(1 for r in rows if r["critical_violations"])
        st = sum(r["steps"] for r in rows) / n
        lines.append(f"| `{arch}` | {n} | {p}/{n} ({p / n:.1%}) | {s:.3f} | {c} | {st:.1f} |")
    lines.append(
        f"| **OVERALL** | **{total}** | **{strict}/{total} ({(strict / total) if total else 0.0:.1%})** | "
        f"**{mean_shaped:.3f}** | **{crit}** | **{mean_steps:.1f}** |"
    )

    if by_diff:
        lines.append("\n| Difficulty | Rollouts | Strict Pass@1 | Mean Shaped Reward | Avg Steps |")
        lines.append("| :--- | ---: | ---: | ---: | ---: |")
        for diff in ("easy", "medium", "hard", *[d for d in sorted(by_diff) if d not in ("easy", "medium", "hard")]):
            rows = by_diff.get(diff)
            if not rows:
                continue
            n = len(rows)
            p = sum(1 for r in rows if r["strict_pass"])
            s = sum(r["shaped_reward"] for r in rows) / n
            st = sum(r["steps"] for r in rows) / n
            lines.append(f"| `{diff}` | {n} | {p}/{n} ({p / n:.1%}) | {s:.3f} | {st:.1f} |")

    if k > 1 and by_task:
        pass_at_k = sum(1 for rows in by_task.values() if any(r["strict_pass"] for r in rows))
        pass_pow_k = sum(1 for rows in by_task.values() if len(rows) >= k and all(r["strict_pass"] for r in rows))
        lines.append(
            f"\n**Pass@{k} (at least 1 of {k} rollouts):** {pass_at_k}/{len(by_task)} ({pass_at_k / len(by_task):.1%})  "
            f"| **Pass^{k} (all {k} of {k} rollouts — reliability):** {pass_pow_k}/{len(by_task)} ({pass_pow_k / len(by_task):.1%})"
        )
    te_pct = (100.0 * tot_te / tot_tc) if tot_tc else 0.0
    lines.append(
        f"\n**Telemetry:** avg_turns={mean_turns:.1f} | total_tokens={tot_tokens:,} | "
        f"est_cost=${tot_cost:.4f} | tool_error_rate={te_pct:.1f}% ({tot_te}/{tot_tc})"
        + (f" | runner_errors={err_runs}" if err_runs else "")
    )
    if fail_tax:
        lines.append("\n**Failure Taxonomy:** " + ", ".join(f"`{cat}`: {cnt}" for cat, cnt in sorted(fail_tax.items(), key=lambda kv: (-kv[1], kv[0]))))
    return "\n".join(lines)


def _extract_numeric_task_id(task: dict[str, Any]) -> int | None:
    """Return the integer numeric ID (`seed` or trailing `__<int>` suffix) for a catalog task."""
    seed = task.get("seed")
    if isinstance(seed, int):
        return seed
    tid = str(task.get("task_id") or "")
    tail = tid.rsplit("__", 1)[-1]
    return int(tail) if tail.isdigit() else None


def select_tasks_by_id_range(
    tasks: list[dict[str, Any]],
    start_id: int | None = None,
    end_id: int | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Filter catalog tasks by inclusive numeric task ID range (`start_id <= id <= end_id`), then apply limit."""
    if start_id is not None and end_id is not None and start_id > end_id:
        raise ValueError(f"--start-id ({start_id}) cannot be greater than --end-id ({end_id}).")

    selected: list[dict[str, Any]] = []
    for t in tasks:
        num_id = _extract_numeric_task_id(t)
        if start_id is not None and (num_id is None or num_id < start_id):
            continue
        if end_id is not None and (num_id is None or num_id > end_id):
            continue
        selected.append(t)

    if limit is not None and limit >= 0:
        selected = selected[:limit]
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark an LLM on SaaS-Gym with concurrency & RPM throttling.")
    parser.add_argument("--model", required=True, help="LiteLLM model ID (e.g., nvidia_nim/meta/llama-3.3-70b-instruct)")
    parser.add_argument("--split", default="eval_gold")
    parser.add_argument("--tasks-path", default=None, help="Optional path to a custom JSONL task pack.")
    parser.add_argument("--start-id", type=int, default=None, help="Optional inclusive minimum numeric task ID / seed to run (e.g., 600017).")
    parser.add_argument("--end-id", type=int, default=None, help="Optional inclusive maximum numeric task ID / seed to run (e.g., 600020).")
    parser.add_argument("--limit", type=int, default=None, help="Optional max tasks to run (default: all matching tasks in pack).")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent I/O rollout threads (e.g., 8 or 40 on an 8-core CPU).")
    parser.add_argument("--rpm", type=float, default=0.0, help="Max LLM requests per minute across all workers (0 = unlimited; e.g., 36 for NVIDIA NIM).")
    parser.add_argument("--timeout", type=float, default=180.0, help="Per-turn LLM request timeout in seconds before retrying (default: 180; 0 = disable).")
    parser.add_argument("--k", type=int, default=1, help="Number of rollouts per task (for Pass@k and Pass^k).")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--transient-errors", action="store_true", help="Enable deterministic transient 429/503 API fault injection (chaos/training mode).")
    parser.add_argument("--ambiguous-write-timeouts", action="store_true", help="Enable post-write 504 ambiguous timeout fault mode to test read-before-retry idempotency.")
    parser.add_argument("--readable-ids", action="store_true", help="Disable default opaque ID aliasing for local trace debugging (not for benchmarking).")
    parser.add_argument("--quiet", action="store_true", help="Only print episode completion lines (hide per-turn logs).")
    parser.add_argument("--resume", action="store_true", help="Resume from an existing --out JSONL file by skipping completed (task_id, rollout_idx) pairs.")
    parser.add_argument("--out", default="eval_outputs/results.jsonl")
    args = parser.parse_args()

    if args.start_id is not None and args.end_id is not None and args.start_id > args.end_id:
        parser.error(f"--start-id ({args.start_id}) cannot be greater than --end-id ({args.end_id}).")

    probe_env = SaaSGymEnv(
        split=args.split,
        reward_mode="shaped",
        tasks_path=args.tasks_path,
        transient_errors=args.transient_errors,
        ambiguous_write_timeouts=args.ambiguous_write_timeouts,
        opaque_ids=not args.readable_ids,
        opaque_task_id=not args.readable_ids,
    )
    all_catalog_tasks = probe_env.list_tasks()
    probe_env.close()

    tasks = select_tasks_by_id_range(
        all_catalog_tasks,
        start_id=args.start_id,
        end_id=args.end_id,
        limit=args.limit,
    )
    if not tasks:
        avail_ids = [i for i in (_extract_numeric_task_id(t) for t in all_catalog_tasks) if i is not None]
        avail_str = f"{min(avail_ids)}..{max(avail_ids)}" if avail_ids else "none"
        parser.error(
            f"No tasks matched ID range [{args.start_id}, {args.end_id}]. "
            f"Available numeric task IDs in pack: {avail_str}."
        )

    all_jobs = [(t["task_id"], r_idx) for t in tasks for r_idx in range(max(1, args.k))]
    all_jobs_set = set(all_jobs)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    completed_keys: set[tuple[str, int]] = set()
    existing_out_has_rows = False
    if args.resume and out_path.exists():
        for raw_line in out_path.read_text(encoding="utf-8").splitlines():
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                rec = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            existing_out_has_rows = True
            prev_model = rec.get("model")
            if prev_model and prev_model != args.model:
                parser.error(
                    f"--resume config mismatch in {out_path}: existing rows are for model '{prev_model}', "
                    f"but current run requested '{args.model}'. Use a separate --out path."
                )
            prev_opaque = rec.get("opaque_ids")
            if isinstance(prev_opaque, bool) and prev_opaque != (not args.readable_ids):
                parser.error(
                    f"--resume config mismatch in {out_path}: existing rows have opaque_ids={prev_opaque}, "
                    f"but current run has opaque_ids={not args.readable_ids}."
                )
            tid = rec.get("task_id")
            r_idx = rec.get("rollout_idx")
            if isinstance(tid, str) and isinstance(r_idx, int):
                if rec.get("terminated_reason") == "runner_error":
                    continue  # Retry previously errored episodes on --resume
                key = (tid, r_idx)
                if key in all_jobs_set and key not in completed_keys:
                    completed_keys.add(key)
                    results.append(rec)

    jobs = [job for job in all_jobs if job not in completed_keys]
    if not jobs:
        _log(f"Resume complete: all {len(all_jobs)} rollouts already present in {out_path} (0 API calls needed).")
        print()
        print(summarize_results(results, k=max(1, args.k)))
        return

    limiter = _RateLimiter(args.rpm) if args.rpm > 0 else None
    workers = max(1, min(args.workers, len(jobs)))
    verbose = not args.quiet

    rpm_str = f"{args.rpm:.0f} RPM" if args.rpm > 0 else "unlimited"
    timeout_str = f"{args.timeout:.0f}s" if args.timeout > 0 else "none"
    range_note = ""
    if args.start_id is not None or args.end_id is not None:
        range_note = f" | id_range={args.start_id if args.start_id is not None else '*'}..{args.end_id if args.end_id is not None else '*'}"
    resume_note = f" | resumed={len(completed_keys)} remaining={len(jobs)}" if completed_keys else ""
    _log(
        f"SaaS-Gym Eval | model={args.model} | split={args.split}{range_note} | "
        f"tasks={len(tasks)} x k={max(1, args.k)} ({len(all_jobs)} total{resume_note}) | "
        f"workers={workers} | rate_limit={rpm_str} | timeout={timeout_str} | out={args.out}"
    )

    thread_local = threading.local()
    envs_to_close: list[SaaSGymEnv] = []
    envs_lock = threading.Lock()

    def _get_worker_env() -> SaaSGymEnv:
        env = getattr(thread_local, "env", None)
        if env is None:
            env = SaaSGymEnv(
                split=args.split,
                reward_mode="shaped",
                tasks_path=args.tasks_path,
                transient_errors=args.transient_errors,
                ambiguous_write_timeouts=args.ambiguous_write_timeouts,
                opaque_ids=not args.readable_ids,
                opaque_task_id=not args.readable_ids,
            )
            thread_local.env = env
            with envs_lock:
                envs_to_close.append(env)
        return env

    def _run_job(job: tuple[str, int]) -> dict[str, Any]:
        task_id, r_idx = job
        env = _get_worker_env()
        t0 = time.monotonic()
        try:
            return run_llm_episode(
                env=env,
                model=args.model,
                task_id=task_id,
                temperature=args.temperature,
                limiter=limiter,
                rollout_idx=r_idx,
                verbose=verbose,
                request_timeout=args.timeout,
            )
        except Exception as exc:
            _log(f"ERROR {_short_task_label(task_id)} [r{r_idx}] -> {type(exc).__name__}: {exc}")
            return {
                "task_id": task_id,
                "model": args.model,
                "split": args.split,
                "temperature": args.temperature,
                "opaque_ids": not args.readable_ids,
                "rollout_idx": r_idx,
                "archetype": "unknown",
                "difficulty": "unknown",
                "turns": 0,
                "steps": 0,
                "max_steps": 0,
                "elapsed_sec": round(time.monotonic() - t0, 2),
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "cost_usd": 0.0,
                "tool_calls_total": 0,
                "tool_errors": 0,
                "tool_error_rate": 0.0,
                "terminated_reason": "runner_error",
                "error": f"{type(exc).__name__}: {exc}",
                "reward": 0.0,
                "strict_pass": False,
                "shaped_reward": 0.0,
                "db_state_score": 0.0,
                "policy_compliance_score": 0.0,
                "workflow_ticket_score": 0.0,
                "communication_accuracy_score": 0.0,
                "critical_violations": [],
                "checks_failed": [f"runner_error:{type(exc).__name__}"],
                "failure_categories": ["runner_error"],
                "trace": [],
            }

    write_lock = threading.Lock()
    run_t0 = time.monotonic()

    def _record_result(f: Any, res: dict[str, Any]) -> None:
        results.append(res)
        f.write(json.dumps(res) + "\n")
        f.flush()
        done_n = len(results)
        passed_n = sum(1 for r in results if r["strict_pass"])
        status = "PASS" if res["strict_pass"] else "FAIL"
        _log(
            f"DONE  [{done_n}/{len(all_jobs)}] {_short_task_label(res['task_id'])} [r{res['rollout_idx']}] -> {status} | "
            f"steps={res['steps']}/{res['max_steps']} shaped={res['shaped_reward']:.3f} "
            f"viol={len(res['critical_violations'])} | {res['elapsed_sec']:.1f}s | "
            f"running={passed_n}/{done_n} ({passed_n / done_n:.1%})"
        )

    file_mode = "a" if (args.resume and existing_out_has_rows) else "w"
    try:
        with out_path.open(file_mode, encoding="utf-8") as f:
            if workers == 1:
                for job in jobs:
                    _record_result(f, _run_job(job))
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = [pool.submit(_run_job, job) for job in jobs]
                    for fut in as_completed(futures):
                        res = fut.result()
                        with write_lock:
                            _record_result(f, res)
    finally:
        for e in envs_to_close:
            e.close()

    _log(f"Finished {len(results)}/{len(all_jobs)} rollouts in {time.monotonic() - run_t0:.1f}s -> {out_path}")
    print()
    print(summarize_results(results, k=max(1, args.k)))


if __name__ == "__main__":
    main()
