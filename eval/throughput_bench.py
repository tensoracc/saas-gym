"""Reset-latency and multi-process rollout throughput benchmark for SaaSGymEnv."""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.baselines import run_random_agent
from saas_gym.env import SaaSGymEnv


def _run_batch(task_ids: list[str], split: str, tasks_path: str | None) -> tuple[int, float]:
    env = SaaSGymEnv(split=split, reward_mode="binary", tasks_path=tasks_path)
    steps = 0
    t0 = time.perf_counter()
    try:
        for idx, tid in enumerate(task_ids):
            reset_res = env.reset(task_id=tid)
            final_res = run_random_agent(env, reset_res, seed=idx, steps=10)
            steps += final_res.observation.step_count
    finally:
        env.close()
    return steps, time.perf_counter() - t0


def _run_batch_args(args: tuple[list[str], str, str | None]) -> tuple[int, float]:
    return _run_batch(*args)


def run_benchmark(
    split: str = "eval_gold",
    workers: int = 4,
    repeats: int = 10,
    tasks_path: str | None = None,
) -> dict[str, float]:
    env = SaaSGymEnv(split=split, reward_mode="binary", tasks_path=tasks_path)
    base_ids = [t["task_id"] for t in env.list_tasks()]
    task_ids = base_ids * max(1, repeats)

    # Measure reset latency separately
    reset_times_ms: list[float] = []
    for tid in task_ids:
        t0 = time.perf_counter()
        env.reset(task_id=tid)
        reset_times_ms.append((time.perf_counter() - t0) * 1000.0)
    env.close()

    mean_reset_ms = sum(reset_times_ms) / len(reset_times_ms)
    p95_reset_ms = sorted(reset_times_ms)[int(0.95 * (len(reset_times_ms) - 1))]

    # Single-process rollouts
    t0 = time.perf_counter()
    st_steps, _ = _run_batch(task_ids, split=split, tasks_path=tasks_path)
    st_sec = time.perf_counter() - t0

    # Multi-process parallel rollouts
    shards: list[list[str]] = [[] for _ in range(workers)]
    for idx, tid in enumerate(task_ids):
        shards[idx % workers].append(tid)
    shard_args = [(s, split, tasks_path) for s in shards if s]

    with ProcessPoolExecutor(max_workers=len(shard_args)) as pool:
        list(pool.map(_run_batch_args, [([task_ids[0]], split, tasks_path) for _ in shard_args]))
        t1 = time.perf_counter()
        results = list(pool.map(_run_batch_args, shard_args))
        mt_sec = time.perf_counter() - t1

    mt_steps = sum(r[0] for r in results)
    return {
        "episodes": float(len(task_ids)),
        "workers": float(len(shard_args)),
        "mean_reset_ms": round(mean_reset_ms, 3),
        "p95_reset_ms": round(p95_reset_ms, 3),
        "single_proc_eps_per_sec": round(len(task_ids) / st_sec, 1),
        "single_proc_steps_per_sec": round(st_steps / st_sec, 1),
        "multi_proc_eps_per_sec": round(len(task_ids) / mt_sec, 1),
        "multi_proc_steps_per_sec": round(mt_steps / mt_sec, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark SaaSGymEnv reset latency and rollout throughput.")
    parser.add_argument("--split", default="eval_gold")
    parser.add_argument("--tasks-path", default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()

    stats = run_benchmark(split=args.split, workers=args.workers, repeats=args.repeats, tasks_path=args.tasks_path)
    print(f"SaaSGymEnv Throughput Benchmark (split={args.split}, episodes={int(stats['episodes'])}):")
    print(f"  Mean reset latency : {stats['mean_reset_ms']:.3f} ms (p95: {stats['p95_reset_ms']:.3f} ms)")
    print(
        f"  Single-process     : {stats['single_proc_eps_per_sec']:.1f} episodes/sec "
        f"({stats['single_proc_steps_per_sec']:.1f} steps/sec)"
    )
    print(
        f"  Multi-process ({int(stats['workers'])}w) : {stats['multi_proc_eps_per_sec']:.1f} episodes/sec "
        f"({stats['multi_proc_steps_per_sec']:.1f} steps/sec)"
    )


if __name__ == "__main__":
    main()
