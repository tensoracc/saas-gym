"""Tests for exact determinism, multi-thread episode isolation, and fast reset speed."""

from __future__ import annotations

import time
import unittest
from concurrent.futures import ThreadPoolExecutor

from saas_gym.env import SaaSGymEnv
from saas_gym.models import ToolCallAction


class TestDeterminismAndIsolation(unittest.TestCase):
    def test_same_task_yields_identical_hashes_and_observations(self) -> None:
        env1 = SaaSGymEnv(split="eval_gold")
        env2 = SaaSGymEnv(split="eval_gold")
        try:
            tid = env1.list_tasks()[0]["task_id"]
            r1 = env1.reset(task_id=tid)
            r2 = env2.reset(task_id=tid)
            self.assertEqual(r1.observation.model_dump(), r2.observation.model_dump())
            self.assertEqual(env1.db_state_hash(), env2.db_state_hash())

            a = ToolCallAction(tool="helpdesk_get_ticket", arguments={"ticket_id": r1.observation.ticket_id})
            s1 = env1.step(a)
            s2 = env2.step(a)
            self.assertEqual(s1.observation.last_tool_result, s2.observation.last_tool_result)
            self.assertEqual(env1.db_state_hash(), env2.db_state_hash())
        finally:
            env1.close()
            env2.close()

    def test_parallel_thread_isolation_zero_state_leakage(self) -> None:
        probe_env = SaaSGymEnv(split="eval_gold")
        task_ids = [t["task_id"] for t in probe_env.list_tasks()]
        probe_env.close()

        def worker(task_id: str) -> tuple[str, str]:
            env = SaaSGymEnv(split="eval_gold", reward_mode="binary")
            try:
                r = env.reset(task_id=task_id)
                base_hash = env.db_state_hash()
                tkt_res = env.step(ToolCallAction(tool="helpdesk_get_ticket", arguments={"ticket_id": r.observation.ticket_id}))
                acc_id = tkt_res.observation.last_tool_result["ticket"]["account_id"]
                env.step(ToolCallAction(tool="crm_update_account", arguments={"account_id": acc_id, "arr_cents": 1}))
                dirty_hash = env.db_state_hash()
                self.assertNotEqual(dirty_hash, base_hash)

                env.reset(task_id=task_id)
                clean_hash = env.db_state_hash()
                return base_hash, clean_hash
            finally:
                env.close()

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(worker, task_ids))

        for base_hash, clean_hash in results:
            self.assertEqual(base_hash, clean_hash)

    def test_average_reset_latency_under_50ms(self) -> None:
        env = SaaSGymEnv(split="eval_gold")
        try:
            tasks = env.list_tasks()
            # Warm base-company anchor caches once before measuring steady-state reset speed
            for t in tasks:
                env.reset(task_id=t["task_id"])
            t0 = time.perf_counter()
            for t in tasks:
                env.reset(task_id=t["task_id"])
            elapsed_ms = ((time.perf_counter() - t0) * 1000.0) / len(tasks)
            self.assertLess(elapsed_ms, 50.0, f"Mean reset too slow: {elapsed_ms:.2f} ms")
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
