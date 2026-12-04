"""Phase 0 security, wheel-packaging, and IP-firewall regression tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ModuleNotFoundError:
        tomllib = None  # type: ignore[assignment]

import saas_gym.env as env_mod
from saas_gym.env import SaaSGymEnv, resolve_split_path

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestSecurityAndPackaging(unittest.TestCase):
    def test_split_path_traversal_blocked_in_env(self) -> None:
        bad_splits = [
            "../studio/private_data/pro_manual",
            "..\\studio\\private_data\\pro_manual",
            "subdir/eval_gold",
            "/etc/passwd",
            "eval_gold.jsonl",
            "",
            "../data/eval_gold",
        ]
        for bad in bad_splits:
            with self.subTest(split=bad):
                with self.assertRaises(ValueError):
                    resolve_split_path(bad)
                with self.assertRaises(ValueError):
                    SaaSGymEnv(split=bad)

        with self.assertRaises(FileNotFoundError):
            resolve_split_path("nonexistent_split_9999")

    def test_wheel_packaged_eval_gold_fallback_and_sync(self) -> None:
        pkg_gold = REPO_ROOT / "saas_gym" / "data" / "eval_gold.jsonl"
        repo_gold = REPO_ROOT / "data" / "eval_gold.jsonl"
        self.assertTrue(pkg_gold.exists(), "Wheel package data saas_gym/data/eval_gold.jsonl is missing.")
        if repo_gold.exists():
            self.assertEqual(
                pkg_gold.read_bytes(),
                repo_gold.read_bytes(),
                "saas_gym/data/eval_gold.jsonl is out of sync with data/eval_gold.jsonl.",
            )

        # Simulate non-editable install outside repo root where REPO_ROOT/data does not exist
        with tempfile.TemporaryDirectory() as empty_root:
            with mock.patch.object(env_mod, "REPO_ROOT", Path(empty_root)):
                resolved = resolve_split_path("eval_gold")
                self.assertEqual(resolved.resolve(), pkg_gold.resolve())
                env = SaaSGymEnv(split="eval_gold")
                try:
                    res = env.reset()
                    self.assertFalse(res.done)
                    self.assertEqual(len(env.list_tasks()), 15)
                finally:
                    env.close()

    def test_openenv_http_rejects_traversal_400_and_missing_404(self) -> None:
        try:
            from fastapi import HTTPException, Response
            from saas_gym.adapters.openenv_server import create_app
        except ImportError:
            self.skipTest("FastAPI / openenv-core not installed.")

        app = create_app(max_concurrent_envs=4)
        tasks_ep = next(
            r.endpoint for r in app.routes if getattr(r, "path", None) == "/tasks" and "GET" in getattr(r, "methods", set())
        )
        mcp_ep = next(
            r.endpoint for r in app.routes if getattr(r, "path", None) == "/mcp/rpc" and "POST" in getattr(r, "methods", set())
        )

        with self.assertRaises(HTTPException) as ctx_trav:
            tasks_ep(split="../studio/private_data/pro_manual")
        self.assertEqual(ctx_trav.exception.status_code, 400)

        with self.assertRaises(HTTPException) as ctx_miss:
            tasks_ep(split="nonexistent_split_9999")
        self.assertEqual(ctx_miss.exception.status_code, 404)

        import json

        rpc_bytes = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}).encode("utf-8")
        with self.assertRaises(HTTPException) as ctx_mcp_trav:
            app.state.process_mcp_bytes(
                rpc_bytes,
                mcp_session_id=None,
                x_task_id=None,
                x_split="../studio/private_data/pro_manual",
            )
        self.assertEqual(ctx_mcp_trav.exception.status_code, 400)

        with self.assertRaises(HTTPException) as ctx_mcp_miss:
            app.state.process_mcp_bytes(
                rpc_bytes,
                mcp_session_id=None,
                x_task_id=None,
                x_split="nonexistent_split_9999",
            )
        self.assertEqual(ctx_mcp_miss.exception.status_code, 404)

        with self.assertRaises(HTTPException) as ctx_mcp_task:
            app.state.process_mcp_bytes(
                rpc_bytes,
                mcp_session_id=None,
                x_task_id="does_not_exist_task",
                x_split="eval_gold",
            )
        self.assertEqual(ctx_mcp_task.exception.status_code, 404)

    def test_dockerfile_dockerignore_and_pyproject_boundaries(self) -> None:
        dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
        self.assertNotIn("COPY data ./data", dockerfile)
        self.assertIn("COPY data/eval_gold.jsonl ./data/eval_gold.jsonl", dockerfile)

        dockerignore_path = REPO_ROOT / ".dockerignore"
        self.assertTrue(dockerignore_path.exists(), ".dockerignore is missing.")
        dockerignore = dockerignore_path.read_text(encoding="utf-8")
        for pat in ("studio/", "data/pro_*.jsonl", ".env", ".agents/", "eval_outputs/"):
            self.assertIn(pat, dockerignore)

        pyproj_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        if tomllib is not None:
            pyproj = tomllib.loads(pyproj_text)
            pkg_includes = pyproj["tool"]["setuptools"]["packages"]["find"]["include"]
            self.assertEqual(pkg_includes, ["saas_gym*"])
            pkg_data = pyproj["tool"]["setuptools"]["package-data"]["saas_gym"]
            self.assertIn("data/eval_gold.jsonl", pkg_data)
            self.assertIn("world_corpus.json", pkg_data)
            for extra in ("eval", "all"):
                deps = pyproj["project"]["optional-dependencies"][extra]
                self.assertFalse(any(d.startswith("openai") for d in deps), f"Unused openai dep still in [{extra}].")
        else:
            self.assertIn('include = ["saas_gym*"]', pyproj_text)
            self.assertIn("data/eval_gold.jsonl", pyproj_text)
            self.assertIn("world_corpus.json", pyproj_text)
            self.assertNotIn('"openai>=', pyproj_text)


if __name__ == "__main__":
    unittest.main()
