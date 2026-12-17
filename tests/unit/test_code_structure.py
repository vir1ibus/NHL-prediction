import ast
import sqlite3
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "engine")]

from app.backend.api import application
from ice_engine.forecast.runtime.engine import SourceGuard
from ice_engine.forecast.runtime.jobs import Jobs


def project_sources():
    yield from ROOT.glob("*.py")
    for folder in ("app", "config", "docs", "engine", "services", "tests"):
        for path in (ROOT / folder).rglob("*.py"):
            if not path.is_relative_to(ROOT / "app/vendor"):
                yield path


class StructureVisitor(ast.NodeVisitor):
    """Каждое нарушение указываем один раз
    вместе с именами класса и внешней функции."""

    def __init__(self, path):
        self.path = path
        self.scope = []
        self.function_depth = 0
        self.violations = []

    def report(self, node):
        location = f"{self.path}:{node.lineno}"
        self.violations.append(f"{location} {'.'.join(self.scope)} / {type(node).__name__}")

    def visit_ClassDef(self, node):
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    def visit_FunctionDef(self, node):
        self.scope.append(node.name)
        if self.function_depth:
            self.report(node)
        self.function_depth += 1
        self.generic_visit(node)
        self.function_depth -= 1
        self.scope.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Import(self, node):
        if self.function_depth:
            self.report(node)

    visit_ImportFrom = visit_Import


class SourceLayoutTests(unittest.TestCase):
    def test_imports_and_function_definitions(self):
        violations = []
        for path in sorted(project_sources()):
            visitor = StructureVisitor(path.relative_to(ROOT))
            visitor.visit(ast.parse(path.read_bytes(), filename=str(path)))
            violations.extend(visitor.violations)
        self.assertEqual(violations, [])

    def test_visitor_reports_nested_scopes(self):
        visitor = StructureVisitor("example.py")
        source = (
            "import os\n"
            "class Example:\n"
            "    async def read(self):\n"
            "        if ready:\n"
            "            from source import data\n"
            "        def convert():\n"
            "            import math\n"
        )
        visitor.visit(ast.parse(source))
        self.assertEqual(visitor.violations, [
            "example.py:5 Example.read / ImportFrom",
            "example.py:6 Example.read.convert / FunctionDef",
            "example.py:7 Example.read.convert / Import",
        ])


def make_service(label):
    return SimpleNamespace(
        project=ROOT,
        policy={"serving_policy_version": label},
        health=Mock(return_value={"future": {}, "service": label}),
        close=Mock(),
    )


def endpoint(app, path):
    return next(route.endpoint for route in app.routes if route.path == path)


class HandlerTests(unittest.TestCase):
    @patch("app.backend.api.Thread")
    def test_separate_instances_and_read_only_routes(self, thread):
        a, b = make_service("first"), make_service("second")
        first, second = application(a), application(b)
        for app, label in ((first, "first"), (second, "second"), (first, "first")):
            request = SimpleNamespace(state=SimpleNamespace(request_id=label))
            reply = endpoint(app, "/health")(request)
            self.assertEqual(reply["serving_policy_version"], label)
            self.assertEqual(reply["data"]["service"], label)
            self.assertIn(label.encode(), endpoint(app, "/api/match-centre/build")().body)
            self.assertTrue(all(route.methods == {"GET"} for route in app.routes))
            self.assertNotIn("/api/models", {route.path for route in app.routes})
        self.assertEqual(thread.call_count, 2)

    def test_read_permission_is_bound_to_the_source(self):
        first, second = ROOT / "one.sqlite", ROOT / "two.sqlite"
        source = {
            "project": ROOT,
            "game": {"game_id": 1},
            "allow": {first: ["table_a"], second: ["table_b"]},
            "published": {"file": "published.sqlite"},
        }
        guard = SourceGuard(source)
        read_a, read_b = guard.authorizer(first), guard.authorizer(second)
        self.assertEqual(read_a(sqlite3.SQLITE_READ, "table_a", "id", "main", None), sqlite3.SQLITE_OK)
        self.assertEqual(read_b(sqlite3.SQLITE_READ, "table_a", "id", "main", None), sqlite3.SQLITE_DENY)
        self.assertEqual(read_a(sqlite3.SQLITE_ATTACH, None, None, None, None), sqlite3.SQLITE_DENY)
        self.assertEqual(read_b(sqlite3.SQLITE_DETACH, None, None, None, None), sqlite3.SQLITE_DENY)
        with self.assertRaises(PermissionError):
            guard.authorizer(ROOT / "unlisted.sqlite")

    @patch("ice_engine.forecast.runtime.jobs.run_worker")
    def test_cancel_before_start_and_during_calculation(self, worker):
        with TemporaryDirectory() as temp:
            jobs = Jobs(ROOT, Path(temp))
            try:
                jobs.states["first"] = dict(job_id="first", status="PENDING", attempt=1)
                jobs.cancel("first")
                jobs.execute("first", 1, {})
                worker.assert_not_called()
                jobs.states["second"] = dict(job_id="second", status="PENDING", attempt=1,
                                             history=[], path="second")
                self.jobs = jobs
                worker.side_effect = self._cancel_running
                jobs.execute("second", 1, {})
                worker.assert_called_once()
                self.assertEqual(jobs.get("second")["status"], "INTERRUPTED")
                self.assertIsNone(jobs.active)
            finally:
                jobs.close()

    def _cancel_running(self, project, path, task, mode, cancelled, observe):
        self.assertFalse(cancelled())
        self.jobs.cancel("second")
        self.assertTrue(cancelled())
        return {"logical_sha256": "unused"}
