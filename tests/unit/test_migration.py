from contextlib import closing
from pathlib import Path
import socket
import sqlite3
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "engine")]

from services import results
from engine.goalies.clock import seconds
from services.players import names, names_version, normalize
from services.refresh import differences, explain, source_versions
from ice_engine.core.state import SERIES, TABLES, inside
from ice_engine.forecast.runtime.compute import PreparedGuard
from ice_engine.forecast.runtime.projection import counts
from ice_engine.recovery.store import reader
from services.pipeline.import_forecasts import arguments


class MigrationTests(unittest.TestCase):
    def test_player_index_inputs(self):
        self.assertRegex(names_version(), r"^[0-9a-f]{64}$")
        aliases = names(8471214, "Alex Ovechkin", "Александр Овечкин")["search"]
        for term in ("Ovechkin", "Овечкин"):
            self.assertIn(normalize(term), aliases)

    def test_paths(self):
        old = f"artifacts/{SERIES}/team/objects/x.sqlite"
        target = ROOT / TABLES / "team/objects/x.sqlite"
        self.assertEqual(inside(ROOT, old), target)
        self.assertEqual(inside(ROOT, ROOT / old), target)
        self.assertEqual(inside(ROOT, target), target)
        self.assertEqual(inside(ROOT, "artifacts/goalies/x"), ROOT / "models/goalies/x")
        with self.assertRaises(ValueError):
            inside(ROOT, f"artifacts/{SERIES}/../goalies/x")

    def test_archive_arguments(self):
        args = arguments(["archive", "--workers", "12"])
        legacy = arguments(["history", "history", "personal", "goalies", "--workers", "12"])
        self.assertEqual(args.kind, legacy.kind)
        self.assertEqual(args.workers, 12)
        self.assertEqual(arguments(["archive", "personal", "personal"]).kind, ["personal"])
        self.assertEqual(arguments(["live"]).source, "live")

    def test_forecast_guard(self):
        with TemporaryDirectory(dir=ROOT / "tests") as folder:
            root = Path(folder)
            path = root / "inputs.sqlite"
            with closing(sqlite3.connect(path)) as db:
                db.executescript("CREATE TABLE pregame(x); INSERT INTO pregame VALUES(1); CREATE TABLE final(x);")
            task = dict(game=dict(game_id=123), allow={path.name: dict(tables=["pregame"])})
            guard = PreparedGuard(root, task)
            with guard.active():
                with closing(reader(path)) as db:
                    self.assertEqual(db.execute("SELECT x FROM pregame").fetchone()[0], 1)
                    with self.assertRaises(sqlite3.DatabaseError):
                        db.execute("SELECT x FROM final").fetchall()
                    with self.assertRaises(sqlite3.DatabaseError):
                        db.execute("ATTACH ':memory:' AS other")
                with self.assertRaises(PermissionError):
                    reader(root / "absent.sqlite")
                with self.assertRaises(PermissionError):
                    sqlite3.connect(path)
                with self.assertRaises(PermissionError), socket.socket() as sock:
                    sock.connect(("127.0.0.1", 0))
            self.assertEqual(guard.network_attempts, 1)
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(db.execute("SELECT x FROM final").fetchall(), [])

    def test_roster_and_clock(self):
        self.assertEqual(normalize("Šimek"), normalize("Simek"))
        self.assertNotEqual(normalize("Й"), normalize("И"))
        self.assertIsNone(seconds("12:72"))
        with self.assertRaises(ValueError):
            results.shift_seconds("bad")
        self.assertEqual(counts(np.empty((4, 0), dtype=int), 3).shape, (3, 0))

    def test_change_details(self):
        game = dict(date="2026-12-19", home="A", away="B")
        old = dict(model="v1", revision="r0", teams={"A": "a", "B": "b"},
                   sources={"A": {"moneypuck_shots": "s1", "profile": "p"}})
        versions = {"A": {"moneypuck_shots": "s2", "profile": "p"}, "B": {}, "C": {}}
        new = dict(model="v2", revision="r1", teams={"A": "x", "B": "b"})
        details = explain(game, differences(old, new), old, new, versions, None, None)
        self.assertEqual({row["source"] for row in details}, {"model", "schedule", "moneypuck_shots"})
        shot = next(row for row in details if row["team"] == "A")
        self.assertEqual((shot["date"], shot["before"], shot["after"]), (game["date"], "s1", "s2"))
        self.assertEqual(set(source_versions(game, versions)), {"A", "B"})
        self.assertEqual(differences(old, old | {"sources": versions}), [])

    def test_legacy_reason(self):
        details = explain(dict(date="2026-12-19"), ["TEAM/A"], {"teams": {"A": "first"}},
                          {"teams": {"A": "second"}}, {}, None, None)
        self.assertEqual(details[0]["source"], "team_inputs")
        self.assertEqual(details[0]["before"], "first")
