import gzip
import sqlite3
import sys
import unittest
from contextlib import closing
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "engine")]


from app.backend import database
from app.backend.assembly import archive_rows, restored
from config.paths import CALENDAR
from engine.goalies.samples import score, score_bytes
from ice_engine.ratings import _latest_receipt, _receipt_paths


class ForecastStorageTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(dir=ROOT / "runtime")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        database.save(self.root, [("live", 1, "v", "card", b"one")])

    def test_request_lifetime(self):
        with database.read_session(self.root) as db:
            with database.read_session(self.root) as nested:
                self.assertIs(db, nested)
                self.assertEqual(database.fetch(self.root, "live", "v"), b"one")
            with self.assertRaises(sqlite3.OperationalError):
                db.execute("CREATE TABLE forbidden (x)")
        with self.assertRaises(sqlite3.ProgrammingError):
            db.execute("SELECT 1")

    def test_failed_transaction(self):
        with self.assertRaises(ValueError):
            database.save(self.root, [("live", 1, "v", "roster", b"new"), ("live", 1, "v", "card", b"changed")])
        self.assertIsNone(database.fetch(self.root, "live", "v", part="roster"))
        self.assertEqual(database.fetch(self.root, "live", "v"), b"one")

    def test_original_gzip(self):
        raw = b'{"game_id":1,"goalies":[],"stats":{},"unrepresented_score_mass":0,"version":"x"}'
        original = gzip.compress(raw, mtime=42)
        database.save(self.root, archive_rows("goalies", 1, "x", raw, original))
        self.assertEqual(restored(self.root, "goalies", 1, "x", packed=True), original)
        with self.assertRaises(ValueError):
            restored(self.root, "goalies", 1, "x", expected="0" * 64)

    def test_history_round_trip(self):
        with closing(sqlite3.connect((ROOT / CALENDAR).as_uri() + "?mode=ro", uri=True)) as db:
            game_id, version = db.execute("SELECT gid,release_id FROM releases ORDER BY gid LIMIT 1").fetchone()
        raw = restored(ROOT, "history", game_id, version)
        self.assertEqual(sha256(raw).hexdigest(), version)
        rows = archive_rows("history", game_id, version, raw)
        self.assertTrue(any(row[3] == "residual" for row in rows))
        database.save(self.root, rows)
        self.assertEqual(restored(self.root, "history", game_id, version), raw)

    def test_goalie_scores(self):
        data = np.array([[0., .1], [.2, .7]], dtype="<f8")
        target = BytesIO()
        np.savez_compressed(target, score=data, version="v")
        raw = target.getvalue()
        with self.assertRaises(ValueError):
            score_bytes(raw, "different")
        database.save(self.root, [("live_r1", 1, "v", "score", score_bytes(raw, "v")),
                                  ("live_r1", 1, "v", "sample", raw)])
        card = dict(gid=1, version="v", sample_sha256=sha256(raw).hexdigest())
        retrieved = score(self.root, card, "live_r1")
        self.assertEqual((retrieved.dtype, retrieved.shape, retrieved.tobytes()), (data.dtype, data.shape, data.tobytes()))
        with self.assertRaises(ValueError):
            score(self.root, card | dict(sample_sha256="changed"), "live_r1")

    def test_elo_revisions(self):
        path = self.root / "data/forecasts/elo/1-match.json"
        database.save(self.root, [("elo", 1, path.stem, name, b"{}") for name in ("card", "00000010", "00000002")])
        self.assertEqual([x.stem for x in _receipt_paths(path)], ["1-match", "00000002", "00000010"])
        self.assertEqual(_latest_receipt(path).stem, "00000010")
        self.assertFalse(path.exists())
