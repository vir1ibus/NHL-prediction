from contextlib import closing
from pathlib import Path
import tempfile
import unittest

from app.backend import database


class CurrentOnly(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "copy"
        self.parts = {"live": ("card", "summary", "roster", "meta", "team", "player/HOME/1"),
                      "live_r1": ("card", "sample", "score"), "history": ("meta",)}
        database.save(self.root, [(kind, game_id, v, part, v.encode()) for game_id in (1, 2)
                      for kind, parts in self.parts.items() for part in parts for v in ("new", "old")])

    def versions(self):
        with closing(database.connect(self.root)) as db:
            return set(db.execute("SELECT DISTINCT game_id,kind,version FROM forecasts"))

    def test_replace_pair_without_extra_directory(self):
        before = self.versions()
        database.retain_current(self.root, {"1": "new"})
        database.retain_current(self.root, {"1": "new"})
        self.assertEqual(self.versions(), before - {(1,"live","old"), (1,"live_r1","old")})
        self.assertEqual(list(self.root.parent.iterdir()), [self.root])

    def test_incomplete_pair_rolls_back_whole_batch(self):
        with closing(database.connect(self.root, write=True)) as db, db:
            db.execute("DELETE FROM forecasts WHERE game_id=2 AND version='new' AND part='score'")
        before = self.versions()
        with self.assertRaises(ValueError):
            database.retain_current(self.root, {"1": "new", "2": "new"})
        self.assertEqual(self.versions(), before)
