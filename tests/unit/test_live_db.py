import gzip
import json
import sys
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from functools import partial
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "engine")]


from app.backend import database
from engine.goalies import upcoming as gu
from ice_engine.core.files import json_bytes
from services import releases as live_store
from services import players
from services import releases as selection
from services import worker
from services.fixtures import revision
from services.pipeline.import_forecasts import selected
from services.refresh import pair_ok
from services.releases import STORE, Reader


class LiveDatabaseTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory(dir=ROOT / "tests")
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.store = self.root / STORE
        self.store.mkdir(parents=True)

    def test_only_selected_publications(self):
        job = dict(kind="detail", status="published")
        entry = dict(jobs={"a": job, "b": job | {"old": True}}, published=["a", "b"], target={"detail": "a"})
        self.assertEqual(list(selected(entry)), [job])
        job.update(status="expired")
        self.assertEqual(list(selected(entry)), [])

    def checkpoint(self, t, finish):
        game = dict(game_id=1, state="FUT", schedule_state="OK", team_resolution="known",
                    start_time_utc=(t + timedelta(minutes=5)).isoformat())
        schedule = dict(games={"1": dict(at=t.isoformat(), game=game, page=1)},
                        coverage=dict(imported_at=t.isoformat()))
        doc = dict(game_id=1, identity=game, kind="outcome", job_key="k")
        version = worker._write_object(self.store, doc)
        job = dict(key="k", kind="outcome", revision=revision(game), last_attempt_at=t.isoformat())
        index = dict(games={"1": dict(published=[], jobs={"k": job})})
        stamps = iter((t, finish, finish))
        with patch.object(worker, "load_calendar", return_value=schedule):
            worker._checkpoint(self.root, self.store, index, [("1", job, version)], schedule, None,
                               lambda: next(stamps))
        return job, version, doc

    def _verify_card(self, saved, root, rows):
        self.assertFalse((self.store / "current.json").exists())
        saved(root, rows)

    def test_card_saved_before_switch(self):
        now = datetime.now(timezone.utc)
        saved = database.save

        verify = partial(self._verify_card, saved)

        with patch.object(database, "save", side_effect=verify):
            job, version, doc = self.checkpoint(now, now)
        self.assertEqual(job["status"], "published")
        self.assertFalse((self.store / "objects").exists())
        self.assertEqual(database.fetch(self.root, "live", version), json_bytes(doc))
        reader = Reader(self.root, calendar={})
        self.assertEqual(reader.index["games"]["1"]["published"], ["k"])
        self.assertEqual(reader.object(job["receipt"]), doc | job["receipt"])
        with closing(database.connect(self.root, write=True)) as db, db:
            db.execute("UPDATE forecasts SET payload=?", (b"{}",))
        with self.assertRaises(ValueError):
            reader.object(job["receipt"])

    def test_write_failure_preserves_pointer(self):
        pointer = self.store / "current.json"
        pointer.write_bytes(b"{}")
        now = datetime.now(timezone.utc)
        with patch.object(database, "save", side_effect=OSError("test")), self.assertRaises(OSError):
            self.checkpoint(now, now)
        self.assertEqual(pointer.read_bytes(), b"{}")

    def test_late_commit_not_visible(self):
        now = datetime.now(timezone.utc)
        job, _, _ = self.checkpoint(now, now + timedelta(minutes=6))
        self.assertEqual(job["status"], "expired")
        self.assertEqual(Reader(self.root, calendar={}).index["games"]["1"]["published"], [])

    # Берём один готовый выпуск. Для теста достаточно его данных
    # без копирования полных файлов и повторного расчёта
    def test_personal_and_goalies_without_archive(self):
        source = Reader(ROOT)
        for key, entry in source.index["games"].items():
            job = next((row for row in selected(entry) if row["kind"] == "detail"), None)
            if not job:
                continue
            game_id = int(key)
            game = source.calendar["games"].get(key, {}).get("game", {})
            if not game or revision(game) != job["revision"]:
                continue
            version = job["receipt"]["release_id"]
            saved_card = gu.card_bytes(ROOT, game_id, version)
            if saved_card and source.has_object(version) and not json.loads(saved_card).get("weekly_run"):
                break
        else:
            self.skipTest("Нет контрольного выпуска с закреплёнными параметрами")
        receipt = job["receipt"]
        rows = live_store.records(source, game_id, job, goalie_records=gu.records)
        with patch.object(selection, "_cached", return_value=None):
            fresh = live_store.records(source, game_id, job, sha256(saved_card).hexdigest(), goalie_records=gu.records)
        self.assertEqual(rows, fresh)
        with self.assertRaisesRegex(ValueError, "R1_RELEASE_HASH"):
            live_store.records(source, game_id, job, "0" * 64, goalie_records=gu.records)
        database.save(self.root, rows)
        database.save(self.root, rows)
        raw = database.fetch(ROOT, "live", version, gid=game_id)
        self.assertEqual(database.fetch(self.root, "live", version), raw)
        doc = json.loads(gzip.decompress(raw)) | receipt
        game = game | dict(state="FUT", actual_start_time_utc=None)
        for file in (doc["calculation_recipe"]["file"], gu.OUTPUT / "protocol.json.gz"):
            target = self.root / file
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT / file).read_bytes())
        reader = Reader(self.root, calendar=dict(games={str(game_id): dict(game=game)}),
                        index=dict(games={str(game_id): entry}), policy=source.policy,
                        at=datetime.fromisoformat(receipt["issued_at"]) + timedelta(seconds=1))
        self.assertTrue(reader.has_object(version))
        self.assertFalse(reader.object_path(version).exists())
        with patch.object(reader, "object", side_effect=AssertionError("Полный объект не требуется")):
            summary, meta, ok = selection.validated(reader, receipt, False)
            self.assertTrue(ok and meta["input_verified"])
            self.assertEqual(summary["forecast"]["regulation_outcomes"], doc["forecast"]["regulation_outcomes"])
            roster = gu.view(self.root, game_id, version, "roster", None, None, None, None, reader)
        self.assertEqual(selection.validated(reader, receipt, True)[0], doc)
        card = gu.load(self.root, doc)
        self.assertEqual(card, json.loads(saved_card))
        self.assertEqual(roster["goalies"], card["goalies"])
        player_id = next(row["player_id"] for row in card["goalies"] if (row["player_id"] or 0) > 0)
        matches = list(players.goalie_matches(self.root, reader, player_id))
        self.assertEqual([row[3] for row in matches], [version])
        (self.root / players.DIRECTORY).mkdir(parents=True)
        with players.database(self.root, write=True) as db, db:
            players.rebuild_candidates(db, reader, {game_id: game})
            saved_ids = {row[0] for row in db.execute("SELECT pid FROM candidates")}
            self.assertEqual(saved_ids, {row["player_id"] for row in doc["players"] if (row["player_id"] or 0) > 0})
        self.assertEqual(gu.sample_bytes(self.root, card), gu.sample_bytes(ROOT, card))
        for key in card["objects"].values():
            self.assertEqual(gu.metric_bytes(self.root, game_id, version, key), gu.metric_bytes(ROOT, game_id, version, key))
        status = dict(status="READY", version=version, sha256=sha256(saved_card).hexdigest())
        self.assertTrue(pair_ok(self.root, game, receipt, status, reader))
        with closing(database.connect(self.root, write=True)) as db, db:
            db.execute("DELETE FROM forecasts WHERE kind='live_r1' AND part='sample'")
        self.assertFalse(pair_ok(self.root, game, receipt, status, reader))
        (self.root / doc["calculation_recipe"]["file"]).write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "PACKET_CHANGED"):
            selection.validated(reader, receipt, False)


if __name__ == "__main__":
    unittest.main()
