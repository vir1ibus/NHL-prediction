from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from services import refresh
from services import pregame as dated_replay
from services import pregame
from services.refresh import differences, final_games, signature
from services.refresh import _commit, selected_entry


NOW = datetime(2026, 12, 17, tzinfo=timezone.utc)


def fixture(gid, home, away):
    return dict(game_id=gid, home=home, away=away, game_type=2, season=2026, date="2026-12-19",
                state="FUT", schedule_state="OK", start_time_utc="2026-12-19T22:00:00Z",
                team_resolution="known")


class RefreshTests(unittest.TestCase):
    def setUp(self):
        self.games = [fixture(1, "BOS", "STL"), fixture(2, "LAK", "NYR"), fixture(3, "STL", "LAK")]
        self.keys = {"BOS": "a", "STL": "b", "LAK": "c", "NYR": "d"}
        self.before = [signature(x, self.keys, "v1") for x in self.games]

    def changed(self, keys, model="v1"):
        return [differences(old, signature(game, keys, model))
                for old, game in zip(self.before, self.games, strict=True)]

    def test_release_history_after_source_edit(self):
        state, versions = object(), {"role": "v1"}
        calendar = dict(forecast_by_day={"2026-04-16": []}, calendar=2624, source_versions=versions)
        meta = dict(source_sha256=dated_replay.OUTER_SHA, conversion_source=dated_replay.CLOSING_RATES,
                    max_archive_day="2026-04-16", reviewed_matches=2624, versions=versions, model_state={"rate": "a"})
        with TemporaryDirectory() as tmp, patch.object(dated_replay, "frozen_calendar", return_value=calendar), \
                patch.object(dated_replay, "load_closed", return_value=(state, meta)) as load, \
                patch.object(dated_replay.timeline, "checkpoints", return_value=meta["model_state"]):
            directory = Path(tmp) / dated_replay.WORK / "history"
            directory.mkdir(parents=True)
            saved = directory / (dated_replay.RELEASE_HISTORY + ".json.gz")
            saved.write_bytes(b"saved")
            with patch.object(dated_replay, "RELEASE_HISTORY_SHA", dated_replay.file_hash(saved)):
                self.assertEqual(dated_replay.replay(tmp), (state, meta))
                load.assert_called_once_with(saved.resolve(), saved.resolve().with_suffix("").with_suffix(".npz"))
                meta["max_archive_day"] = "2026-04-17"
                with self.assertRaisesRegex(dated_replay.InputError, "HISTORICAL_CHECKPOINT_MISMATCH"):
                    dated_replay.replay(tmp)
                saved.write_bytes(b"changed")
                with self.assertRaisesRegex(dated_replay.InputError, "HISTORICAL_CHECKPOINT_CHANGED"):
                    dated_replay.replay(tmp)

    def test_only_affected_club(self):
        self.assertEqual(self.changed(self.keys), [[], [], []])
        self.assertEqual(self.changed(self.keys | {"STL": "e"}), [["TEAM/STL"], [], ["TEAM/STL"]])

    def test_monthly_fit_matches_history_and_cutoff(self):
        state = {"rate": "a"}
        coeff = {"date": "2026-10-01"}
        for field, key in zip(pregame.FIT_FIELDS, pregame.FIT_BOUNDS, strict=True):
            coeff[field] = {key: "2026-09-30"}
        receipt = dict(cutoff=coeff["date"], fit={}, state=state, max_fact_by_component=pregame.dates_of_fit(coeff))
        with TemporaryDirectory() as tmp, patch.object(pregame, "checked"), \
                patch.object(pregame, "documents", return_value=[coeff]):
            root = Path(tmp)
            path = root / pregame.WORK / "runtime/current.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"proof": {"fit_receipts": {"2026-10": receipt}}}), encoding="utf-8")
            self.assertEqual(pregame._saved_monthly_fit(root, "2026-10", state), (receipt, coeff))
            for month, history in (("2026-09", state), ("2026-10", {"rate": "b"})):
                with self.assertRaisesRegex(pregame.InputError, "WEEKLY_FIT_REQUIRED"):
                    pregame._saved_monthly_fit(root, month, history)
            coeff["time"]["max_fact"] = "2026-10-01"
            with self.assertRaisesRegex(pregame.InputError, "INVALID_WEEKLY_CUTOFF"):
                pregame._saved_monthly_fit(root, "2026-10", state)

    def test_model_invalidates_all_future(self):
        self.assertEqual(self.changed(self.keys, "v2"), [["MODEL"]] * 3)

    def test_schedule_change_only_one_fixture(self):
        self.games[0]["start_time_utc"] = "2026-12-20T01:00:00Z"
        self.assertEqual(self.changed(self.keys), [["SCHEDULE"], [], []])

    def test_registration_not_training_data(self):
        game = self.games[0] | dict(state="FINAL", date="2026-12-15", last_period_type="REG", final_score=[3, 0])
        source = {"games": {"1": dict(game=game, at="date1")}}
        before = final_games(source, "2026-12-17")
        source["games"]["1"]["at"] = "date2"
        self.assertEqual(before, final_games(source, "2026-12-17"))
        self.assertEqual(final_games(source, "2026-12-15"), {})
        game["final_score"] = [3, 1]
        self.assertNotEqual(before, final_games(source, "2026-12-17"))

    def test_force_cannot_use_started_game(self):
        self.games[0]["state"] = "FINAL"
        self.games[1]["actual_start_time_utc"] = "2026-12-16T22:00:00Z"
        table = dict(games={str(x["game_id"]): {"game": x} for x in self.games})
        self.assertEqual(set(refresh.eligible(table, NOW, [])), {"3"})
        for game_id in (1, 2, 4):
            with self.assertRaisesRegex(ValueError, "NOT_ELIGIBLE"):
                refresh.eligible(table, NOW, [game_id])

    def test_worker_limit_and_explicit_scope(self):
        self.assertEqual(refresh.arguments([]).workers, 12)
        with patch("sys.stderr"):
            for arguments in (["--workers", "13"], ["--workers", "0"], ["--replay"],
                              ["--force"], ["--plan", "--force", "--game-id", "1"], ["--catch-up"],
                              ["--new-only", "--initialize"]):
                with self.assertRaises(SystemExit):
                    refresh.arguments(arguments)

    def test_import_never_masks_pending_manual_refresh(self):
        desired = signature(self.games[0], self.keys, "v1")
        context = dict(HOME={"sha256": "a"}, AWAY={"sha256": "earlier"})
        entry = dict(target={"detail": "k"}, jobs={"k": {"input_context": context}})
        profiles = {club: dict(sha256=key) for club, key in self.keys.items()}
        observed = refresh.import_pair(entry, self.games[0], profiles, desired, {"release_id": "old"})
        self.assertEqual(refresh.stale_reasons(observed, False), ["STALE_PROFILE/STL"])
        self.assertEqual(refresh.stale_reasons(observed, True), [])
        self.assertEqual(differences(observed, desired | {"model": "v2"}), ["MODEL"])
        self.assertEqual(differences(observed, desired), [])

    def test_select_only_new_receipt(self):
        entry = dict(state="ELIGIBLE", target={"detail": "old"}, published=["old"],
                     revisions={"a": {}, "b": {}}, jobs={"old": {"receipt": {"release_id": "old"}}})
        new = selected_entry(entry, {"key": "new", "revision": "b"})
        self.assertEqual(new["target"], {"detail": "new"})
        self.assertEqual(new["published"], ["new"])
        self.assertEqual(set(new["jobs"]), {"new"})
        self.assertNotIn("archive_sha256", new)

    def test_revision_changed_before_commit(self):
        fixture1 = self.games[0]
        finals = {"STL": "original"}
        errors, ledger, index = {}, {}, {"games": {}}
        with (patch("services.refresh.load_calendar", return_value={"games": {}}),
              patch("services.refresh.worker._checkpoint") as writer):
            result = _commit(None, None, ledger, index, {}, [("1", {}, {})], {}, None, None,
                             {"1": signature(fixture1, self.keys, "v1")}, finals, errors)
        writer.assert_not_called()
        self.assertEqual((result, ledger, index["games"]), ({}, {}, {}))
        self.assertIn("1", errors)

    def test_pair_commit_and_failed_replacement(self):
        game = self.games[0]
        stamp = signature(game, self.keys, "v1")
        for admit in (False, True):
            with self.subTest(admit=admit), TemporaryDirectory(dir=Path(__file__).parent) as tmp:
                root = Path(tmp) / "ICE_EDGE"
                state = root / refresh.STATE
                state.parent.mkdir(parents=True)
                (root / refresh.STORE).mkdir(parents=True)
                (root / "models/goalies/upcoming").mkdir(parents=True)
                log, ledger, errors = {}, {}, {}
                previous = dict(published=["old"])
                index = {"games": {"1": previous}}
                job = dict(key="new", revision="v", status="published" if admit else "retry")
                entry = dict(state="ELIGIBLE", revisions={"v": {}}, jobs={"new": job})
                current = {"games": {"1": {"game": game}}}
                if admit:
                    job["receipt"] = {"release_id": "release"}
                with (patch("services.refresh.load_calendar", return_value=current),
                      patch("services.refresh.worker._checkpoint")):
                    finished = _commit(root, state, ledger, index, log, [("1", job, {"detail": "release"})],
                                       {"1": (entry, "r1_sha")}, b"", SimpleNamespace(version="policy"),
                                       {"1": stamp}, {}, errors)
                self.assertEqual(bool(finished), admit)
                self.assertEqual(list(Path(tmp).iterdir()), [root])
                self.assertFalse((state.parent / "archive").exists())
                if admit:
                    self.assertEqual(log["1"]["sha256"], "r1_sha")
                    self.assertEqual(log["1"]["version"], ledger["1"]["release_id"])
                    self.assertEqual(index["games"]["1"]["published"], ["new"])
                    self.assertEqual(json.loads(state.read_bytes()), ledger)
                else:
                    self.assertEqual(index["games"]["1"], previous)
                    self.assertFalse(ledger or log or state.is_file())

    def test_job_revision_and_binding(self):
        game = self.games[0]
        row = dict(target={"detail": "k"}, published=["k"], jobs={"k": dict(
            status="published", kind="detail", revision=refresh.revision(game), key="k",
            receipt={"release_id": "v1"})})
        index = {"games": {"1": row}}
        self.assertEqual(refresh.published(index, "1", game), {"release_id": "v1"})
        self.assertIsNone(refresh.published(index, "1", game | {"away": "LAK"}))
        row["published"].clear()
        self.assertIsNone(refresh.published(index, "1", game))


if __name__ == "__main__":
    unittest.main()
