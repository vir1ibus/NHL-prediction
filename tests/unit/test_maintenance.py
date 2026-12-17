import csv
import json
import unittest
from argparse import Namespace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from ice_engine.sources.moneypuck import SyncError
from services import maintenance as jobs, players
from services.maintenance import import_csv, snapshot

SUNDAY = datetime(2026, 12, 20, 16, 30, tzinfo=jobs.MSK)


class WorkerTests(unittest.TestCase):
    @patch.object(jobs.os, "name", "nt")
    def test_windows_shell_is_not_a_worker(self):
        process = Mock()
        process.name.return_value = "CMD.EXE"
        self.assertFalse(jobs._is_worker(process))
        process.name.return_value = "conhost.exe"
        self.assertFalse(jobs._is_worker(process))
        process.name.return_value = "python.exe"
        self.assertTrue(jobs._is_worker(process))


class ClockTests(unittest.TestCase):
    def test_player_history_during_refresh(self):
        with patch.object(players, "version", side_effect=[("calendar",), ("index",)]), \
                patch.object(players, "history", side_effect=[
                    players.SourcesChanged, players.SourcesChanged, {"status": "ok"}]):
            stamp, rows = players.stable_history(Path("."), {}, 8479979, "HOME", True, ("old",))
        self.assertEqual(stamp, ("index",))
        self.assertEqual(rows["status"], "ok")

    def test_history_without_confirmed_games(self):
        begin = datetime(2026, 9, 1, 16, tzinfo=jobs.MSK)
        with TemporaryDirectory() as folder:
            result = jobs.moneypuck.refresh_history(Path(folder), clock=lambda: begin)
            self.assertEqual(result["season"], 2026)
            self.assertFalse(result["games"])

    def test_sunday_is_moscow_time_and_missed_job_is_pending(self):
        state = {"first_start": (SUNDAY - timedelta(days=3)).isoformat()}
        self.assertIsNone(jobs.weekly_due(SUNDAY - timedelta(seconds=1), state))
        self.assertEqual(jobs.weekly_due(SUNDAY.astimezone(timezone.utc), state), SUNDAY)
        self.assertEqual(jobs.weekly_due(SUNDAY + timedelta(days=1), state), SUNDAY)
        state["completed_week"] = SUNDAY.isoformat()
        self.assertIsNone(jobs.weekly_due(SUNDAY + timedelta(days=6), state))
        self.assertEqual(jobs.weekly_due(SUNDAY + timedelta(days=7), state), SUNDAY + timedelta(days=7))

    def test_new_installation_skips_old_slots(self):
        t = SUNDAY + timedelta(days=2)
        self.assertIsNone(jobs.weekly_due(t, {"first_start": t.isoformat()}))

    def test_hourly_checks_include_midnight_and_skip_quarters(self):
        begin = SUNDAY.replace(hour=8, minute=0)
        state = {"publisher_checked": (begin - timedelta(seconds=1)).isoformat(),
                 "money_poll": begin.isoformat()}
        requested = []
        with patch.object(jobs, "sync") as remote, patch.object(jobs, "snapshot") as local:
            for quarter in range(96):
                tick = (begin + quarter * jobs.INTERVAL).astimezone(timezone.utc)
                remote.return_value = dict(season=2026, status="unchanged", checked_at=tick.isoformat())
                local.return_value = dict(season=2026, checked_at=state["publisher_checked"])
                response = jobs.money(Path("."), state, tick, False)
                if response["status"] != "cached":
                    requested.append(tick.astimezone(jobs.MSK))
            self.assertEqual(requested, [begin + timedelta(hours=i) for i in range(24)])
            self.assertEqual(local.call_count, 72)
            self.assertEqual(remote.call_count, 24)
            self.assertTrue(all(call.kwargs == {"min_age_hours": 0} for call in remote.call_args_list))
            self.assertEqual(state["next_money_check"], (begin + timedelta(days=1)).isoformat())

    def test_restart_catches_up_once_and_keeps_next_hour(self):
        t = SUNDAY.replace(hour=8, minute=58)
        state = {"money_poll": t.isoformat(), "publisher_checked": (t - timedelta(hours=3)).isoformat()}
        answer = dict(season=2026, status="unchanged", checked_at=t.isoformat())
        with patch.object(jobs, "sync", return_value=answer) as remote, \
                patch.object(jobs, "snapshot", return_value=answer):
            jobs.money(Path("."), state, t, False)
            self.assertEqual(jobs.money(Path("."), dict(state), t + timedelta(minutes=1), False)["status"], "cached")
            remote.assert_called_once_with(Path("."), min_age_hours=0)
            self.assertFalse(jobs.money_checked(t + timedelta(minutes=2), state))
            jobs.money(Path("."), state, t, True)
            self.assertEqual(remote.call_count, 2)

    def test_failed_or_cached_response_does_not_close_hour(self):
        state = {"publisher_checked": (SUNDAY - timedelta(hours=1)).isoformat()}
        answer = dict(season=2026, status="unchanged", checked_at=SUNDAY.isoformat())
        with patch.object(jobs, "sync", side_effect=[SyncError("offline"), answer | {"status": "fresh"},
                answer | {"checked_at": state["publisher_checked"]}, answer]) as remote:
            for error in (SyncError, ValueError, ValueError):
                with self.assertRaises(error):
                    jobs.money(Path("."), state, SUNDAY, False)
                self.assertFalse(jobs.money_checked(SUNDAY, state))
            jobs.money(Path("."), state, SUNDAY, False)
            self.assertTrue(jobs.money_checked(SUNDAY, state))
            self.assertEqual(remote.call_count, 4)

    def test_sunday_training_needs_the_sixteen_hour_check(self):
        state = {"publisher_checked": (SUNDAY - timedelta(minutes=31)).isoformat()}
        self.assertFalse(jobs.money_checked(SUNDAY, state, since=SUNDAY))
        state["publisher_checked"] = (SUNDAY - timedelta(minutes=30)).isoformat()
        self.assertTrue(jobs.money_checked(SUNDAY, state, since=SUNDAY))
        self.assertTrue(jobs.money_checked(SUNDAY + timedelta(hours=1), state, since=SUNDAY))



class WorkTests(unittest.TestCase):
    def setUp(self):
        holder = TemporaryDirectory(dir=jobs.ROOT / "tests")
        self.addCleanup(holder.cleanup)
        self.project = Path(holder.name)

    def test_long_cycle_immediately_catches_up_at_next_hour(self):
        begin = SUNDAY.replace(hour=23, minute=45)
        end = begin + timedelta(minutes=19)
        with patch.object(jobs, "now", side_effect=[begin, end, end, end]), \
                patch.object(jobs, "run", return_value=0) as run, \
                patch.object(jobs.time, "sleep", side_effect=KeyboardInterrupt) as sleep:
            with self.assertRaises(KeyboardInterrupt):
                jobs.daemon(self.project, Namespace())
        self.assertEqual([x.kwargs["startup"] for x in run.call_args_list], [True, False])
        sleep.assert_called_once_with(11 * 60)

    def _forecast_inputs(self, files, path, stamp):
        doc = {"seasons": {"2026": dict(checked_at=stamp.isoformat(), files=files)}}
        path.write_text(json.dumps(doc), encoding="utf-8")
        return jobs.source_key(self.project)

    def test_same_files_after_hourly_check_do_not_change_forecast_inputs(self):
        path = self.project / "data/moneypuck/current.json"
        path.parent.mkdir(parents=True)
        files = {"by_game/all_teams.csv": dict(sha256="same")}
        with patch.object(jobs.calendar, "load_calendar", return_value={"games": {}}), \
                patch.object(jobs.calendar, "load", return_value={"games": {}}), \
                patch.object(jobs, "now", return_value=SUNDAY):

            first = self._forecast_inputs(files, path, SUNDAY)
            self.assertEqual(first, self._forecast_inputs(files, path, SUNDAY + timedelta(hours=1)))
            files["by_game/all_teams.csv"]["sha256"] = "changed"
            self.assertNotEqual(first, self._forecast_inputs(files, path, SUNDAY + timedelta(hours=1)))

    def test_startup_and_unchanged_do_not_run_models(self):
        with patch.object(jobs, "ROOT", self.project), patch.object(jobs, "now", return_value=SUNDAY), \
                patch.object(jobs, "source_key", return_value="source1"), \
                patch.object(jobs.Run, "update", return_value=True), patch.object(jobs, "process") as call:
            state = jobs.Run(self.project, "daemon")
            state.schedule["publisher_checked"] = SUNDAY.isoformat()
            state.save()
            args = Namespace(command="daemon", local=False, workers=12, game_id=None)
            self.assertEqual(jobs.run(self.project, args, startup=True), 0)
            call.assert_not_called()
            state = jobs.Run(self.project, "daemon")
            state.schedule["completed_week"] = SUNDAY.isoformat()
            state.save()
            self.assertEqual(jobs.run(self.project, args), 0)
            call.assert_not_called()

    def test_weekly_waits_for_data_and_retries_publication_not_training(self):
        args = Namespace(command="daemon", local=False, workers=12, game_id=None)
        with patch.object(jobs, "now", return_value=SUNDAY), patch.object(jobs, "source_key", return_value="s"), \
                patch.object(jobs.Run, "update", return_value=True), patch.object(jobs, "process") as call:
            self.assertEqual(jobs.run(self.project, args), 0)
            call.assert_not_called()
            state = jobs.Run(self.project, "daemon")
            state.schedule["publisher_checked"] = SUNDAY.isoformat()
            state.save()
            call.side_effect = [{"state": "REVIEW"}, RuntimeError("interrupted"), {"published": 1}, {}]
            self.assertEqual(jobs.run(self.project, args), 1)
            self.assertEqual(jobs.run(self.project, args), 0)
            self.assertEqual([x.args[1][1] for x in call.call_args_list],
                             ["services.weekly_training", "services.refresh",
                              "services.refresh", "player-index"])
            self.assertIn("--new-only", call.call_args_list[1].args[1])

    def test_update_refresh_does_not_train(self):
        with patch.object(jobs, "ROOT", self.project), patch.object(jobs, "source_key", return_value="s"), \
                patch.object(jobs.Run, "update", return_value=True), patch.object(jobs, "process", return_value={}) as call:
            self.assertEqual(jobs.main(["update"]), 0)
            call.assert_not_called()
            self.assertEqual(jobs.main(["update", "--refresh"]), 0)
            self.assertEqual(call.call_args_list[0].args[1], ["-m", "services.refresh", "--workers", "12"])

    def test_limited_local_pass_does_not_download_or_publish(self):
        with patch.object(jobs, "ROOT", self.project), patch.object(jobs, "snapshot", return_value={}) as raw, \
                patch.object(jobs.Run, "update") as remote, patch.object(jobs, "source_key", return_value="s"), \
                patch.object(jobs, "process", return_value={}) as call:
            self.assertEqual(jobs.main(["cycle", "--local", "--game-id", "123", "--workers", "1"]), 0)
            remote.assert_not_called()
            raw.assert_called_once_with(self.project, rebuild=True)
            self.assertEqual(call.call_args_list[0].args[1], ["-m", "services.weekly_training", "--smoke"])
            self.assertEqual(call.call_args_list[1].args[1],
                             ["-m", "services.refresh", "--workers", "1", "--game-id", "123", "--replay"])
            for name in ("performance", "training_history", "forecast_history"):
                with (self.project / "runtime/logs" / (name + ".csv")).open(encoding="utf-8") as stream:
                    records = list(csv.DictReader(stream))
                self.assertTrue(records)
                self.assertGreater(int(records[0]["peak_rss_bytes"]), 0)
                self.assertIn("cpu_seconds", records[0])

    def test_force_requires_fresh_inputs_and_publication(self):
        cmd = ["-m", "services.refresh", "--game-id", "123", "--force"]
        with patch.object(jobs, "snapshot", return_value={"checked_at": SUNDAY.isoformat()}), \
                patch.object(jobs, "now", return_value=SUNDAY), patch.object(jobs, "calendar_age", return_value=1021):
            with self.assertRaisesRegex(ValueError, "SCHEDULE_CHECK_REQUIRED"):
                jobs.process(self.project, cmd, monitor=None)
        with self.assertRaisesRegex(ValueError, "PUBLISH_INCOMPLETE"):
            jobs.receipt(self.project, cmd, json.dumps({"ok": True, "mode": "apply", "published": 0}))

    def test_single_publication_passes_verified_training_run_only_to_forecast(self):
        with patch.object(jobs, "ROOT", self.project), patch.object(jobs, "snapshot", return_value={}), \
                patch.object(jobs, "source_key", return_value="s"), patch.object(jobs, "process") as call:
            call.side_effect = [{"run": "one", "state": "SMOKE"}, {"published": 1}, {}]
            self.assertEqual(jobs.main(["cycle", "--local", "--publish", "--game-id", "123"]), 0)
            self.assertEqual([x.kwargs.get("replay_run") for x in call.call_args_list], [None, "one", None])
            self.assertIn("--force", call.call_args_list[1].args[1])

    def test_smoke_receipt_must_match_saved_report(self):
        report = self.project / "report.json"
        report.write_text(json.dumps({"state": "SMOKE", "run": "one"}), encoding="utf-8")
        data = dict(state="SMOKE", run="one", report=report.name, sha256=jobs.file_hash(report))
        cmd = ["-m", "services.weekly_training", "--smoke"]
        self.assertEqual(jobs.receipt(self.project, cmd, json.dumps(data))["state"], "SMOKE")
        report.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "WEEKLY_REPORT_MISMATCH"):
            jobs.receipt(self.project, cmd, json.dumps(data))

    def _load_table(self, key, *rows):
        path = self.project / "csv" / key
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)

    def test_import_rebuild_and_reject_corrupt_input(self):
        self._load_table("allPlayersLookup.csv", ["playerId", "name", "position"], ["1", "A", "C"])
        self._load_table("by_game/all_teams.csv",
              "gameId team season opposingTeam home_or_away situation gameDate goalsFor goalsAgainst shotsOnGoalFor shotsOnGoalAgainst iceTime".split(),
              [2026020001, "BOS", 2026, "STL", "HOME", "all", 20261016, 1, 0, 3, 0, 3600],
              [2026020001, "STL", 2026, "BOS", "AWAY", "all", 20261016, 0, 1, 0, 3, 3600])
        self._load_table("shots/shots_2026.csv", "game_id season period event team homeTeamCode awayTeamCode".split(),
              *[[2026020001, 2026, n, "SHOT" if n < 3 else "GOAL", "HOME", "BOS", "STL"] for n in (1, 2, 3)])
        for family in ("skaters", "goalies", "lines", "teams"):
            key = {"lines": "lineId", "teams": "team"}.get(family, "playerId")
            if family != "teams":
                self._load_table(f"by_game/{family.title()}_2026.csv",
                      "season name situation gameId gameDate home_or_away playerTeam opposingTeam".split() + [key],
                      [2026, "A", "all", 2026020001, 20261016, "HOME", "BOS", "STL", 1])
            fields = list(dict.fromkeys(["season", "name", "situation", "team", "games_played", key]))
            self._load_table(f"by_season/{family}_2026_2027.csv", fields, [2026, "A", "all", "BOS", 1, 1][:len(fields)])
        result = import_csv(self.project, "csv", 2026)
        self.assertEqual(result["games"], 1)
        self.assertEqual(len(result["changed"]), 11)
        self.assertEqual(snapshot(self.project, rebuild=True)["source_sha256"], result["source_sha256"])
        self.assertEqual(import_csv(self.project, "csv", 2026)["changed"], [])
        self._load_table("by_game/Goalies_2026.csv", ["bad"])
        with self.assertRaises(SyncError):
            import_csv(self.project, "csv", 2026)
        self.assertEqual(snapshot(self.project, rebuild=True)["source_sha256"], result["source_sha256"])
