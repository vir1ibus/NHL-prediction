from contextlib import closing
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import sqlite3
import zlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "engine")]

from services import moneypuck as money_daily
from services import results
from services.maintenance import due_money_seasons
from ice_engine.sources.moneypuck import TEAMS


class MoneyResultsTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory(dir=ROOT / "tests")
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.store = self.root / "data/moneypuck"
        (self.store / "objects").mkdir(parents=True)
        self.gid = 2024020965
        self.ot = 2024020966
        self.publish()

    def publish(self, *, shots=34, player_shots=6, omit_second=False, opponent="NSH"):
        teams = (
            "gameId,season,gameDate,team,opposingTeam,home_or_away,situation,iceTime,goalsFor,shotsOnGoalFor\n"
            f"2024020965,2024,20250302,NYR,{opponent},HOME,all,3600,4,34\n"
            f"2024020965,2024,20250302,{opponent},NYR,AWAY,all,3600,0,{shots}\n"
        )
        if not omit_second:
            teams += (
                "2024020966,2024,20250302,DAL,TOR,HOME,all,3750,2,4\n"
                "2024020966,2024,20250302,TOR,DAL,AWAY,all,3750,1,1\n"
            )
        common = "gameId,gameDate,playerId,playerTeam,opposingTeam,home_or_away,name,position,situation,icetime,"
        data = {
            TEAMS: teams,
            "by_game/Skaters_2024.csv": common + "I_F_goals,I_F_shotsOnGoal\n"
            f"2024020965,20250302,8481743,NSH,NYR,AWAY,Marc Del Gaizo,D,all,1011,0,{player_shots}\n"
            "2024020966,20250302,1,DAL,TOR,HOME,Test,C,all,1200,2,4\n",
            "by_game/Goalies_2024.csv": common + "goals,ongoal\n"
            "2024020965,20250302,8471734,NYR,NSH,HOME,Jonathan Quick,G,all,3600,0,34\n"
            "2024020966,20250302,3,TOR,DAL,AWAY,Keeper,G,all,3750,2,4\n",
            "shots/shots_2024.csv": "season,event,period,game_id,id,homeTeamCode,awayTeamCode,team,"
            "shooterPlayerId,goalieIdForShot,shotOnEmptyNet,shotWasOnGoal\n"
            "2024,GOAL,1,20966,1,DAL,TOR,HOME,1,3,0,1\n"
            "2024,GOAL,2,20966,2,DAL,TOR,AWAY,2,4,0,1\n"
            "2024,SHOT,3,20966,3,DAL,TOR,HOME,1,3,0,1\n"
            "2024,SHOT,4,20966,4,DAL,TOR,HOME,1,3,0,1\n"
            "2024,GOAL,4,20966,5,DAL,TOR,HOME,1,3,0,1\n",
        }
        files = {}
        for key, raw in data.items():
            body = raw.encode()
            digest = sha256(body).hexdigest()
            path = f"objects/{digest}.csv"
            (self.store / path).write_bytes(body)
            files[key] = dict(file=path, sha256=digest)
        meta = {"2024": dict(checked_at="2025-03-03T08:00:00+00:00", files=files)}
        (self.store / "current.json").write_text(json.dumps(dict(seasons=meta)), encoding="utf-8")
        return files

    def test_conflicting_totals_are_displayed_independently(self):
        results.refresh(self.root)
        game = results.canonical_game(results.lookup(self.root, self.gid))
        game.update(state="OFF", last_period_type="REG", final_score=[3, 0])
        calendar = {"games": {str(self.gid): dict(game=game)}}
        obs = results.observations(self.root, self.gid, calendar)
        self.assertEqual(obs["teams"], dict(goals=[4, 0], shots=[34, 34]))
        self.assertEqual(obs["players"][0]["shots"], 6)
        self.assertEqual(obs["goalies"][0]["saves"], 34)
        self.assertFalse(obs["known_fact_used_for_forecast"])
        self.assertEqual(obs["source"], "MONEYPUCK")
        self.assertNotIn("CONFLICT", obs["reasons"].values())
        self.assertTrue(all(r["fact_version"] == obs["fact_version"] for r in obs["players"] + obs["goalies"]))

    def test_reimport_correction_and_player_only_change(self):
        self.assertEqual(results.refresh(self.root), dict(changed=2, games=2))
        self.assertEqual(results.refresh(self.root)["changed"], 0)
        first = results.observations(self.root, self.gid, {"games": {}})
        other = results.lookup(self.root, self.ot, details=True)
        self.publish(shots=35)
        self.assertEqual(results.refresh(self.root)["changed"], 1)
        self.assertEqual(results.lookup(self.root, self.gid)["shots"], [34, 35])
        self.assertEqual(results.lookup(self.root, self.gid, details=True)["detail"]["players"][0]["shots"], 6)
        self.publish(shots=35, player_shots=7)
        self.assertEqual(results.refresh(self.root)["changed"], 1)
        changed = results.observations(self.root, self.gid, {"games": {}})
        self.assertNotEqual(first["fact_version"], changed["fact_version"])
        self.assertEqual(changed["players"][0]["shots"], 7)
        self.assertEqual(other, results.lookup(self.root, self.ot, details=True))
        self.assertEqual(results.refresh(self.root)["changed"], 0)

    def test_selective_import_preserves_local_corrections(self):
        results.refresh(self.root)
        game = results.lookup(self.root, self.gid, details=True)
        detail = game.pop("detail")
        detail["players"][0].update(time=1000, time_verified=True, shots=9)
        game.update(shots=[32, 34], corrected_shots=True)
        with closing(sqlite3.connect(self.root / results.DATABASE)) as db, db:
            db.execute("UPDATE results SET summary=?,detail=? WHERE gid=?",
                       (json.dumps(game), zlib.compress(json.dumps(detail).encode()), self.gid))
        self.publish(shots=35, player_shots=7)
        self.assertEqual(results.refresh(self.root)["changed"], 1)
        saved = results.lookup(self.root, self.gid, details=True)
        self.assertEqual(saved["shots"], [32, 35])
        self.assertEqual(saved["detail"], detail)
        self.assertEqual(results.refresh(self.root)["changed"], 0)
        with closing(results.connect(self.root / results.DATABASE)) as db:
            self.assertEqual(db.execute("SELECT player_id,field,prior,confirmed,incoming FROM money_conflicts")
                             .fetchall(), [(8481743, "shots", 6, 9, 7)])
        self.publish(shots=35, player_shots=9)
        self.assertEqual(results.refresh(self.root)["changed"], 0)

    def test_first_import_preserves_verified_period_and_new_games(self):
        self.publish(omit_second=True)
        results.refresh(self.root)
        with closing(sqlite3.connect(self.root / results.DATABASE)) as db, db:
            db.execute("DELETE FROM money_source")
            db.execute("DELETE FROM meta WHERE name='selective'")
            db.execute("UPDATE results SET summary=json_set(summary,'$.reg',json('false'),'$.goals',json('[3,3]'))")
        before = results.lookup(self.root, self.gid, details=True)
        self.publish()
        self.assertEqual(results.refresh(self.root), dict(changed=1, games=2))
        self.assertEqual(results.lookup(self.root, self.gid, details=True), before)
        self.publish(player_shots=7)
        self.assertEqual(results.refresh(self.root)["changed"], 1)
        after = results.lookup(self.root, self.gid, details=True)
        before["detail"]["players"][0]["shots"] = 7
        self.assertEqual(before, after)

    def test_exclude_overtime(self):
        results.refresh(self.root)
        game = results.lookup(self.root, self.ot, details=True)
        self.assertFalse(game["reg"])
        self.assertEqual(game["goals"], [1, 1])
        self.assertEqual(game["shots"], [2, 1])
        player = game["detail"]["players"][0]
        self.assertEqual((player["goals"], player["shots"], player["time"]), (1, 2, None))
        goalie = game["detail"]["goalies"][0]
        self.assertEqual((goalie["against"], goalie["saves"], goalie["time"]), (1, 1, None))

    def test_partial_or_damaged_snapshot_keeps_last_publication(self):
        results.refresh(self.root)
        before = results.summaries(self.root, 2024)
        self.publish(omit_second=True, shots=36)
        with self.assertRaises(ValueError):
            results.refresh(self.root)
        files = self.publish(shots=37)
        (self.store / files[TEAMS]["file"]).write_bytes(b"broken")
        with self.assertRaises(ValueError):
            results.refresh(self.root)
        self.assertEqual(before, results.summaries(self.root, 2024))
        with closing(results.connect(self.root / results.DATABASE)) as db:
            self.assertEqual(db.execute("PRAGMA quick_check").fetchall(), [("ok",)])

    def test_event_only_season_and_empty_net(self):
        events = [("HOME", 1, 3, 0, 0), ("HOME", 1, 3, 0, 1), ("HOME", 2, None, 1, 1)]
        detail = results._detail({"reg": True}, [], [], events)
        self.assertEqual([p["shots"] for p in detail["players"]], [2, 1])
        self.assertTrue(all(p["time"] is None for p in detail["players"]))
        self.assertEqual(len(detail["goalies"]), 1)
        net = detail["goalies"][0]
        self.assertEqual((net["shots"], net["against"], net["saves"]), (2, 1, 1))
        self.assertEqual(net["source"], "MONEYPUCK_EVENTS")

    def test_missing_periods_are_not_zero(self):
        game = dict(reg=False, shots=None)
        detail = results._detail(game, [("HOME", 1, "X", "C", 3700, 1, 3)], [], [])
        self.assertIsNone(game["shots"])
        self.assertIsNone(detail["players"][0]["shots"])
        self.assertIsNone(detail["players"][0]["time"])

    def test_substitution_keeps_individual_counts_and_excludes_empty_net(self):
        nets = [dict(side="HOME", player_id=player_id, played=1) for player_id in (1, 2)]
        nets.append(dict(side="AWAY", player_id=3, played=1))
        counts = {("HOME", 1): dict(shots=20, against=1), ("HOME", 2): dict(shots=12, against=1)}
        money_daily._assign_goalie_stats(nets, counts, {"HOME": 32, "AWAY": 27}, {"HOME": 2, "AWAY": 3}, True)
        self.assertEqual([(p["shots"], p["against"], p["saves"]) for p in nets],
                         [(20, 1, 19), (12, 1, 11), (27, 3, 24)])

    def test_incomplete_or_overtime_goalie_counts_do_not_discard_other_fields(self):
        nets = [dict(side="HOME", player_id=player_id, played=1) for player_id in (1, 2)]
        nets.append(dict(side="AWAY", player_id=3, played=1))
        counts = {("HOME", 1): dict(shots=None, against=1), ("HOME", 2): dict(shots=8, against=0)}
        for reg in (True, False):
            money_daily._assign_goalie_stats(nets, counts, {"HOME": 25, "AWAY": 31}, {"HOME": 1, "AWAY": 3}, reg)
            self.assertEqual(nets[2]["saves"], 28)
            self.assertEqual([p["against"] for p in nets[:2]], [1, 0] if reg else [None, None])
            self.assertTrue(all(p["shots"] is None and p["saves"] is None for p in nets[:2]))

    def test_restore_survives_refresh_but_a_missing_supplier_row_still_fails(self):
        results.refresh(self.root)
        game_id = 2006020001
        game = dict(game_id=game_id, home="CAR", away="BUF", date="2006-10-04", season=2006, reg=False,
                    shots=[31, 31], goals=[2, 2], source="LOCAL_CORRECTION", last_period_type="SO")
        detail = results._encode_detail(dict(players=[], goalies=[], source="LOCAL_CORRECTION"))
        with closing(sqlite3.connect(self.root / results.DATABASE)) as db, db:
            db.execute("INSERT INTO results VALUES(?,?,?,?)", (game_id, 2006, json.dumps(game), detail))
        self.publish(shots=33)
        self.assertEqual(results.refresh(self.root)["games"], 3)
        obs = results.observations(self.root, game_id, {"games": {}})
        self.assertEqual((obs["source"], obs["completion"], obs["teams"]["goals"]),
                         ("LOCAL_CORRECTION", "SO", [2, 2]))
        self.publish(omit_second=True)
        with self.assertRaises(ValueError):
            results.refresh(self.root)

    def test_first_seasonal_delivery_keeps_verified_daily_shot_correction(self):
        results.refresh(self.root)
        with closing(sqlite3.connect(self.root / results.DATABASE)) as db, db:
            db.execute("CREATE TABLE mp_early AS SELECT * FROM results WHERE gid=?", (self.gid,))
            db.execute("UPDATE mp_early SET summary=json_set(summary, '$.corrected_shots', 1, '$.shots[0]', 32)")
            db.execute("DELETE FROM results WHERE gid=?", (self.gid,))
        self.publish(shots=35)
        results.refresh(self.root)
        self.assertEqual(results.lookup(self.root, self.gid)["shots"], [32, 35])
        self.assertEqual(results.refresh(self.root)["changed"], 0)

    def test_partial_roster_for_one_club(self):
        skaters = [("HOME", 1, "X", "C", 950, 1, 4)]
        nets = [("HOME", 4, "Y", 3400, 0, 20)]
        events = [("HOME", 1, 3, 0, 1), ("AWAY", 2, 4, 0, 0)]
        self.assertTrue(results._need_events({"reg": True}, skaters, nets))
        detail = results._detail({"reg": True}, skaters, nets, events)
        self.assertEqual([(r["side"], r["shots"]) for r in detail["players"]], [("HOME", 4), ("AWAY", 1)])
        self.assertEqual([(r["side"], r["saves"]) for r in detail["goalies"]], [("HOME", 20), ("AWAY", 0)])
        self.assertEqual(detail["goalies"][1]["source"], "MONEYPUCK_EVENTS")

    def test_meetings_select_only_the_matching_teams(self):
        results.refresh(self.root)
        fixtures = results.summaries(self.root, 2024)
        fixtures[self.ot]["home"] = "NYR"
        selected = results.meetings(self.root, fixtures)
        self.assertEqual(list(selected), [self.gid])
        self.assertEqual(selected[self.gid]["shots"], [34, 34])

    def test_only_due_remote_archive_seasons(self):
        today = datetime(2026, 12, 18, 8, tzinfo=timezone.utc)
        yesterday = (today - timedelta(days=1)).isoformat()
        data = dict(latest_season=2026, seasons={
            "2023": dict(checked_at=yesterday, source="local"),
            "2024": dict(checked_at=yesterday),
            "2025": dict(checked_at=today.isoformat()),
            "2026": dict(checked_at=yesterday),
        })
        self.assertEqual(list(due_money_seasons(data, today, False)), [2024])
        self.assertEqual(list(due_money_seasons(data, today, True)), [2024, 2025])

    def test_new_opponent_does_not_inherit_player_rows(self):
        results.refresh(self.root)
        self.publish(opponent="BUF")
        results.refresh(self.root)
        game = results.lookup(self.root, self.gid, details=True)
        self.assertEqual(game["away"], "BUF")
        self.assertEqual(game["detail"], dict(players=[], goalies=[]))

    def test_only_completed_games(self):
        results.refresh(self.root)
        game = results.canonical_game(results.lookup(self.root, self.gid))
        for state in ("FUT", "LIVE"):
            calendar = {"games": {str(self.gid): dict(game=game | dict(state=state))}}
            obs = results.observations(self.root, self.gid, calendar)
            self.assertEqual(obs["teams"], {})
            self.assertEqual(obs["players"], [])
            self.assertIsNone(obs["fact_version"])
