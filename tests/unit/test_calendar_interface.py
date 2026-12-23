import json
import sqlite3
import sys
import unittest
from contextlib import nullcontext
from datetime import date
from functools import partial
from math import log
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "engine"), str(ROOT / "app/interface")]


from ice_edge.about import SCORES, comparisons, deployed, local_stamp
from ice_edge.calendar import BoardCalendar, _athletes, covered_day, month_index, nearest_match
from ice_edge.calendar import history_date
from ice_edge.comparison import MatchFacts, SCOPE, fill_local_facts
from ice_edge.match import title
from ice_edge.search import team_matches
from services.players import DDL
from tests.integration.model_metrics import form, recent_time, result_loss

MSK = ZoneInfo("Europe/Moscow")
GAME = dict(game_id=2026020424, season=2026, date="2026-11-28", state="OFF",
            home="DAL", away="UTA", start_time_utc="2026-11-29T01:00:00Z")


class PartialMatchFactsTests(unittest.TestCase):
    def test_title_before_detailed_stats(self):
        facts = MatchFacts(finished=True, teams={"goals": {}})
        for phase, final, expected in (
            ("REG", [0, 3], "0:3</strong><small>Счёт за 60 минут"),
            ("OT", [4, 3], "4:3</strong><small>Итог после ОТ"),
            ("SO", [6, 5], "6:5</strong><small>Итог по буллитам"),
            ("REG", None, "—</strong>"),
        ):
            with self.subTest(phase=phase, final=final), patch("ice_edge.match.st.html") as html:
                title(GAME | dict(final_score=final, last_period_type=phase), ["DAL", "UTA"], facts, MSK)
                self.assertIn(expected, html.call_args.args[0])
                self.assertEqual(facts.teams["goals"], {})

    def test_regulation_goals_take_priority_over_final(self):
        facts = MatchFacts(finished=True, teams={"goals": {"HOME": 3, "AWAY": 3}})
        with patch("ice_edge.match.st.html") as html:
            title(GAME | dict(final_score=[4, 3], last_period_type="OT"), ["DAL", "UTA"], facts, MSK)
            self.assertIn("3:3</strong><small>Счёт за 60 минут", html.call_args.args[0])

    def test_outdated_row_does_not_hide_other_players_or_teams(self):
        identity = {key: GAME[key] for key in ("game_id", "date", "season", "home", "away")}
        facts = MatchFacts()
        row = dict(identity=identity, stat_scope=SCOPE, known_fact_used_for_forecast=False,
                   team_status="AVAILABLE", player_status="AVAILABLE", complete_counts=["shots"],
                   fact_version="new", teams=dict(goals=[3, 0], shots=[21, 30]),
                   players=[dict(side="HOME", player_id=1, shots=0, fact_version="new"),
                            dict(side="AWAY", player_id=2, shots=8, fact_version="old")])
        fill_local_facts(facts, GAME, row)
        self.assertEqual(facts.teams["goals"]["AWAY"], 0)
        self.assertEqual(facts.players["shots"], {("HOME", 1): 0})
        self.assertFalse(facts.complete_counts)
        self.assertEqual(facts.player_status, "PARTIAL")


def _search_nearest(board, day, direction):
    return nearest_match(board, day, "DAL", 1234567, direction)


def _calendar_month(club, player):
    return month_index(ROOT, MSK, date(2026, 11, 1), club, player, (None,))


def _find_appearance(db, board, gid, pid, row):
    db.commit()
    return _athletes(board, {gid: row}, pid)


class CalendarTests(unittest.TestCase):
    def _calendar_games(self, project, zone, first, club, player, signature):
        self.assertEqual((club, player, zone), ("DAL", 1234567, MSK))
        key = "2026-12-30" if first.year == 2026 else "2027-01-02"
        return {key: [(dict(game_id=h, start_time_utc=f"{key}T0{h}:00:00Z"), None)
                      for h in (3, 5)]}, {}, False

    @patch("ice_edge.calendar.candidate_months")
    @patch("ice_edge.calendar.month_index")
    def test_nearest_match(self, index, months):
        board = unittest.mock.Mock(zone=MSK)
        months.return_value = {date(2026, 12, 1), date(2027, 1, 1)}

        index.side_effect = self._calendar_games

        self.assertEqual(_search_nearest(board, date(2026, 12, 31), -1), (date(2026, 12, 30), 5))
        self.assertEqual(_search_nearest(board, date(2026, 12, 31), 1), (date(2027, 1, 2), 3))
        self.assertIsNone(_search_nearest(board, date(2027, 1, 2), 1))
        self.assertIsNone(_search_nearest(board, date(2026, 12, 30), -1))

    def test_calendar_and_history_keep_league_day(self):
        for name, day in (("Europe/Moscow", "2026-11-29"), ("America/New_York", "2026-11-28")):
            self.assertEqual(history_date(GAME, ZoneInfo(name))["local_day"], day)
        self.assertEqual(GAME["date"], "2026-11-28")
        unknown = history_date(GAME | dict(start_time_utc=None), MSK)
        self.assertEqual(unknown["date_label"], "28.11.2026 · дата лиги")

    def test_midnight_and_year(self):
        row = dict(game_id=1, date="2026-12-31", start_time_utc="2026-12-31T20:59:00Z")
        self.assertEqual(history_date(row, MSK)["local_day"], "2026-12-31")
        row["actual_start_time_utc"] = "2026-12-31T21:00:00Z"
        self.assertEqual(history_date(row, MSK)["local_day"], "2027-01-01")

    def test_same_team(self):
        for name in ("Торонто", "Toronto", "TOR", "toronto maple leafs"):
            self.assertEqual([x["id"] for x in team_matches(name)[1]], ["TOR"])
        for name in ("Utah Mammoth", "Юта", "Utah Hockey Club", "UHC"):
            self.assertEqual(team_matches(name)[1][0]["id"], "UTA")

    def test_incomplete_schedule(self):
        day = date(2026, 12, 19)
        stamps = {"2026-12-18": "checked", "2026-12-19": "checked"}
        coverage = dict(complete=True, days=stamps)
        self.assertTrue(covered_day(day, MSK, coverage))
        for bad in (dict(complete=False), dict(days={}), dict(errors={"page": "timeout"}),
                    dict(conflicts={"unknown": True}), dict(days={"2026-12-19": "checked"})):
            self.assertFalse(covered_day(day, MSK, coverage | bad))

    def test_month_without_forecasts(self):
        game = GAME | dict(state="FUT")
        coverage = dict(complete=True, days={f"2026-11-{n:02d}": "checked" for n in range(1,31)})
        with patch("ice_edge.calendar.current_schedule", return_value=({game["game_id"]: game}, coverage)), \
                patch("ice_edge.calendar.local_snapshot_signature", return_value=(None,)), \
                patch.object(BoardCalendar, "archive_period", return_value=[]), \
                patch("services.players.database", return_value=nullcontext(None)):
            month_index.cache_clear()
            self.addCleanup(month_index.cache_clear)
            games, status, _ = _calendar_month("UTA", None)
            self.assertEqual(status["2026-11-29"], "games")
            self.assertEqual(status["2026-11-28"], "empty")
            self.assertEqual(len(games["2026-11-29"]), 1)
            self.assertEqual(_calendar_month("TOR", None)[1]["2026-11-29"], "empty")
            self.assertEqual(_calendar_month("UTA", 8480027)[1]["2026-11-29"], "unknown")

    def test_indexed_appearances(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript(DDL)
        db.executemany("INSERT INTO meta VALUES (?,?)", [("facts_ready", "true"), ("future_ready", "true"),
                                                       ("version", '"ready"')])
        game_id, player_id = GAME["game_id"], 8480027
        db.execute("INSERT INTO games VALUES(?,?,1)", (game_id,json.dumps(GAME)))
        db.executemany("INSERT INTO facts VALUES(?,?,?,?,?)",
                       [(player_id,game_id,s,"HOME",42) for s in ("MoneyPuck","NHL_BOX")])
        db.commit()
        board = type("Snapshot", (), dict(project=ROOT, signature=(None,)*5, coverage={"revisions":{game_id:"a"}}))
        find = partial(_find_appearance, db, board, game_id, player_id)
        with patch("services.players.database", return_value=nullcontext(db)), \
                patch("ice_edge.calendar._active_releases", return_value={game_id: ("new","a")}):
            self.assertEqual(len(find(GAME)[0]), 1)
            db.execute("UPDATE facts SET side='AWAY' WHERE source='NHL_BOX'")
            self.assertEqual(find(GAME), ({}, {game_id}))
            db.execute("UPDATE games SET finished=0")
            db.execute("INSERT INTO releases VALUES(?, 'new')",(game_id,))
            db.execute("INSERT INTO goalie_index VALUES(?, 'old')",(game_id,))
            db.execute("INSERT INTO goalie_candidates VALUES(?,?, 'HOME',0.6,0.5)",(player_id,game_id))
            upcoming = GAME | dict(state="FUT")
            self.assertEqual(find(upcoming), ({}, {game_id}))
            db.execute("UPDATE goalie_index SET release='new'")
            self.assertEqual(find(upcoming)[0][game_id]["start"], .5)
            db.execute("UPDATE meta SET value='false' WHERE key='future_ready'")
            self.assertEqual(find(upcoming), ({}, {game_id}))


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        report = json.loads((ROOT / "models/training/serving/evaluation.json").read_bytes())
        cls.rows = report["published"]["paired_differences.csv"]

    def test_reference_scores(self):
        metrics = comparisons(self.rows)
        for key, n, gain in (("shots", 2622, 46.1), ("result", 2592, 4.4), ("time", 2026, 30.9),
                             ("team_goals", 2618, 36.1), ("team_shots", 2584, 36.0),
                             ("player_goals", 2622, 51.0), ("saves", 2607, 36.3)):
            row = metrics[key]
            self.assertEqual(row["games"], n)
            self.assertEqual(round(100 * (1 - row["value"] / row["base"]), 1), gain)
        self.assertEqual(metrics["result"]["fallback"], 1)
        self.assertEqual(metrics["time"]["fallback"], 52)
        self.assertNotIn("mean", metrics["result"])
        self.assertAlmostEqual(metrics["shots"]["median"], 0.8294453529)
        self.assertAlmostEqual(metrics["shots"]["mean"], 0.8937531205)
        self.assertEqual([round(metrics["time"][k]) for k in ("mean", "median")], [108, 108])

    def test_partial_report(self):
        for code, name in (("TEAM_SOG_VOLUME", "team_shots"), ("TEAM_GOALS_MARGINAL", "team_goals"),
                           ("R7_GOALS_CRPS_DIRECT_SG_DRAW", "player_goals"),
                           ("WDL_NLL_DIRECT_SG_ANCHOR", "result")):
            selected = [r for r in self.rows if r["comparison_id"] == code]
            self.assertEqual(list(comparisons(selected)), [name])
            self.assertEqual(comparisons(selected * 2), {})
        self.assertEqual(comparisons([r | {"evaluation_version": "other"} for r in self.rows]), {})
        self.assertEqual(comparisons(self.rows, {}), {})
        data = json.loads(SCORES.read_bytes())
        data["metrics"]["saves"]["base"] += .001
        self.assertNotIn("saves", comparisons(self.rows, data))
        del data["metrics"]["team_shots"]
        self.assertNotIn("team_shots", comparisons(self.rows, data))

    def test_incompatible_comparisons(self):
        self.assertEqual(comparisons([]), {})
        data = json.loads(SCORES.read_bytes())
        self.assertEqual(comparisons(self.rows)["saves"]["observations"], 5210)
        data["metrics"]["saves"]["sample"] = "starter"
        self.assertNotIn("saves", comparisons(self.rows, data))
        for change in (dict(matches=1), dict(coordinates=0), dict(years=[2023]),
                       dict(reference_loss=float("nan")), dict(status="INVALID"),
                       dict(evaluation_version="other")):
            rows = [r | change if r["comparison_id"] == "SOG_MAE_MEDIAN_B0_PLAYER" else r for r in self.rows]
            self.assertNotIn("shots", comparisons(rows))
        for key in ("mean", "median", "base", "value"):
            data = json.loads(SCORES.read_bytes())
            data["metrics"]["time"][key] = float("nan")
            self.assertNotIn("time", comparisons(self.rows, data))
        self.assertIsNone(local_stamp(None, MSK))

    def test_both_teams_form(self):
        clubs = ("DAL", "UTA")
        history = ["loss", "win", "draw", "win", "loss", "win"]
        chances = dict(home_win=.35, away_win=.45, draw=.2)
        self.assertEqual(form("DAL", "UTA"), "loss")
        away = ["loss"] * 5
        self.assertEqual(result_loss(clubs, "DAL", chances, history, away)[1], -log(.625))
        self.assertEqual(result_loss(clubs, "UTA", chances, history, away)[1], -log(.1875))
        self.assertEqual(result_loss(clubs, "draw", chances, history, away)[1], -log(.1875))
        self.assertEqual(result_loss(clubs, "draw", chances, None, None)[1], -log(1 / 3))

    def test_recent_ice_time(self):
        self.assertEqual(recent_time(None), 1000)
        self.assertEqual(recent_time([400, 600]), 500)
        self.assertEqual(recent_time([10, 800, 900, 1000, 1100, 1200]), 1000)


class AcceptedDateTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=ROOT / "runtime")
        self.addCleanup(temp.cleanup)
        self.project = Path(temp.name)
        self.training = self.project / "runtime/training"
        self.training.mkdir(parents=True)
        registry = self.project / "data/forecasts/upcoming/detail_inputs"
        registry.mkdir(parents=True)
        (registry / "current.json").write_text(json.dumps(dict(admissions={
            "2026": dict(registered_at="2026-12-10T04:42:15+00:00")})))

    def test_registration(self):
        self.assertEqual(deployed(self.project, MSK)["version"], "10.12.2026, 07:42 МСК")

    def test_unapproved_is_ignored(self):
        (self.training / "latest.json").write_text('{"state":"REJECTED"}')
        self.assertEqual(deployed(self.project, MSK)["version"], "10.12.2026, 07:42 МСК")

    def test_approval(self):
        run = "a" * 32
        (self.training / "active.json").write_text(json.dumps(dict(run=run, season=2026)))
        (self.training / "approved").mkdir()
        (self.training / "approved" / (run + ".json")).write_text(json.dumps(
            dict(run=run, approved_at="2026-12-20T12:15:00Z")))
        with patch("services.model_registry.current", return_value={"run": run}):
            self.assertEqual(deployed(self.project, MSK)["version"], "20.12.2026, 15:15 МСК")
