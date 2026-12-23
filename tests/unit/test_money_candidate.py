import json
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from unittest.mock import Mock, patch

from services import moneypuck as money_calendar
from services import moneypuck as money_feed
from services import moneypuck as money_rosters
from services import moneypuck as money_stats
from services import refresh
from services import results
from services import worker
from services.moneypuck import reserves


def _game_document(at, games_index, path):
    if str(path).endswith("current.json"):
        return dict(seasons={"2026": dict(checked_at=at.isoformat(), files={})})
    return dict(games=games_index)


def _delivery_rows(deliveries, path, family, allowed):
    return (
        {k: [dict(shots=v)] for k, v in deliveries.items() if k in allowed}
        if family == "shots"
        else {}
    )


def _make_stats(at):
    return refresh.season_stats(Path("."), 2026, at, "2026-12-19")


class PartialFileTests(unittest.TestCase):
    def test_wait_for_team_row_before_using_shots(self):
        at = datetime(2026, 12, 19, tzinfo=timezone.utc)
        games = {
            str(i): dict(
                game=dict(home="MIN", away="BOS", state="OFF", date="2026-12-17"),
                known_at=at.isoformat(),
                signature=str(i),
            )
            for i in [1, 2]
        }
        games_index = [dict(game_id=1)]
        deliveries = {1: 5, 2: 4}

        document = partial(_game_document, at, games_index)

        rows = partial(_delivery_rows, deliveries)

        with patch.object(
            refresh, "load", return_value=dict(games=games)
        ), patch.object(refresh, "read_json", side_effect=document), patch.object(
            refresh, "_reference", side_effect=lambda p, f, n: n
        ), patch.object(
            refresh, "normalized_games", side_effect=rows
        ), patch.object(
            money_stats, "confirmed_inputs", return_value={}
        ):
            before = _make_stats(at)
            deliveries[2] = 6
            self.assertEqual(_make_stats(at), before)
            games_index.append(dict(game_id=2))
            complete = _make_stats(at)
            self.assertNotEqual(complete, before)
            deliveries[2] = 7
            self.assertNotEqual(_make_stats(at), complete)


class PublicationTests(unittest.TestCase):
    def test_file_temporary_lock(self):
        busy = PermissionError("locked")
        busy.winerror = 32
        write = Mock(side_effect=[busy, None])
        with patch.object(worker, "sleep"):
            worker.write_with_retry(write, "registry", permitted=lambda: True)
        self.assertEqual(write.call_count, 2)

    def test_no_retry_after_deadline(self):
        busy = PermissionError("locked")
        busy.winerror = 5
        write = Mock(side_effect=busy)
        with patch.object(worker, "sleep"), self.assertRaises(TimeoutError):
            worker.write_with_retry(
                write, "registry", permitted=Mock(side_effect=[True, False])
            )
        self.assertEqual(write.call_count, 1)


class CalendarTests(unittest.TestCase):
    def setUp(self):
        self.game = dict(game_id=2026020001, home="BOS", away="TOR")

    def page(self, score):
        return (
            '<tr><td><img src="/logos/TOR.png"><img src="/logos/BOS.png">'
            f'<a href="g.htm?id=2026020001">{score}</a></td></tr>'
        )

    def test_calendar_time_and_duplicates(self):
        games = [
            dict(id=2026020001, est="20261007 20:00:00", h="BOS", a="TOR"),
            dict(id=2026020002, est="20261217 20:00:00", h="BOS", a="TOR"),
        ]
        cal = money_calendar.fixtures(json.dumps(games), 2026)
        self.assertEqual(cal["2026020001"]["start_time_utc"], "2026-10-08T00:00:00Z")
        self.assertEqual(cal["2026020002"]["start_time_utc"], "2026-12-18T01:00:00Z")
        for bad in [games * 2, [], [games[0] | dict(h="TOR")]]:
            with self.assertRaises(ValueError):
                money_calendar.fixtures(json.dumps(bad), 2026)

    def test_final_by_side_and_period(self):
        for suffix, code in [
            ("", "REG"),
            ("(OT)", "OT"),
            ("(SO)", "SO"),
            ("(Shootout)", "SO"),
        ]:
            page = self.page(f"3 - 4&nbsp;&nbsp;Final {suffix}")
            self.assertEqual(
                money_calendar.final_from_page(page, self.game), (code, [4, 3])
            )

    def test_score_between_win_probabilities(self):
        page = (
            '<tr><td>Chance of Winning: 100%</td><td><img src="/logos/TOR.png"></td>'
            '<td><a href="g.htm?id=2026020001">3 - 0</a><h3>Final</h3></td>'
            '<td><img src="/logos/BOS.png"></td><td>Chance of Winning: 0%</td></tr>'
        )
        self.assertEqual(money_calendar.final_from_page(page, self.game), ("REG", [0, 3]))
        for invalid in (
            page.replace("Final", "3rd Period"),
            page.replace("</tr>", "<td>1 - 2 Final</td></tr>"),
            page.replace("2026020001", "2026020002"),
            page.replace("TOR.png", "WSH.png"),
        ):
            self.assertIsNone(money_calendar.final_from_page(invalid, self.game))

    def test_live_and_conflicting_rows(self):
        for value in (
            "0 - 0",
            "1 - 1 Final",
            "3 - 1 Final (OT)",
            "2 - 0 3rd",
            "1 - 2 Final (unknown)",
        ):
            self.assertIsNone(
                money_calendar.final_from_page(self.page(value), self.game)
            )
        page = self.page("2 - 3 Final")
        for bad in (dict(home="TOR"), dict(game_id=2026020002)):
            self.assertIsNone(money_calendar.final_from_page(page, self.game | bad))


class RosterTests(unittest.TestCase):
    def setUp(self):
        self.sheet = dict(
            policy=money_rosters.VERSION,
            games=[(f"2026-11-0{n}", n) for n in range(5, 0, -1)],
            scores={"12": 8, "13": 0, "14": 4},
            injuries={"12": ("IR", "2026-11-13"), "13": ("DTD", "2026-11-12")},
        )

    def test_never_exclude_injured(self):
        self.assertEqual(
            money_rosters.weights(self.sheet, "2026-11-11"),
            {12: 0.5, 13: 0.4, 14: 0.75},
        )
        self.assertEqual(
            money_rosters.weights(self.sheet, "2026-11-13"), {12: 1, 13: 0.5, 14: 0.75}
        )
        with self.assertRaises(ValueError):
            money_rosters.weights(self.sheet, "2026-11-05")

    def test_recency_and_transfers(self):
        games = dict(
            BOS={i: {12: ("F", "A"), 13: ("F", "B")} for i in self.sheet["games"]}
        )
        games["BOS"][self.sheet["games"][0]][14] = ("D", "C")
        history = (games, {12: (1, 1, "BOS"), 13: (2, 1, "TOR"), 14: (2, 1, "BOS")})
        self.assertEqual(
            money_rosters.pool(history, "BOS")["scores"], {"12": 8, "14": 4}
        )
        self.assertEqual(
            money_rosters.pool(history, "BOS", owners={12: "NYR"})["scores"], {"14": 4}
        )

    def test_probability_mass(self):
        docs = {"flex": {"sides": [{"named": [[12, None, None, 0.8]]}]}}
        direct = {"keys": [(0, 12)], "classes": [[0.4, 0.2, 0.3, 0.1]]}
        money_rosters.apply(docs, direct, [{12: 0.5}])
        self.assertAlmostEqual(sum(direct["classes"][0]), 1.0)
        self.assertAlmostEqual(direct["classes"][0][0], 0.7)
        self.assertAlmostEqual(docs["flex"]["sides"][0]["named"][0][3], 0.4)

    def test_snapshot_time_and_publisher(self):
        at = datetime(2026, 12, 19, 9, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as path:
            project = Path(path)
            a = money_feed.store(
                project, "injuries", b"A", "Sat, 19 Dec 2026 08:55:00 GMT", at
            )
            b = money_feed.store(
                project,
                "injuries",
                b"A",
                "Sat, 19 Dec 2026 08:55:00 GMT",
                at + timedelta(seconds=30),
            )
            self.assertEqual(a["known_at"], b["known_at"])
            self.assertEqual(money_feed.latest(project, "injuries", at)[1], b"A")
            self.assertIsNone(
                money_feed.latest(project, "injuries", at - timedelta(seconds=1))[0]
            )
            later = at + timedelta(days=2)
            money_feed.store(
                project, "injuries", b"A", "Sat, 19 Dec 2026 08:55:00 GMT", later
            )
            self.assertIsNone(
                money_feed.latest(project, "injuries", later, timedelta(hours=26))[0]
            )
            with self.assertRaises(ValueError):
                money_feed.store(project, "injuries", b"B", None, at)

    def test_duplicate_injury_rows(self):
        row = b"12,2026-11-13,BOS,IR\n"
        with self.assertRaises(ValueError):
            money_feed.injuries(
                b"playerId,dateOfReturn,teamCode,playerInjuryStatus\n" + row + row
            )


def _match_record(shots, time):
    return dict(
        reg=True,
        shots=[shots, 25],
        goals=[1, 2],
        detail=dict(
            goalies=[],
            players=[dict(side="HOME", player_id=1, shots=shots, time=time)],
        ),
    )


class ConfirmedTests(unittest.TestCase):
    def test_first_shift_precedes_first_shot(self):
        shots = [(7, 22, 1), (8, 22, 1)]
        numbers = {1: 31, 7: 42, 8: 42}
        self.assertEqual(
            money_stats.starter({11, 22}, shots, numbers, [], True), (11, "remaining")
        )
        self.assertIsNone(money_stats.starter({11, 22}, shots, numbers, [], False)[0])
        self.assertIsNone(money_stats.starter({11, 22}, shots, {}, [], True)[0])

    def test_conflict_requires_verified_shift(self):
        shots = [(2, 11, 1), (4, 22, 1), (6, 11, 1)]
        numbers = {1: 31, 2: 31, 4: 40, 6: 40}
        self.assertIsNone(money_stats.starter({11, 22}, shots, numbers, [], True)[0])
        self.assertEqual(
            money_stats.starter({11, 22}, shots, numbers, [(11, 31)], True),
            (11, "shift"),
        )
        self.assertIsNone(
            money_stats.starter({11, 22}, shots, numbers, [(22, 31)], True)[0]
        )

    def test_protected_corrections(self):
        conflicts = []
        local = _match_record(27, 650)
        results._merge_result(4, local, _match_record(25, 650), _match_record(26, 683), conflicts)
        self.assertEqual(local, _match_record(27, 683))
        self.assertEqual(len(conflicts), 2)

    def test_supplement_revision(self):
        db = sqlite3.connect(":memory:")
        try:
            money_stats.initialize_tracking(db)
            entries = [
                dict(player_id=i, side="HOME", time=None, start=None) for i in [31, 42]
            ]
            data = dict(players=[], goalies=entries)
            conflicts = []
            self.assertTrue(
                money_stats.enrich(
                    db, 1, data, {("HOME", 31): 650}, {"HOME": 31}, conflicts
                )
            )
            self.assertFalse(
                money_stats.enrich(
                    db, 1, data, {("HOME", 31): 650}, {"HOME": 31}, conflicts
                )
            )
            self.assertTrue(
                money_stats.enrich(
                    db, 1, data, {("HOME", 31): 640}, {"HOME": 42}, conflicts
                )
            )
            self.assertEqual([p["start"] for p in entries], [0, 1])
            self.assertEqual(entries[0]["time"], 640)
            entries[0]["time"] = 638
            self.assertFalse(
                money_stats.enrich(
                    db, 1, data, {("HOME", 31): 635}, {"HOME": 42}, conflicts
                )
            )
            self.assertEqual(entries[0]["time"], 638)
            self.assertEqual(conflicts, [[1, 31, "time", 638, 635]])
        finally:
            db.close()

    def test_protected_goalie_pair(self):
        db = sqlite3.connect(":memory:")
        try:
            money_stats.initialize_tracking(db)
            entries = [
                dict(player_id=31, side="HOME", start=1),
                dict(player_id=42, side="HOME"),
            ]
            data = dict(players=[], goalies=entries)
            conflicts = []
            self.assertFalse(
                money_stats.enrich(db, 1, data, {}, {"HOME": 42}, conflicts)
            )
            self.assertIsNone(entries[1].get("start"))
            self.assertEqual(conflicts, [[1, 31, "start", 1, 0]])
        finally:
            db.close()

    def test_reserve_does_not_count_as_played(self):
        game = dict(game_id=2026020564, date="2026-12-18", home="MIN", away="ANA")
        sheet = dict(
            id=game["game_id"],
            gameDate=game["date"],
            homeTeam=dict(id=1, abbrev="MIN"),
            awayTeam=dict(id=2, abbrev="ANA"),
            rosterSpots=[
                dict(
                    teamId=t,
                    positionCode="G",
                    playerId=i,
                    firstName=dict(default="A"),
                    lastName=dict(default="B"),
                )
                for t, i in ((1, 11), (2, 21), (2, 22))
            ],
        )
        active = [
            dict(side="HOME", player_id=11, played=1),
            dict(side="AWAY", player_id=21, played=1),
        ]
        rows = reserves(sheet, game, active)
        self.assertEqual(len(rows), 1)
        self.assertEqual(
            [rows[0][f] for f in ("player_id", "played", "time", "start", "saves")],
            [22, 0, 0, 0, None],
        )
        with self.assertRaises(ValueError):
            reserves(sheet | dict(id=game["game_id"] + 1), game, active)
        with self.assertRaises(ValueError):
            reserves(sheet, game, [active[0], active[1] | dict(player_id=35)])

    def test_separate_shot_correction_needs_source(self):
        with tempfile.TemporaryDirectory() as path:
            project = Path(path)
            file = project / results.DATABASE
            file.parent.mkdir(parents=True)
            data = dict(
                game_id=2026020490,
                season=2026,
                date="2026-12-07",
                home="CAR",
                away="NYR",
                reg=True,
            )
            goalie = dict(
                side="AWAY",
                player_id=15,
                shots=42,
                against=6,
                saves=37,
                source="NHL_OFFICIAL",
            )
            db = sqlite3.connect(file)
            try:
                db.execute(
                    "CREATE TABLE money_source(gid INTEGER PRIMARY KEY,summary TEXT,detail BLOB)"
                )
                self.assertIsNone(results.saves_basis(project, data, goalie))
                raw = results._encode_detail(
                    dict(goalies=[goalie | dict(shots=43, source="MONEYPUCK_CSV")])
                )
                db.execute(
                    "INSERT INTO money_source VALUES(?,?,?)",
                    (data["game_id"], json.dumps(data), raw),
                )
                db.commit()
                self.assertEqual(
                    results.saves_basis(project, data, goalie)["shots"], 43
                )
                for change in (
                    dict(player_id=16),
                    dict(shots=41, saves=36),
                    dict(saves=38),
                    dict(side="HOME"),
                    dict(source="MONEYPUCK_CSV"),
                ):
                    self.assertIsNone(
                        results.saves_basis(project, data, goalie | change)
                    )
                self.assertIsNone(
                    results.saves_basis(project, data | dict(away="NYI"), goalie)
                )
            finally:
                db.close()

    def test_primary_over_daily(self):
        with tempfile.TemporaryDirectory() as path:
            project = Path(path)
            file = project / results.DATABASE
            file.parent.mkdir(parents=True)
            db = sqlite3.connect(file)
            try:
                for table in ("results", "mp_early"):
                    db.execute(
                        f"CREATE TABLE {table}(gid INTEGER PRIMARY KEY,season INTEGER,summary TEXT,detail BLOB)"
                    )
                db.execute(
                    "INSERT INTO mp_early VALUES(1,2026,?,NULL)",
                    (json.dumps({"goals": [4, 3]}),),
                )
                db.commit()
                self.assertEqual(results.lookup(project, 1)["goals"], [4, 3])
                db.execute(
                    "INSERT INTO results VALUES(1,2026,?,NULL)",
                    (json.dumps({"goals": [3, 3]}),),
                )
                db.commit()
                self.assertEqual(results.lookup(project, 1)["goals"], [3, 3])
                self.assertEqual(
                    results.summaries(project, 2026), {1: {"goals": [3, 3]}}
                )
            finally:
                db.close()
