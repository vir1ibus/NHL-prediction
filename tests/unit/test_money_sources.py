from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import sqlite3
import gzip
import json
import unittest
from unittest.mock import Mock, patch
from urllib.request import Request

from services import fixtures as calendar
from services import moneypuck as money_feed
from services import moneypuck as money_reserve
from services import moneypuck as rosters
from ice_engine.core.files import digest
from ice_engine.sources import moneypuck


class DailyClockTests(unittest.TestCase):
    def test_only_verified_missing_time_for_same_match(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("CREATE TABLE mp_early(gid INTEGER, summary TEXT, detail BLOB, sha TEXT)")
        game = dict(game_id=123, season=2026, date="2026-12-19", home="FLA", away="CGY",
                    reg=False, goals=[2, 2])
        rows = [dict(side="HOME", player_id=i, time=910+i, time_verified=i != 2) for i in range(4)]
        daily = dict(players=rows, goalies=[dict(side="AWAY", player_id=5, time=3600, time_verified=True)])
        db.execute("INSERT INTO mp_early VALUES(?,?,?,?)", (123, json.dumps(game),
                   money_feed.results._encode_detail(daily), digest([game, daily])))
        data = dict(players=[dict(side="HOME", player_id=i, shots=0, time=None) for i in range(4)],
                    goalies=[dict(side="AWAY", player_id=5, played=1, time=None)])
        data["players"][0]["time"] = 0
        data["players"][3]["side"] = "AWAY"
        self.assertFalse(money_feed.fill_daily_times(db, game | dict(home="SEA"), data))
        self.assertTrue(money_feed.fill_daily_times(db, game, data))
        self.assertEqual([x["time"] for x in data["players"]], [0, 911, None, None])
        self.assertEqual(data["goalies"][0]["time"], 3600)
        self.assertFalse(money_feed.fill_daily_times(db, game, data))


class NetworkTests(unittest.TestCase):
    def test_external_source_rejected_before_connection(self):
        with patch("socket.getaddrinfo", side_effect=AssertionError):
            for path in ("https://api.nhle.com/", "//elsewhere", "../escape"):
                with self.assertRaises(ValueError):
                    money_feed.get(path)

    def test_first_season_without_previous_schedule(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            at = datetime(2026, 10, 1, tzinfo=timezone.utc)
            raw = json.dumps([dict(id=2026020001, h="FLA", a="CHI", est="20261007 20:00:00")]).encode()
            money_feed.refresh(root, clock=lambda: at, fetch=lambda path: (raw, None))
            row = calendar.load_calendar(root)["games"]["2026020001"]["game"]
            self.assertIsNone(row["neutral_site"])
            self.assertEqual(calendar.classify(row, at), "ELIGIBLE")

    def test_redirect_before_request(self):
        client = Mock()
        req = Request(money_feed.BASE)
        for endpoint in [
            "https://api.nhle.com/",
            "https://www.nhl.com/scores/",
            "https://moneypuck.com@api.nhle.com/",
            "https://moneypuck.com.nhl.com/",
        ]:
            with self.subTest(endpoint=endpoint):
                with self.assertRaises(ValueError):
                    money_feed.FeedRedirect().redirect_request(
                        req, None, 302, "", {}, endpoint
                    )
                with self.assertRaises(moneypuck.SyncError):
                    moneypuck.PublisherRedirect().redirect_request(
                        req, None, 302, "", {}, endpoint
                    )
                with self.assertRaises(moneypuck.SyncError):
                    moneypuck._get(client, endpoint)
                with self.assertRaises(ValueError):
                    money_feed.get(endpoint)
        client.open.assert_not_called()
        dest = money_feed.BASE + "playerData/"
        redirect = money_feed.FeedRedirect().redirect_request(
            req, None, 302, "", {}, dest
        )
        self.assertEqual(redirect.full_url, dest)


class MembershipTests(unittest.TestCase):
    def test_daily_match_without_player_snapshot(self):
        at = datetime(2026, 12, 20, tzinfo=timezone.utc)
        game = dict(game_id=2026020575, date="2026-12-19", state="OFF")
        calendar_data = {"games": {"2026020575": {"game": game}}}
        with TemporaryDirectory() as folder:
            refs = rosters._daily(Path(folder), calendar_data, at, "2026-12-20", 2026, ({}, {}), {})
        self.assertEqual(refs, {})


    def setUp(self):
        games = {}
        latest = {}
        for d in range(1, 12):
            day = f"2026-11-{d:02d}"
            group = {i: ("F", str(i)) for i in range(1, 19)}
            if d == 1:
                group[19] = ("D", "19")
            games[day, d] = group
            latest.update({i: (day, d, "BOS") for i in group})
        self.data = {"BOS": games}, latest
        self.past = {
            20: ("BOS", "F", "20", "2026-04-04"),
            21: ("BOS", "F", "21", "2026-04-03"),
        }
        self.health = {
            1: dict(
                teamCode="BOS",
                playerInjuryStatus="IR",
                dateOfReturn="2026-12-01",
                position="F",
                playerName="1",
            )
        }

    def members(self, prev=None, moves=None):
        return rosters._members(
            "BOS",
            self.data,
            {},
            self.past,
            {21: ("TOR", "F", "21")},
            moves or {},
            self.health,
            prev or {},
            "2026-11-12",
        )

    def test_dual_pool(self):
        row = self.members()
        self.assertEqual(len(row["players"]), 18)
        self.assertEqual(set(row["reserve"]), {"19", "20"})
        self.assertEqual(rosters.weights(row, "2026-11-14")[1], 0.5)
        self.assertEqual(rosters.weights(row, "2026-12-02")[1], 1.0)
        with self.assertRaises(ValueError):
            rosters.weights(row | {"inputs": {"active": "old"}}, "2026-12-02")
        with self.assertRaises(ValueError):
            rosters.weights(row, "2026-11-11")
        self.assertNotIn(
            "19", self.members(moves={19: ("TOR", "2026-11-03")})["reserve"]
        )

    def test_return_is_repeatable(self):
        old = dict(injuries={"22": ["IR", ""]}, players={"22": "D"}, names={"22": "22"})
        after = self.members(prev=old)
        self.assertEqual(after["reserve"]["22"]["weight"], 0.75)
        self.assertEqual(self.members(prev=after)["reserve"], after["reserve"])

    def test_split_without_overwriting_core(self):
        groups = {"BOS": self.members(), "DAL": {"reserve": {}}}
        before = dict(
            expected_roster=dict(players={"HOME": list(range(1, 19)), "AWAY": [24]})
        )
        after = rosters.include_reserve(before, groups, ["BOS", "DAL"])
        self.assertEqual(before["expected_roster"]["players"], after["main_roster"])
        self.assertEqual(len(after["expected_roster"]["players"]["HOME"]), 20)
        weights = money_reserve.fractions(after["reserve"]["HOME"], money_reserve.SHARE)
        self.assertAlmostEqual(sum(weights.values()), 0.25)
        self.assertGreater(weights[19], weights[20])
        before["expected_roster"]["players"]["AWAY"].append(19)
        with self.assertRaises(ValueError):
            rosters.include_reserve(before, groups, ["BOS", "DAL"])
