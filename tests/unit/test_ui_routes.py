import sys
import unittest
from pathlib import Path
from urllib.parse import parse_qs

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "app/interface"))
from ice_edge.routes import CONFLICT, INVALID_GAME, Route, match_params, parse_route


def route(text):
    return parse_route(parse_qs(text, keep_blank_values=True))


class Routes(unittest.TestCase):
    def test_calendar(self):
        for text in ("", "noise=123", "player_id=1", "tab=players"):
            self.assertEqual(route(text), Route())

    def test_aliases(self):
        for name in ("nhl_game_id", "money_game_id", "game_id"):
            for a, b in (("2026020497", "2026020424"), ("2026020424", "2026020497")):
                self.assertEqual(route(f"{name}={a}&game_id={b}").error, CONFLICT)
                self.assertEqual(route(f"game_id={a}&{name}={a}"), Route(int(a)))
                for bad in ("", "12", "2026020497+", "2026020497a", "20260204971", "202602049x"):
                    self.assertEqual(route(f"{name}={bad}&game_id={a}").error, INVALID_GAME)

    def test_players(self):
        for text in ("player_id=", "player_id=8480027&player_id=8479979", "player_id=abc",
                     "open_player=1&open_player=0", "player_id=8480027&open_player=", "open_player=2"):
            self.assertEqual(route("game_id=2026020497&" + text), Route(2026020497,(0,False)))
        for player in (None, (None, False), (8480027, True), (8479979, False)):
            query = match_params(2026020497, player)
            self.assertEqual(parse_route({k:[v,v] for k,v in query.items()}), Route(2026020497,player))
