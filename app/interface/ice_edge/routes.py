import re
from dataclasses import dataclass

GAME_KEYS = ("game_id", "nhl_game_id", "money_game_id")
INVALID_GAME = "Не удалось открыть матч по этой ссылке."
CONFLICT = "В ссылке указаны разные матчи"


@dataclass(frozen=True)
class Route:
    game: int | None = None
    player: tuple[int | None, bool] | None = None
    error: str | None = None


def parse_route(params):
    games = {value for key in GAME_KEYS for value in params.get(key, [])}
    if not games:
        return Route()
    if any(not re.fullmatch(r"[1-9][0-9]{9}", value) for value in games):
        return Route(error=INVALID_GAME)
    if len(games) > 1:
        return Route(error=CONFLICT)
    game = int(games.pop())
    players = set(params.get("player_id", []))
    flags = set(params.get("open_player", []))
    if (len(players) > 1 or len(flags) > 1 or not flags <= {"0", "1"}
            or any(not re.fullmatch(r"[1-9][0-9]{5,9}", value) for value in players)
            or (not players and "1" in flags)):
        return Route(game, (0, False))
    if players:
        return Route(game, (int(players.pop()), "0" not in flags))
    if set(params.get("tab", [])) == {"players"}:
        return Route(game, (None, False))
    return Route(game)


def match_params(game, player=None):
    query = {"game_id": str(game)}
    if player:
        player_id, opened = player
        if player_id is None:
            query["tab"] = "players"
        elif player_id:
            query["player_id"] = str(player_id)
            if not opened:
                query["open_player"] = "0"
    return query
