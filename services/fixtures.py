import re
import unicodedata
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from ice_engine.core.files import digest, read_json
from ice_engine.ratings import regulation_score
from ice_engine.sources.teams import CLUBS, FINAL, _cache_path, _load, club_code, club_name
from ice_engine.sources.teams import ERRORS as ERRORS

from . import SEASON_CALENDARS as DIRECTORY

LEAGUE_ZONE = ZoneInfo("America/New_York")
WAITING = {"FUT", "PRE"}
BLOCKED = {"PPD", "CNCL", "CANCELLED", "TBD", "SUSP"}
IDENTITY = ("game_id", "season", "game_type", "date", "home", "away", "start_time_utc", "neutral_site")


def now_utc():
    return datetime.now(timezone.utc)


def instant(value):
    try:
        result = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    return result.astimezone(timezone.utc) if result.tzinfo else None


def revision(game):
    return digest([*[game.get(key) for key in IDENTITY], game.get("schedule_state"), game.get("venue")])


def load_calendar(project):
    return _load(_cache_path(project))


# Сезон начинается в августе. До августа берём предыдущий год
def season_for(day):
    return day.year - (day.month < 8)


def load(project, season, *, training_only=False):
    folder = project / DIRECTORY
    if training_only:
        folder /= "training"
    path = folder / f"{season}.json"
    return read_json(path) if path.is_file() else {"games": {}, "pages": {}}


def classify(game, now):
    start = instant(game.get("start_time_utc"))
    if game.get("schedule_state") in BLOCKED:
        return game["schedule_state"]
    if game.get("state") in FINAL:
        return "FINISHED"
    actual = instant(game.get("actual_start_time_utc"))
    if game.get("state") in {"LIVE", "CRIT"} or (actual is not None and actual <= now):
        return "STARTED"
    if game.get("state") not in WAITING or game.get("schedule_state") != "OK":
        return "UNKNOWN_STATUS"
    if not start or game.get("team_resolution") not in {"known", "unregistered"}:
        return "UNASSIGNED"
    return "ELIGIBLE" if now < start else "START_EXPIRED"


def eligible(calendar, at, requested):
    games = {k: v["game"] for k, v in calendar["games"].items()
             if v["game"]["game_type"] == 2 and v["game"]["team_resolution"] == "known"
             and classify(v["game"], at) == "ELIGIBLE"}
    if requested:
        keys = set(map(str, requested))
        if excluded := keys - games.keys():
            raise ValueError(f"NOT_ELIGIBLE {sorted(excluded)}")
        games = {k: games[k] for k in keys}
    return dict(sorted(games.items(), key=lambda pair: (pair[1]["start_time_utc"], pair[0])))


REFRESH = timedelta(minutes=15)

def _search_text(name):
    value = unicodedata.normalize("NFKD", str(name).casefold())
    return "".join(char for char in value if char.isalnum())


def _matches_team(season, term, side):
    needle = _search_text(term)
    return bool(needle) and (club_code(term, season) == side[0] or any(needle in name for name in side[1]))


def matches_query(row, query):
    """Поиск по одной команде или паре команд в любом порядке."""
    query = query.strip().casefold()
    if not query:
        return True
    season = row["season"]
    sides = []
    for side in ("home", "away"):
        code = row[side]
        ident = row.get(side+"_identity") or {}
        names = (code, club_name(code, season), *CLUBS.get(code, ()), ident.get("label"), ident.get("abbrev"))
        sides.append((code, tuple(_search_text(name) for name in names if name)))

    if any(_matches_team(season, query, side) for side in sides):
        return True
    separators = r"[-‐‑‒–—−/]|\s+vs\.?\s+|\s+"
    for split in re.finditer(separators, query):
        a, b = query[:split.start()].strip(), query[split.end():].strip()
        if any(_matches_team(season, a, sides[i]) and _matches_team(season, b, sides[1-i]) for i in (0, 1)):
            return True
    return False


def regulation_final(game):
    if game.get("state") not in FINAL:
        return None
    phase = game.get("last_period_type")
    if phase in {"OT", "SO"}:
        return 0.5
    if phase == "REG" and game.get("final_score") is not None:
        return regulation_score(game["final_score"])
    return None


def fixture_time(row):
    actual = instant(row.get("actual_start_time_utc"))
    return (actual, "Фактическое начало") if actual else (instant(row.get("start_time_utc")), "По расписанию")


def start_at(row):
    return fixture_time(row)[0]


def local_date(row, zone):
    start = start_at(row)
    return start.astimezone(zone).date() if start else date.fromisoformat(row["date"])
