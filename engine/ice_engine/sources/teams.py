import json
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from http.client import HTTPException
from pathlib import Path

CLUBS = {
    "ANA": ("Анахайм Дакс", "Anaheim Ducks"), "ARI": ("Аризона Койотис", "Arizona Coyotes"),
    "BOS": ("Бостон Брюинз", "Boston Bruins"), "BUF": ("Баффало Сейбрз", "Buffalo Sabres"),
    "CAR": ("Каролина Харрикейнз", "Carolina Hurricanes"), "CBJ": ("Коламбус Блю Джекетс", "Columbus Blue Jackets"),
    "CGY": ("Калгари Флэймз", "Calgary Flames"), "CHI": ("Чикаго Блэкхокс", "Chicago Blackhawks"),
    "COL": ("Колорадо Эвеланш", "Colorado Avalanche"), "DAL": ("Даллас Старз", "Dallas Stars"),
    "DET": ("Детройт Ред Уингз", "Detroit Red Wings"), "EDM": ("Эдмонтон Ойлерз", "Edmonton Oilers"),
    "FLA": ("Флорида Пантерз", "Florida Panthers"), "LAK": ("Лос-Анджелес Кингз", "Los Angeles Kings"),
    "MIN": ("Миннесота Уайлд", "Minnesota Wild"), "MTL": ("Монреаль Канадиенс", "Montréal Canadiens"),
    "NJD": ("Нью-Джерси Девилз", "New Jersey Devils"), "NSH": ("Нэшвилл Предаторз", "Nashville Predators"),
    "NYI": ("Нью-Йорк Айлендерс", "New York Islanders"), "NYR": ("Нью-Йорк Рейнджерс", "New York Rangers"),
    "OTT": ("Оттава Сенаторз", "Ottawa Senators"), "PHI": ("Филадельфия Флайерз", "Philadelphia Flyers"),
    "PIT": ("Питтсбург Пингвинз", "Pittsburgh Penguins"), "SEA": ("Сиэтл Кракен", "Seattle Kraken"),
    "SJS": ("Сан-Хосе Шаркс", "San Jose Sharks"), "STL": ("Сент-Луис Блюз", "St. Louis Blues"),
    "TBL": ("Тампа-Бэй Лайтнинг", "Tampa Bay Lightning"), "TOR": ("Торонто Мейпл Лифс", "Toronto Maple Leafs"),
    "UTA": ("Юта", "Utah"), "VAN": ("Ванкувер Кэнакс", "Vancouver Canucks"),
    "VGK": ("Вегас Голден Найтс", "Vegas Golden Knights"), "WPG": ("Виннипег Джетс", "Winnipeg Jets"),
    "WSH": ("Вашингтон Кэпиталз", "Washington Capitals"),
}
UTAH = {2024: ("Юта Хоккей Клуб", "Utah Hockey Club"), 2025: ("Юта Маммот", "Utah Mammoth")}

CLUBS.update(ATL=("Атланта Трэшерз", "Atlanta Thrashers"), PHX=("Финикс Койотис", "Phoenix Coyotes"),
             WIN=("Виннипег Джетс (1979)", "Winnipeg Jets (1979)"))

# У команд NHL и франшиз разные идентификаторы.
# Справочник команд https://api.nhle.com/stats/rest/en/team
IDS = {1:"NJD", 2:"NYI", 3:"NYR", 4:"PHI", 5:"PIT", 6:"BOS", 7:"BUF", 8:"MTL", 9:"OTT", 10:"TOR",
       11:"ATL", 12:"CAR", 13:"FLA", 14:"TBL", 15:"WSH", 16:"CHI", 17:"DET", 18:"NSH", 19:"STL",
       20:"CGY", 21:"COL", 22:"EDM", 23:"VAN", 24:"ANA", 25:"DAL", 26:"LAK", 27:"PHX", 28:"SJS",
       29:"CBJ", 30:"MIN", 33:"WIN", 52:"WPG", 53:"ARI", 54:"VGK", 55:"SEA", 59:"UTA", 68:"UTA"}
HISTORICAL = {
    31: ("MNS", "Minnesota North Stars"), 32: ("QUE", "Quebec Nordiques"), 34: ("HFD", "Hartford Whalers"),
    35: ("CLR", "Colorado Rockies"), 36: ("SEN", "Ottawa Senators (1917)"), 37: ("HAM", "Hamilton Tigers"),
    38: ("PIR", "Pittsburgh Pirates"), 39: ("QUA", "Philadelphia Quakers"), 40: ("DCG", "Detroit Cougars"),
    41: ("MWN", "Montreal Wanderers"), 42: ("QBD", "Quebec Bulldogs"), 43: ("MMR", "Montreal Maroons"),
    44: ("NYA", "New York Americans"), 45: ("SLE", "St. Louis Eagles"), 46: ("OAK", "Oakland Seals"),
    47: ("AFM", "Atlanta Flames"), 48: ("KCS", "Kansas City Scouts"), 49: ("CLE", "Cleveland Barons"),
    50: ("DFL", "Detroit Falcons"), 51: ("BRK", "Brooklyn Americans"), 56: ("CGS", "California Golden Seals"),
    57: ("TAN", "Toronto Arenas"), 58: ("TSP", "Toronto St. Patricks"),
}
IDS.update({tid: row[0] for tid, row in HISTORICAL.items()})
EXTRA = {
    "LA":"LAK", "NJ":"NJD", "SJ":"SJS", "TB":"TBL", "MON":"MTL", "WAS":"WSH", "CLB":"CBJ",
    "UHC":"UTA", "Utah HC":"UTA", "Utah Hockey Club":"UTA", "Utah Mammoth":"UTA", "Юта ХК":"UTA",
    "New York Isles":"NYI", "NY Islanders":"NYI", "NY Rangers":"NYR",
    "Maple Leafs":"TOR", "Golden Knights":"VGK", "Red Wings":"DET", "Blue Jackets":"CBJ",
    "Toronto":"TOR", "Торонто":"TOR", "Vegas":"VGK", "Вегас":"VGK", "Detroit":"DET", "Детройт":"DET",
    "Columbus":"CBJ", "Коламбус":"CBJ", "Utah":"UTA", "Юта":"UTA", "Юта Мамонт":"UTA",
    "Голден Найтс":"VGK", "Ред Уингз":"DET", "Блю Джекетс":"CBJ", "Мейпл Лифс":"TOR",
    "Mighty Ducks of Anaheim":"ANA", "Anaheim Mighty Ducks":"ANA", "St Louis Blues":"STL",
}


def _norm(name):
    return "".join(c for c in unicodedata.normalize("NFKD", str(name).casefold()) if c.isalnum())


def _season(value):
    text = str(value or "")
    return int(text[:4]) if len(text) >= 4 and text[:4].isdigit() else None


def club_name(code, season=None):
    code = str(code or "").upper()
    year = _season(season)
    if code == "UTA" and year is not None and year >= 2024:
        return UTAH[min(year, 2025)][0]
    if code in CLUBS:
        return CLUBS[code][0]
    return next((name for old, name in HISTORICAL.values() if old == code), code)


def _aliases():
    aliases = defaultdict(set)
    for code, names in [*CLUBS.items(), *(("UTA", names) for names in UTAH.values())]:
        for name in (code, *names):
            words = name.split()
            for alias in (name, words[-1], " ".join(words[:-1])):
                if alias:
                    aliases[_norm(alias)].add(code)
    for k, v in EXTRA.items():
        aliases[_norm(k)].add(v)
    for generic in ("club", "клуб", "1979"):
        aliases.pop(generic, None)
    for code, name in HISTORICAL.values():
        aliases[_norm(code)].add(code)
        aliases[_norm(name)].add(code)
    return aliases

ALIASES = _aliases()


@lru_cache(maxsize=1024)
def _codes(text, year):
    key = _norm(text)
    # В разные годы одно название могли носить разные команды NHL
    if key in {"jets", "джетс", "winnipegjets", "виннипегджетс", "winnipeg", "виннипег"}:
        if year is None:
            return {"WIN", "WPG"}
        if year <= 1995:
            return {"WIN"}
        return {"WPG"} if year >= 2011 else set()
    if key in {"coyotes", "койотис", "койотс"}:
        if year is None:
            return {"PHX", "ARI"}
        return {"PHX"} if year <= 2013 else {"ARI"}
    if key in {"ottawasenators", "оттавасенаторз", "senators", "сенаторз"} and year and year <= 1933:
        return {"SEN"}
    return ALIASES.get(key, set())


def club_code(text, season=None):
    value = str(text or "").strip()
    codes = _codes(value, _season(season))
    if season is None and codes == {"WIN", "WPG"}:
        return "WPG"  # Используем только для поиска команды в календаре
    if season is None and codes == {"PHX", "ARI"}:
        return "ARI"
    return next(iter(codes)) if len(codes) == 1 else value


@dataclass(frozen=True)
class TeamIdentity:
    code: str | None
    status: str
    label: str
    team_id: int | None
    evidence: tuple


def _localized(value):
    if isinstance(value, dict):
        return [str(v) for v in value.values() if isinstance(v, str) and v.strip()]
    return [value] if isinstance(value, str) and value.strip() else []


def resolve_team(team, season=None, *, source="nhl"):
    if not isinstance(team, dict):
        is_id = isinstance(team, int) or isinstance(team, str) and team.isdecimal()
        team = {"id" if is_id else "name": team}
    raw_id = team.get("id", team.get("teamId"))
    tid = int(raw_id) if str(raw_id).isdecimal() and int(raw_id) > 0 else None
    # Коды 70 и 99 обозначают команду, которую ещё уточняют
    if tid in {70, 99}:
        return TeamIdentity(None, "unknown", "Команда уточняется", tid, (f"id={tid}",))
    year = _season(season)
    labels = []
    for field in ("abbrev", "triCode", "code", "teamAbbrev", "name", "fullName"):
        labels.extend(_localized(team.get(field)))
    places, nicknames = _localized(team.get("placeName")), _localized(team.get("commonName"))
    if places and nicknames:
        labels.extend(f"{city} {name}" for city in places for name in nicknames)
    if not places or tid in IDS or any(_codes(label, year) for label in labels):
        labels.extend(nicknames)
    if not labels:
        labels = places
    code_sets = []
    evidence = []
    if tid is not None:
        evidence.append(f"id={tid}")
        if tid in IDS:
            code_sets.append({IDS[tid]})
    for label in dict.fromkeys(labels):
        codes = _codes(label, year)
        if codes:
            code_sets.append(codes)
            evidence.append(label)
    selected = set.intersection(*code_sets) if code_sets else set()
    displayed = next(iter(places), "") + " " + next(iter(nicknames), "")
    displayed = displayed.strip() or next(iter(labels), "")
    if len(selected) == 1:
        code = selected.pop()
        return TeamIdentity(code, "known", club_name(code, year), tid, tuple(evidence))
    if code_sets and not selected:
        return TeamIdentity(None, "conflict", displayed, tid, tuple(evidence))
    if tid is not None and source == "nhl":
        return TeamIdentity(f"NHL#{tid}", "unregistered", displayed or f"Команда NHL {tid}", tid, tuple(evidence))
    return TeamIdentity(None, "unknown", displayed, tid, tuple(evidence))


@dataclass(frozen=True)
class GameMatch:
    row: dict | None
    status: str


def game_key(row, source="nhl"):
    if row.get("team_resolution") in {"conflict", "unknown"}:
        return None
    season = _season(row.get("season"))
    raw_day = row.get("date") or row.get("gameDate")
    try:
        day = date.fromisoformat(str(raw_day)).isoformat()
    except ValueError:
        return None
    teams = []
    for i, side in enumerate(("home", "away")):
        team = row.get(side+"Team") or row.get(side)
        identity = row.get(side+"_identity")
        if identity:
            if identity.get("status") in {"conflict", "unknown"}:
                return None
            team = {"id": identity.get("team_id"), "code": team, "abbrev": identity.get("abbrev"),
                    "name": identity.get("label")}
        if not team and len(row.get("teams") or ()) == 2:
            team = row["teams"][i]
        if row.get(side+"_id") and not isinstance(team, dict):
            team = {"id": row[side+"_id"], "name": team}
        if isinstance(team, str) and team.startswith("NHL#") and team[4:].isdecimal() and source == "nhl":
            team = {"id": team[4:]}
        ident = resolve_team(team, season, source=source)
        teams.append(ident.code)
    if not season or not all(teams) or teams[0] == teams[1]:
        return None
    return season, day, *teams


class GameMatcher:
    """При конфликте идентификаторов прекращаем поиск.
    При поиске по дате учитываем порядок команд."""
    def __init__(self, records, *, source="archive"):
        self.by_id, self.by_key = defaultdict(list), defaultdict(list)
        for row in records:
            game_id = row.get("game_id", row.get("id"))
            key = game_key(row, source)
            if game_id is not None:
                self.by_id[str(game_id)].append((key, row))
            if key is not None:
                self.by_key[key].append(row)

    def match(self, game, *, source="nhl"):
        game_id = game.get("game_id", game.get("id"))
        same = self.by_id.get(str(game_id), ())
        key = game_key(game, source)
        if len(same) > 1:
            return GameMatch(None, "ambiguous")
        if same:
            reference_key, row = same[0]
            return GameMatch(row, "id") if key and key == reference_key else GameMatch(None, "conflict")
        if game.get("fallback_ambiguous"):
            return GameMatch(None, "ambiguous")
        if key is None:
            return GameMatch(None, "conflict")
        found = self.by_key.get(key, ())
        if len(found) == 1:
            row = found[0]
            candidate_id = row.get("game_id", row.get("id"))
            if len(self.by_id.get(str(candidate_id), ())) <= 1:
                return GameMatch(row, "date_teams")
            return GameMatch(None, "ambiguous")
        return GameMatch(None, "ambiguous" if found else "missing")


@lru_cache(maxsize=32768)
def normalize_player_name(value):
    # Убираем ударения латинских букв и сохраняем различие между й и и
    folded = unicodedata.normalize("NFC", str(value)).lower().replace("ё", "е")
    chars = (unicodedata.normalize("NFD", c)[0] if "LATIN" in unicodedata.name(c, "") else c for c in folded)
    return "".join(c for c in chars if c.isalnum())


# Разбор расписания по неделям
DEFAULT_TTL_HOURS = 1
FINAL = {"FINAL", "OFF"}
ERRORS = (ValueError, KeyError, TypeError, OSError, HTTPException)


def _week(day):
    if isinstance(day, datetime):
        day = day.date()
    if not isinstance(day, date):
        day = date.fromisoformat(day)
    return [(day + timedelta(days=n)).isoformat() for n in range(7)]


def _age(stamp):
    return (datetime.now(timezone.utc) - datetime.fromisoformat(stamp)).total_seconds()


def _cache_path(project):
    return Path(project) / "data/moneypuck/schedule/current.json"


def _load(path):
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return {"days": {}, "games": {}, "removed": {}, "failures": {}}


def _games_for_dates(cache, dates):
    # Проверяем уникальность матча в календаре и архиве при каждом чтении
    # Так учитываем возможный перенос одной из встреч
    rows = [v["game"] for v in cache["games"].values() if v["game"]["date"] in dates]
    keys = [game_key(g) if g["game_type"] == 2 else None for g in rows]
    counts = Counter(keys)
    return [g | {"fallback_ambiguous": True} if k and counts[k] > 1 else g for g, k in zip(rows, keys)]


def _week_view(cache, dates, max_age_hours):
    stamps = [cache["days"][d] for d in dates if d in cache["days"]]
    missing = [d for d in dates if d not in cache["days"]]
    checked = min(stamps, default=None)
    failure = cache["failures"].get(dates[0], {})
    error = failure.get("error") if failure.get("at", "") >= (checked or "") else None
    rows = _games_for_dates(cache, dates)
    rows.sort(key=lambda g: (g["date"], g["start_time_utc"] or "", g["game_id"]))
    stale = bool(missing or error or (checked and _age(checked) >= 3600 * max_age_hours))
    status = ("stale" if stale else "cached") if checked else "unavailable"
    return {
        "source": "MoneyPuck",
        "start_date": dates[0],
        "end_date": dates[-1],
        "games": rows,
        "checked_at": checked,
        "missing_dates": missing,
        "status": status,
        "stale": stale,
        "error": error,
    }


def read_week(project, day, *, max_age_hours=DEFAULT_TTL_HOURS):
    """Читаем локальные данные за неделю.
    Если записей нет, возвращаем None."""
    view = _week_view(_load(_cache_path(project)), _week(day), max_age_hours)
    return view if view["checked_at"] else None


def find_game(project, game_id, *, max_age_hours=DEFAULT_TTL_HOURS):
    """Для прямой ссылки берём последнюю локальную версию
    с учётом пересекающихся запросов."""
    cache = _load(_cache_path(project))
    row = cache["games"].get(str(game_id))
    if not row:
        return None
    failed = [
        attempt
        for first, attempt in cache["failures"].items()
        if attempt["at"] >= row["at"] and row["game"]["date"] in _week(first)
    ]
    latest = max(failed, key=lambda attempt: attempt["at"], default={})
    stale = bool(failed or _age(row["at"]) >= 3600 * max_age_hours)
    games = _games_for_dates(cache, {row["game"]["date"]})
    game = next(g for g in games if g["game_id"] == row["game"]["game_id"])
    return dict(
        game,
        checked_at=row["at"],
        source="MoneyPuck",
        stale=stale,
        cache_status="stale" if stale else "cached",
        cache_error=latest.get("error"),
    )
