import csv
import gzip
import json
import re
import sqlite3
import unicodedata
import zlib
from collections import Counter, defaultdict
from contextlib import closing, contextmanager
from datetime import date
from functools import lru_cache, partial as partial_function
from math import isfinite
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from app.backend.database import read_part
from engine.goalies import WORK
from engine.goalies.projections import active, lookup
from engine.goalies.upcoming import card_bytes, load, parent
from ice_engine.core.files import digest, file_hash, read_json, state_lock
from ice_engine.sources import teams as team_names
from ice_engine.sources.moneypuck import club as normalize_club
from ice_engine.sources.moneypuck import regular_id
from ice_engine.sources.teams import CLUBS
from ice_engine.sources.teams import FINAL
from ice_engine.sources.teams import IDS
from ice_engine.sources.teams import UTAH
from ice_engine.sources.teams import _cache_path
from ice_engine.sources.teams import club_code
from ice_engine.sources.teams import normalize_player_name as normalize

from . import HISTORICAL_DIRECTORY
from . import moneypuck as money_rosters
from . import results as local
from .activity import appearance as participation_state
from .fixtures import LEAGUE_ZONE
from .fixtures import classify
from .fixtures import instant
from .fixtures import load_calendar
from .fixtures import local_date
from .fixtures import matches_query
from .fixtures import now_utc
from .fixtures import start_at
from ice_engine.sources.moneypuck import MONEY as MONEY
from ice_engine.sources.moneypuck import STORE
from ice_engine.sources.moneypuck import _reference
from ice_engine.sources.moneypuck import lookup_files
from .results import available
from .moneypuck import VERSION as PROFILE_VERSION
from .outcome_policy import ABSENT
from .releases import Reader
from .results import DATABASE, connect

RUSSIAN = {
    8480045: "Укко-Пекка Луукконен", 8475683: "Сергей Бобровский", 8476945: "Коннор Хеллебайк",
    8473422: "Ник Фолиньо", 8475179: "Дмитрий Куликов", 8475200: "Дмитрий Орлов",
    8475184: "Крис Крайдер", 8475188: "Брэйден Макнэбб", 8475784: "Джефф Скиннер",
    8471675: "Сидни Кросби", 8473419: "Брэд Маршан", 8471215: "Евгений Малкин",
    8471214: "Александр Овечкин", 8478402: "Коннор Макдэвид", 8476453: "Никита Кучеров",
    8478864: "Кирилл Капризов", 8479318: "Остон Мэттьюс", 8477934: "Леон Драйзайтль",
    8477492: "Натан Маккиннон", 8484144: "Коннор Бедард", 8484387: "Матвей Мичков",
    8484801: "Маклин Селебрини", 8471724: "Крис Летанг", 8474578: "Эрик Карлссон",
    8476456: "Джонатан Юбердо", 8477493: "Александр Барков", 8476883: "Андрей Василевский",
    8478048: "Игорь Шестёркин", 8479323: "Адам Фокс", 8478009: "Илья Сорокин",
    8478420: "Микко Рантанен", 8480069: "Кейл Макар", 8481559: "Джек Хьюз",
    8479314: "Мэттью Ткачук", 8480801: "Брэди Ткачук", 8475726: "Тайлер Тоффоли",
    8480027: "Джейсон Робертсон", 8481525: "Мэттью Робертсон", 8481582: "Николас Робертсон",
    8479979: "Джейк Оттинджер", 8479193: "Кейси Десмит", 8480280: "Джереми Свейман",
    8476932: "Энтони Столарз", 8479361: "Джозеф Уолл", 8478483: "Митч Марнер",
    8473994: "Джейми Бенн", 8474102: "Давид Перрон", 8474574: "Тайлер Майерс",
    8475168: "Мэтт Дюшен", 8475794: "Тайлер Сегин", 8476278: "Колин Блэкуэлл",
    8476889: "Радек Факса", 8476902: "Эса Линделль", 8477335: "Кайл Берроуз",
    8478449: "Роопе Хинц", 8478476: "Кайл Капобьянко", 8479351: "Сэм Стил",
    8480036: "Миро Хейсканен", 8480840: "Оскар Бэк", 8480878: "Нильс Лундквист",
    8481581: "Томас Харли", 8481641: "Йоэль Кивиранта", 8482740: "Уайатт Джонстон",
    8483425: "Лиан Бишель", 8484829: "Джастин Грицковян", 8484938: "Артту Хюрю",
    8485468: "Трей Тейлор", 8475166: "Джон Таварес", 8475171: "Оливер Экман-Ларссон",
    8475690: "Крис Танев", 8476853: "Морган Райлли", 8476925: "Колтон Сиссонс",
    8476927: "Тедди Блюгер", 8476931: "Джейк Маккейб", 8477425: "Майлз Вуд",
    8477426: "Ник Пол", 8477541: "Дакота Мермис", 8477939: "Вильям Нюландер",
    8478057: "Дакота Джошуа", 8478178: "Даррен Рэддиш", 8478458: "Джек Рословик",
    8479442: "Трой Стечер", 8479520: "Брэндон Дюэм", 8479772: "Зак Макьюэн",
    8480893: "Кирилл Марченко", 8483546: "Маршалл Рифаи", 8483565: "Ник Бланкенбург",
    8484158: "Истон Коуэн", 8484287: "Коул Макуорд", 8484464: "Ноа Чедвик",
    8485467: "Люк Хеймс", 8486067: "Гэвин Маккенна",
}
ALIASES = {
    8480839: ("Расмус Далин", "Rasmus Dahlin"),
    8482116: ("Тим Штюцле", "Tim Stützle", "Tim Stuetzle", "Tim Sttzle"),
    8476999: ("Линус Улльмарк", "Линус Ульмарк", "Linus Ullmark"),
    8475726: ("Тайлер Тофоли",),
    8480027: ("Джэйсон Робертсон",),
    8481525: ("Мэтью Робертсон", "Мэтт Робертсон"),
    8481582: ("Ник Робертсон", "Nick Robertson"),
    8479979: ("Джейк Эттингер", "Джейк Оттингер", "Джейк Эттинджер"),
    8477939: ("Уильям Нюландер", "Вильям Ниландер"),
    8479318: ("Остон Мэттьюз", "Остон Мэтьюс"),
    8480840: ("Oskar Bäck", "Оскар Бек"),
    8480036: ("Миро Хейсканэн",),
    8474102: ("Дэвид Перрон",),
    8476853: ("Морган Райли",),
    8478402: ("Коннор Макдевид",),
}

# Варианты написания имени используем только для поиска
# По одной транслитерации нельзя отличить игроков с одинаковой фамилией
_WORDS = {
    "alex": "алекс", "alexander": "александр", "andrew": "эндрю", "brady": "брэди",
    "chris": "крис", "david": "дэвид", "jack": "джек", "jake": "джейк", "jason": "джейсон",
    "john": "джон", "josh": "джош", "luke": "люк", "matthew": "мэттью", "mike": "майк",
    "michael": "майкл", "nicholas": "николас", "quinn": "куинн", "ryan": "райан",
    "tyler": "тайлер", "william": "уильям", "brown": "браун", "hughes": "хьюз",
    "johnson": "джонсон", "smith": "смит", "wilson": "уилсон",
}
_SOUNDS = {
    "shch": "щ", "sch": "ш", "sh": "ш", "ch": "ч", "kh": "х", "zh": "ж", "ph": "ф",
    "th": "т", "ck": "к", "yu": "ю", "ya": "я", "ee": "и", "oo": "у",
    "a": "а", "b": "б", "c": "к", "d": "д", "e": "е", "f": "ф", "g": "г", "h": "х",
    "i": "и", "j": "дж", "k": "к", "l": "л", "m": "м", "n": "н", "o": "о", "p": "п",
    "q": "к", "r": "р", "s": "с", "t": "т", "u": "у", "v": "в", "w": "в", "x": "кс",
    "y": "и", "z": "з",
}
_SOUND = re.compile("|".join(_SOUNDS))
_SPLIT = re.compile(r"[\s‐‑-]+")


@lru_cache(maxsize=8192)
def _cyrillic_word(word):
    if word in _WORDS:
        return _WORDS[word]
    return _SOUND.sub(lambda part: _SOUNDS[part[0]], word)


def latin_name(*variants):
    return next((value.strip() for value in variants if isinstance(value, str) and value.strip()
                 and all(not char.isalpha() or "LATIN" in unicodedata.name(char, "") for char in value)), None)


def names(player_id, latin, *alternate):
    display = latin_name(latin, *alternate) or f"Player ID {player_id}"
    if player_id == 8482116 and normalize(display) == "timsttzle":
        display = "Tim Stützle"
    aliases = (display, latin, RUSSIAN.get(player_id), *ALIASES.get(player_id, ()), *alternate, player_id)
    if player_id not in RUSSIAN and player_id not in ALIASES and not display.startswith("Player ID "):
        aliases += (" ".join(_cyrillic_word(normalize(word)) for word in _SPLIT.split(display)),)
    aliases += tuple(word for alias in aliases if alias for word in _SPLIT.split(str(alias)))
    return {"name": display, "latin": display, "search": list(dict.fromkeys(normalize(part) for part in aliases if part))}


def match_rank(term, search):
    full = normalize(term)
    if not full:
        return None
    if full in search:
        return 0
    if any(entry.startswith(full) for entry in search):
        return 1
    tokens = [normalize(token) for token in term.split() if normalize(token)]
    if all(any(token in entry for entry in search) for token in tokens):
        return 2
    return None


MAX_HISTORY = 20


def _read(path):
    try:
        return read_json(path)
    except FileNotFoundError:
        return {}


def refresh_rosters(project, calendar, *, clock=now_utc):
    return money_rosters.refresh_rosters(project, calendar, clock())


def _rows(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        records = csv.reader(stream)
        header = next(records)
        columns = [header.index(col) for col in fields]
        for row in records:
            yield [row[i] for i in columns]


@lru_cache(maxsize=3)
def _money(year, game_path, shots_path, skater_path):
    games = {r["game_id"]: r for r in read_json(game_path)["games"]}
    event_counts = defaultdict(Counter)
    breaks = defaultdict(set)
    personal = defaultdict(Counter)
    for game_id, season, phase, event, side, home, away, player_id in _rows(shots_path, (
        "game_id", "season", "period", "event", "team", "homeTeamCode", "awayTeamCode", "shooterPlayerId"
    )):
        if season != str(year) or not (game_id := regular_id(game_id, year)) or game_id not in games:
            continue
        game = games[game_id]
        if (normalize_club(home), normalize_club(away)) != (game["home"], game["away"]):
            breaks[game_id].add("CONFLICT")
            continue
        if side not in ("HOME", "AWAY") or event not in {"SHOT", "GOAL"} or phase not in {"1", "2", "3"}:
            continue
        name = game[side.lower()]
        player = int(player_id) if player_id.isdecimal() and int(player_id) > 0 else None
        event_counts[game_id, name].update(shots=1, goals=event == "GOAL", unknown=player is None)
        if player is not None:
            personal[game_id, name, player].update(shots=1, goals=event == "GOAL")
    valid = set()
    for game_id, game in games.items():
        if game_id in breaks or game["shots"] is None or game["goals"] is None:
            continue
        for i, side in enumerate(("home", "away")):
            team = game[side]
            row = event_counts[game_id, team]
            if (row["shots"], row["goals"], row["unknown"]) == (game["shots"][i], game["goals"][i], 0):
                valid.add((game_id, team))
    dated = defaultdict(list)
    for player_id, id_value, season, day, team, opponent, location, pos, situation, time in _rows(skater_path, (
        "playerId", "gameId", "season", "gameDate", "playerTeam", "opposingTeam", "home_or_away",
        "position", "situation", "icetime"
    )):
        if situation != "all" or season != str(year) or not player_id.isdecimal():
            continue
        game_id = regular_id(id_value, year)
        game = games.get(game_id)
        if not game or location not in ("HOME", "AWAY") or len(day) != 8:
            continue
        team, opponent = normalize_club(team), normalize_club(opponent)
        side = location.lower()
        if (team, opponent, f"{day[:4]}-{day[4:6]}-{day[6:]}") != (
            game[side], game["away" if side == "home" else "home"], game["date"]
        ):
            continue
        player_id = int(player_id)
        totals = personal[game_id, team, player_id] if (game_id, team) in valid else {}
        seconds = float(time)
        if 0 < seconds <= 3900:
            dated[player_id].append({"game_id": game_id, "date": game["date"], "club": team, "role": pos,
                               "full_seconds": seconds, "sog": totals.get("shots", 0) if (game_id, team) in valid else None,
                               "goals": totals.get("goals", 0) if (game_id, team) in valid else None})
    return games, dated


# Подготовка профилей на дату матча
def build_profiles(project, calendar, *, at=None, rosters=None):
    at = at or now_utc()
    cutoff = at.astimezone(LEAGUE_ZONE).date().isoformat()
    teams = rosters if rosters is not None else _read(project / STORE / "rosters.json")
    regul = {}
    for row in calendar["games"].values():
        game = row["game"]
        known = instant(row.get("fact_seen", row["at"]))
        if (game["state"] in {"FINAL", "OFF"} and game.get("last_period_type") == "REG" and known
                and known <= at and game["date"] < cutoff):
            regul[game["game_id"]] = row.get("page")
    seasons = _read(project / "data/moneypuck/current.json").get("seasons", {})
    all_games, people, provenance, errors = [], defaultdict(list), {}, {}
    for season_year, snapshot in seasons.items():
        known = instant(snapshot["checked_at"])
        if known is None or known > at or int(season_year) < at.astimezone(LEAGUE_ZONE).year - 2:
            continue
        paths = ["games.json", f"shots/shots_{season_year}.csv", f"by_game/Skaters_{season_year}.csv"]
        files = snapshot["files"]
        try:
            by_game, by_player = _money(int(season_year), *(_reference(project, files, k) for k in paths))
        except ABSENT as error:
            errors[season_year] = str(error)
            continue
        all_games.extend((g, known) for g in by_game.values() if g["date"] < cutoff)
        for player_id, rows in by_player.items():
            people[player_id].extend((g, known) for g in rows if g["date"] < cutoff)
        provenance[season_year] = {k: {"uri": files[k].get("url"), "sha256": files[k]["sha256"], "known_at": known.isoformat()}
                         for k in paths}
    out = {}
    for team, roster in teams.items():
        stamp = instant(roster.get("known_at"))
        if not stamp or stamp > at:
            continue
        candidates = sorted(int(player_id) for player_id in roster["players"])
        matched = sorted(((g, known) for g, known in all_games if team in (g["home"], g["away"])),
                         key=lambda item: (item[0]["date"], item[0]["game_id"]))
        sources = {}
        team_games = []
        for game, known in matched[-MAX_HISTORY:]:
            team_games.append(game | {"known_at": known.isoformat()})
            sources.setdefault(str(game["season"]), provenance[str(game["season"])])
        profiles, clock_sources = {}, {}
        for player_id in candidates:
            days = sorted(people[player_id], key=lambda item: (item[0]["date"], item[0]["game_id"]))[-MAX_HISTORY:]
            games = []
            for game, known in days:
                game_id = game["game_id"]
                if game_id in regul:
                    clock_sources[str(game_id)] = regul[game_id]
                games.append(game | {"reg_seconds": game["full_seconds"] if game_id in regul else None,
                                     "known_at": known.isoformat()})
            role = roster["players"].get(str(player_id), roster["players"].get(player_id))
            profiles[str(player_id)] = {"role": role, "games": games,
                                  "prior_club": games[-1]["club"] if games else None,
                                  "prior_date": games[-1]["date"] if games else None}
        known_at = max([stamp, *[known for _, known in matched[-MAX_HISTORY:]],
                        *[instant(g["known_at"]) for row in profiles.values() for g in row["games"]]])
        material = {"club": team, "candidates": candidates, "team_games": team_games, "profiles": profiles}
        key = digest([PROFILE_VERSION, team, candidates, roster.get("players_sha256"),
                      [{k: v for k, v in g.items() if k != "known_at"} for g in team_games],
                      {player_id: {**v, "games": [{k: a for k, a in g.items() if k != "known_at"} for g in v["games"]]}
                       for player_id, v in profiles.items()}])
        out[team] = material | {"sha256": key, "known_at": known_at.isoformat(),
                                "days_strictly_before": cutoff, "version": PROFILE_VERSION,
                                "roster_source": {k: roster.get(k) for k in ("uri", "raw_sha256", "known_at")},
                                "money_sources": sources, "regulation_clock_page_hashes": clock_sources,
                                "sources_with_errors": errors}
    return out


# Индексация матчей и составов для поиска
DIRECTORY = Path("data/player_search")
SCHEMA = "ice-edge.player-calendar.v1"
SIDES = ("HOME", "AWAY")

DDL = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS games(gid INTEGER PRIMARY KEY, identity TEXT NOT NULL, finished INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS names(pid INTEGER PRIMARY KEY, latin TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sources(name TEXT PRIMARY KEY, signature TEXT NOT NULL, sha TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS facts(pid INTEGER NOT NULL, gid INTEGER NOT NULL, source TEXT NOT NULL,
                                 side TEXT NOT NULL, seconds INTEGER NOT NULL CHECK(seconds > 0),
                                 PRIMARY KEY(pid,gid,source));
CREATE INDEX IF NOT EXISTS facts_by_game ON facts(gid);
CREATE INDEX IF NOT EXISTS facts_by_source ON facts(source);
CREATE TABLE IF NOT EXISTS candidates(pid INTEGER NOT NULL, gid INTEGER NOT NULL, side TEXT NOT NULL,
                                      chance REAL, PRIMARY KEY(pid,gid));
CREATE INDEX IF NOT EXISTS candidates_by_game ON candidates(gid);
CREATE TABLE IF NOT EXISTS releases(gid INTEGER PRIMARY KEY, release TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS goalie_index(gid INTEGER PRIMARY KEY, release TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS goalie_candidates(pid INTEGER NOT NULL, gid INTEGER NOT NULL,
    side TEXT NOT NULL, chance REAL, start REAL, PRIMARY KEY(pid,gid));
CREATE INDEX IF NOT EXISTS goalie_by_game ON goalie_candidates(gid);
"""


@contextmanager
def database(project, *, write=False):
    path = (project / "data/database/players.sqlite").resolve()
    if not write and not path.is_file():
        yield None
        return
    with closing(sqlite3.connect(path.as_uri() + ("?mode=rwc" if write else "?mode=ro"), uri=True, timeout=15)) as db:
        if write:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(DDL)
        yield db


def game_catalog(project, reader):
    rows = {}
    path = project / "data/database/calendar.sqlite"
    if path.is_file():
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as catalog:
            for game_id, identity in catalog.execute("SELECT gid,identity FROM games WHERE phase='finished' OR source_status='FINISHED'"):
                rows[game_id] = json.loads(identity) | {"state": "OFF"}
    for row in reader.calendar["games"].values():
        game = row["game"]
        if game.get("home") and game.get("away"):
            rows[game["game_id"]] = game
    return rows


def file_version(path, trusted):
    state = path.stat()
    return digest([path.name, state.st_size, state.st_mtime_ns, trusted])


def fixture_versions(games):
    yearly = {}
    for game_id, game in sorted(games.items()):
        if game.get("state") in FINAL:
            yearly.setdefault(game["season"], []).append([game_id, game["date"], game["home"], game["away"]])
    return {year: digest(rows) for year, rows in yearly.items()}


def admitted_row(game, league_day, side, club, opponent):
    if game is None or game.get("state") not in FINAL or game.get("date", "").replace("-", "") != str(int(league_day)):
        return False
    own, other = ("home", "away") if side == "HOME" else ("away", "home")
    year = game["season"]
    return side in SIDES and (club_code(club, year), club_code(opponent, year)) == (game[own], game[other])


def ingest_csv(db, source_id, file, games, counters):
    columns = ("playerId", "gameId", "name", "gameDate", "situation", "icetime",
               "playerTeam", "opposingTeam", "home_or_away")
    for chunk in pd.read_csv(file, usecols=columns, chunksize=120_000):
        eligible = chunk.loc[(chunk["situation"] == "all") & (chunk["icetime"] > 0), list(columns)]
        accepted, labels = [], {}
        for player_id, game_id, latin, day, _, seconds, club, opponent, side in eligible.itertuples(index=False, name=None):
            if not all(isfinite(v) for v in (player_id, game_id, day, seconds)) or not admitted_row(games.get(int(game_id)), day, side, club, opponent):
                counters["outside_or_disagrees"] += 1
                continue
            accepted.append((int(player_id), int(game_id), source_id, side, max(1, round(seconds))))
            if isinstance(latin, str) and latin:
                labels[int(player_id)] = latin
        db.executemany("INSERT OR IGNORE INTO names VALUES(?,?)", labels.items())
        db.executemany("INSERT OR REPLACE INTO facts VALUES(?,?,?,?,?)", accepted)



def future_receipts(reader, games):
    for game_id, game in games.items():
        if classify(game, reader.at) != "ELIGIBLE":
            continue
        selected = reader.full(game_id, read_detail=False)
        if selected["detail_current"] and selected["detail"]:
            yield game_id, selected["detail"], selected.get("parent_meta")


# Вратарей проверяем при публикации, чтобы календарю
# было достаточно краткого индекса
def index_goalies(db, project, game, rid, meta):
    game_id = game["game_id"]
    db.execute("DELETE FROM goalie_candidates WHERE gid=?", (game_id,))
    db.execute("DELETE FROM goalie_index WHERE gid=?", (game_id,))
    if not meta or meta.get("release_id") != rid:
        return
    try:
        parent(meta, game)
        doc = load(project, meta)
        if not doc:
            return
        rows = [(g["player_id"], game_id, g["side"], g["participation"]["probability"], g["start"])
                for g in doc["goalies"] if type(g.get("player_id")) is int and g["player_id"] > 0
                and not g.get("residual_category") and g["side"] in SIDES]
    except (OSError, KeyError, ValueError, TypeError):
        return
    if len({r[0] for r in rows}) != len(rows) or {r[2] for r in rows} != set(SIDES):
        return
    db.executemany("INSERT INTO goalie_candidates VALUES(?,?,?,?,?)", rows)
    db.execute("INSERT INTO goalie_index VALUES(?,?)", (game_id, rid))


def rebuild_candidates(db, reader, games, *, partial=False):
    previous = dict(db.execute("SELECT gid,release FROM releases"))
    after = set()
    indexed = dict(db.execute("SELECT gid,release FROM goalie_index"))
    for game_id, receipt, meta_parent in future_receipts(reader, games):
        rid = receipt["release_id"]
        if previous.get(game_id) != rid:
            # Для поиска достаточно списка участников матча
            try:
                players = read_part(reader.project, "live", game_id, rid, "roster") if reader.use_database else None
                if players is None:
                    detail = reader.full(game_id, version=rid)["detail"] or {}
                else:
                    meta = read_part(reader.project, "live", game_id, rid, "meta")
                    if not meta or meta["game_id"] != game_id:
                        continue
                    detail = meta | {"players": players}
            except (OSError, KeyError, ValueError):
                continue
            game = games[game_id]
            if detail.get("kind") != "detail" or any(detail["identity"].get(k) != game.get(k) for k in ("game_id", "home", "away", "date")):
                continue
            members = {}
            for row in detail["players"]:
                player_id, side = row.get("player_id"), row.get("side")
                if type(player_id) is not int or player_id <= 0 or side not in SIDES or row.get("residual_category"):
                    continue
                chance = (row.get("participation") or {}).get("probability")
                if chance is not None and not 0 <= chance <= 1:
                    continue
                if player_id in members and members[player_id][0] != side:
                    raise ValueError(f"Player {player_id} entered on both sides of {game_id}")
                members[player_id] = side, chance
                if row.get("name"):
                    db.execute("INSERT OR IGNORE INTO names VALUES(?,?)", (player_id, row["name"]))
            db.execute("DELETE FROM candidates WHERE gid=?", (game_id,))
            db.execute("INSERT OR REPLACE INTO releases VALUES(?,?)", (game_id, rid))
            db.executemany("INSERT INTO candidates VALUES(?,?,?,?)",
                           [(player_id, game_id, side, chance) for player_id, (side, chance) in members.items()])
        if indexed.get(game_id) != rid:
            index_goalies(db, reader.project, games[game_id], rid, meta_parent)
        after.add(game_id)
    expired = [(game_id,) for game_id in previous.keys() - after if not partial or game_id in games]
    db.executemany("DELETE FROM releases WHERE gid=?", expired)
    db.executemany("DELETE FROM candidates WHERE gid=?", expired)
    db.executemany("DELETE FROM goalie_candidates WHERE gid=?", expired)
    db.executemany("DELETE FROM goalie_index WHERE gid=?", expired)


# Обновляем в каталоге игроков только опубликованный матч
def update_published(reader, gid):
    if not (reader.project/"data/database/players.sqlite").is_file():
        return
    game = reader.calendar["games"][str(gid)]["game"]
    with database(reader.project,write=True) as db, db:
        db.execute("INSERT OR REPLACE INTO games VALUES(?,?,?)",
                   (int(gid),json.dumps(game,ensure_ascii=False),game.get("state") in FINAL))
        rebuild_candidates(db,reader,{int(gid):game},partial=True)


def names_version():
    return digest([file_hash(Path(__file__)), file_hash(Path(team_names.__file__))])


def refresh(project, phase="all"):
    folder = project / DIRECTORY
    folder.mkdir(parents=True, exist_ok=True)
    with state_lock(folder, wait=False), database(project, write=True) as db, db:
        reader = Reader(project)
        games = game_catalog(project, reader)
        membership = fixture_versions(games)
        db.execute("DELETE FROM games")
        db.executemany("INSERT INTO games VALUES(?,?,?)",
                       ((game_id, json.dumps(game, ensure_ascii=False), game.get("state") in FINAL) for game_id, game in games.items()))
        lookup_path, csv_files = lookup_files(project)
        with lookup_path.open(encoding="utf-8-sig", newline="") as stream:
            db.executemany("INSERT OR REPLACE INTO names VALUES(?,?)", ((int(row["playerId"]), row["name"])
                for row in csv.DictReader(stream) if row.get("playerId", "").isdecimal() and row.get("name")))
        counters = Counter()
        if phase in ("all", "facts"):
            for label, (path, trusted) in csv_files.items():
                _, seasons = label.split("_", 1)
                years = [int(year) for year in seasons.split("_to_")]
                signature = digest([file_version(path, trusted), [membership.get(y) for y in range(years[0], years[-1]+1)]])
                if db.execute("SELECT signature FROM sources WHERE name=?", (label,)).fetchone() == (signature,):
                    continue
                sha = file_hash(path)
                if trusted and sha != trusted:
                    raise ValueError(f"Observation source checksum mismatch: {path.name}")
                db.execute("DELETE FROM facts WHERE source=?", (label,))
                ingest_csv(db, label, path, games, counters)
                db.execute("INSERT OR REPLACE INTO sources VALUES(?,?,?)", (label, signature, sha))
            db.execute("DELETE FROM facts WHERE source='MP_DATABASE'")
            with closing(connect(project / DATABASE)) as local_db:
                sql = "SELECT gid,detail FROM results WHERE detail IS NOT NULL"
                if available(local_db):
                    sql += " UNION ALL SELECT gid,detail FROM mp_early WHERE gid NOT IN (SELECT gid FROM results)"
                for game_id, raw in local_db.execute(sql):
                    detail = json.loads(zlib.decompress(raw))
                    db.executemany("INSERT OR REPLACE INTO facts VALUES(?,?,?,?,?)", (
                        (p["player_id"],game_id,"MP_DATABASE",p["side"],p["time"])
                        for p in detail["players"]+detail["goalies"] if p.get("time")))
            observations = project / DATABASE
            effective = file_hash(observations) if observations.is_file() else "unavailable"
            db.execute("INSERT OR REPLACE INTO sources VALUES(?,?,?)", ("MP_DATABASE", effective, effective))
            db.execute("INSERT OR REPLACE INTO meta VALUES('facts_ready','true')")
        if phase in ("all", "future"):
            rebuild_candidates(db, reader, games)
            db.execute("INSERT OR REPLACE INTO meta VALUES('future_ready','true')")
        refs = dict(db.execute("SELECT name,sha FROM sources"))
        version = digest([SCHEMA, refs, sorted(db.execute("SELECT gid,release FROM releases")),
                          membership, reader.calendar.get("coverage", {}).get("snapshot_sha256"), file_hash(lookup_path),
                          names_version()])
        metrics = coverage(db)
        for key, value in {"schema": SCHEMA, "version": version, "updated_at": now_utc().isoformat(),
                           "sources": refs, "excluded_this_refresh": dict(counters), **metrics}.items():
            db.execute("INSERT OR REPLACE INTO meta VALUES(?,?)", (key, json.dumps(value, ensure_ascii=False)))
        return metadata(db)


def metadata(db):
    if db is None:
        return {"schema": SCHEMA, "facts_ready": False, "future_ready": False}
    return {key: json.loads(item) for key, item in db.execute("SELECT key,value FROM meta")}


def coverage(db):
    status = metadata(db)
    value = {}
    if status.get("facts_ready"):
        first, last, count = db.execute("SELECT MIN(substr(gid,1,4)), MAX(substr(gid,1,4)), COUNT(*) FROM "
            "(SELECT DISTINCT facts.gid FROM facts JOIN games USING(gid) WHERE finished=1)").fetchone()
        value["facts"] = {"games": count, "first_season": int(first) if first else None, "last_season": int(last) if last else None,
                          "covering_all_appearances": False}
    if status.get("future_ready"):
        value["future"] = {"games": db.execute("SELECT COUNT(*) FROM releases").fetchone()[0]}
    return value


def db_key(project):
    path = project / "data/database/players.sqlite"
    return tuple((s.st_size, s.st_mtime_ns) if p.exists() and (s := p.stat()) else None
                 for p in (path, Path(str(path)+"-wal")))


@lru_cache(maxsize=2)
def people(project, key):
    with database(project) as db:
        return [(player_id, names(player_id, latin)) for player_id, latin in db.execute("SELECT pid,latin FROM names WHERE pid>0")]


@lru_cache(maxsize=2048)
def affiliations(project, key, pid):
    with database(project) as db:
        rows = db.execute("""SELECT side,identity FROM (
            SELECT gid,side FROM facts WHERE pid=? UNION ALL
            SELECT gid,side FROM candidates WHERE pid=?) JOIN games USING(gid)
            ORDER BY gid DESC LIMIT 200""", (pid,pid))
        teams = []
        for side, payload in rows:
            game = json.loads(payload)
            pair = {"club": game[side.lower()], "season": game["season"]}
            if pair not in teams:
                teams.append(pair)
                if len(teams) == 4:
                    break
        return teams


@lru_cache(maxsize=2048)
def goalie_rows(project, gid, version):
    raw = card_bytes(project, gid, version)
    if raw is None:
        raise FileNotFoundError(version)
    doc = json.loads(raw)
    return [(g["player_id"],g["side"],g["participation"]["probability"],g["start"],doc["key"])
            for g in doc["goalies"] if type(g.get("player_id")) is int and g["player_id"]>0
            and not g.get("residual_category") and g["side"] in SIDES]


def goalie_matches(project, reader, pid):
    # Берём только опубликованные версии, чтобы в поиск
    # не попали игроки из снятого прогноза
    for key, entry in reader.index["games"].items():
        try:
            game_id = int(key)
            game = reader.calendar["games"].get(key, {}).get("game")
            if not game or game["state"] not in ("PRE","FUT","LIVE","CRIT"):
                continue
            target = entry.get("target", {}).get("detail")
            if target not in entry.get("published", []):
                continue
            version = entry["jobs"][target]["receipt"]["release_id"]
            for actor, side, chance, start, research in goalie_rows(project, game_id, version):
                if actor != pid:
                    continue
                chosen = reader.full(game_id,read_detail=False)
                meta = chosen.get("parent_meta")
                if not chosen["detail_current"] or not meta or meta["release_id"] != version:
                    continue
                parent(meta,game)
                doc = load(project,meta)
                if doc and doc["key"] == research:
                    yield game_id,side,chance,version,json.dumps(game),start,research
        except (KeyError,ValueError,OSError,TypeError,IndexError):
            continue


def directory(project, query):
    with database(project) as db:
        status = metadata(db)
        if db is None:
            return {"index": status, "players": []}
        options = []
        key = db_key(project)
        for player_id, identity in people(project,key):
            rank = match_rank(query, identity["search"])
            if rank is not None:
                options.append((rank, identity["name"], player_id, identity))
        players = []
        for _, name, player_id, identity in sorted(options)[:15]:
            teams = affiliations(project,key,player_id)
            players.append({"player_id": player_id, "name": name, "latin": identity["latin"], "teams": teams[:4]})
        return {"index": status, "players": players}


def games_for(project, pid, group, *, club=None, day=None, team_query=None, zone="Europe/Moscow", limit=17, reader=None):
    with database(project) as db:
        status = metadata(db)
        if not status.get("facts_ready" if group == "played" else "future_ready"):
            return {"index": status, "games": [], "total": 0}
        seen_research = set()
        research_info = {}
        if pid <= 0:
            return {"index":status,"games":[],"total":0}
        if group == "played":
            records = db.execute("SELECT f.gid,MIN(f.side),NULL,NULL,g.identity FROM facts f JOIN games g USING(gid) "
                                 "WHERE f.pid=? AND g.finished=1 GROUP BY f.gid HAVING MIN(f.side)=MAX(f.side)", (pid,))
        else:
            records = list(db.execute("SELECT c.gid,c.side,c.chance,r.release,g.identity FROM candidates c JOIN releases r USING(gid) "
                                      "JOIN games g USING(gid) WHERE c.pid=? AND g.finished=0", (pid,)))
            # Показываем кандидата только при совпадении с действующим выпуском
            path = project / WORK / "active.json"
            if reader is not None:
                for game_id,side,chance,version,identity,start,research in goalie_matches(project,reader,pid):
                    records = [row for row in records if row[0]!=game_id]
                    research_info[game_id] = dict(start=start, research_id=research)
                    seen_research.add(game_id)
                    records.append((game_id,side,chance,version,identity))
            if path.is_file():
                index = active(path, path.stat().st_mtime_ns)
                seen = {row[0] for row in records}
                for game_id, side, chance, version in index.get("goalie_games", {}).get(str(pid), []):
                    if game_id in seen or index["releases"][str(game_id)][0] != version:
                        continue
                    match = db.execute("SELECT identity FROM games JOIN releases USING(gid) "
                                       "WHERE gid=? AND finished=0 AND release=?", (game_id, version)).fetchone()
                    if match:
                        if reader is not None:
                            try:
                                reference = lookup(project,game_id,version)
                                if not reference or side not in SIDES or not any(
                                    item.get("id")==pid for item in reference[1]["sides"][SIDES.index(side)]):
                                    continue
                                research_info[game_id] = dict(research_id=reference[1]["key"])
                            except (ValueError,TypeError,OSError,KeyError,IndexError):
                                continue
                        records.append((game_id, side, chance, version, match[0]))
                        seen.add(game_id)
                        seen_research.add(game_id)
        local_zone = ZoneInfo(zone)
        rows = []
        at = reader.at if reader is not None else now_utc()
        for game_id, side, chance, release, payload in records:
            game = json.loads(payload)
            if group != "played" and reader is not None:
                latest = reader.calendar["games"].get(str(game_id), {}).get("game")
                if latest is None or any(latest[k] != game[k] for k in ("season", "date", "home", "away")):
                    continue
                game = game | latest
            if club and club not in (game["home"], game["away"]):
                continue
            start = start_at(game)
            when = local_date(game, local_zone)
            if day and when != day:
                continue
            if team_query and not matches_query(game, team_query):
                continue
            if group == "current" and classify(game,at) not in {"STARTED","START_EXPIRED"}:
                continue
            if group == "upcoming":
                if (not start or start <= at or game.get("state", "FUT") not in {"FUT", "PRE"}
                        or game.get("schedule_state", "OK") != "OK"):
                    continue
            if group != "played" and reader is not None:
                current = reader.full(game_id, read_detail=False)
                if not current["detail_current"] or (current["detail"] or {}).get("release_id") != release:
                    continue
            rows.append((when, start.timestamp() if start else 0., game_id,
                         {**research_info.get(game_id,{}), "game": game, "side": side, "club": game[side.lower()], "participation": chance,
                          "release_id": release, "evidence": "GOALIE_RESEARCH" if game_id in seen_research else "PLAYED_POSITIVE_TIME" if group == "played" else "PUBLISHED_CANDIDATE"}))
        rows.sort(key=lambda row: row[:3], reverse=group != "upcoming")
        return {"index": status, "games": [row[3] for row in rows[:limit]], "total": len(rows)}


# Отбор предыдущих матчей для карточки игрока
INDEX = "data/database/players.sqlite"
TEAM_IDS = {v:k for k,v in IDS.items() if v != "UTA"}


class SourcesChanged(ValueError):
    pass


def team_id(game, side):
    if side not in SIDES:
        return None
    key = side.lower()
    code = game.get(key)
    identity = game.get(key+"_identity") or {}
    tid = identity.get("team_id")
    if tid is not None:
        return tid if IDS.get(tid) == code else None
    if code == "UTA":
        return 59 if game["season"] == 2024 else 68
    return TEAM_IDS.get(code)


def team_name(game, side):
    code = game[side.lower()]
    if code == "UTA":
        return UTAH[min(2025,game["season"])][1]
    return CLUBS[code][1]


def version(root):
    # Во время обновления размер журнала SQLite меняется до фиксации данных
    # Определяем версию индекса по последней завершённой транзакции
    index = (root / INDEX).resolve()
    revision = None
    if index.is_file():
        with closing(sqlite3.connect(index.as_uri() + "?mode=ro", uri=True)) as db:
            revision = tuple(db.execute("SELECT key,value FROM meta WHERE key IN ('version','updated_at') ORDER BY key"))
    paths = [root/local.EDA, root/local.DATABASE, _cache_path(root),
              root/"data/moneypuck/current.json",
             root/"data/moneypuck/shift_reports"]
    stamps = [revision]
    for path in paths:
        try:
            stat = path.stat()
        except FileNotFoundError:
            stamps.append(None)
        else:
            stamps.append((stat.st_mtime_ns, stat.st_size))
    return tuple(stamps)


def earlier(g, target):
    if (g["game_id"] == target["game_id"] or g["game_type"] != 2 or g["state"] not in FINAL
            or g.get("schedule_state","OK") != "OK"):
        return False
    a,b = (instant(x.get("start_time_utc")) for x in (g,target))
    return a < b if a and b else g["date"] < target["date"]


@lru_cache(maxsize=384)
def report(root, stamp, identity, live):
    history_game = json.loads(identity)
    game_id = history_game["game_id"]
    # Для матчей вне текущего календаря берём сведения из индекса
    # При ничьей за три периода не подставляем время с учётом овертайма
    files = {}
    if not live and not local.lookup(root, game_id) and not local.archive_teams(root,game_id):
        files, totals = local.money_snapshot(root,history_game)
        goals = totals.get("goals")
        if goals and goals[0] != goals[1]:
            history_game["last_period_type"] = "REG"
        live = True
    obs = local.observations(root,game_id,{"games":{str(game_id):{"game":history_game}} if live else {}})
    if not obs or obs["identity"] != local.canonical_game(history_game) or obs["scope"] != local.SCOPE:
        return None
    if not obs["fact_version"]:
        return None
    if obs.get("source") in ("MONEYPUCK", "LOCAL_CORRECTION"):
        return obs
    # Сверяем события трёх периодов с итогами обеих команд до заполнения нулей
    if ("goals" not in obs["complete_counts"] and obs["reasons"].get("player_goals") != "CONFLICT"
            and obs["provenance"].get("player_shots") == "MONEYPUCK_EVENTS"):
        if not files:
            files,_ = local.money_snapshot(root,history_game)
        year = history_game["season"]
        events = local.money_shot_events(files[f"shots/shots_{year}.csv"],year)[game_id]
        goals = Counter((s,p) for _,_,s,p,_,_,goal in events if goal)
        if local.close_counts(goals,obs["teams"].get("goals")):
            obs["complete_counts"].append("goals")
            obs["provenance"]["player_goals"]="MONEYPUCK_EVENTS"
            for row in obs["players"]:
                row["goals"]=goals[row["side"],row["player_id"]]
            obs["fact_version"]=digest([obs["fact_version"],events])
    if live and not files and not obs["goalies"] and not obs.get("official_version"):
        files,_ = local.money_snapshot(root,history_game)
    if files and not obs["goalies"] and history_game.get("last_period_type") != "REG":
        year = history_game["season"]
        path = files.get(f"shots/shots_{year}.csv")
        events = local.money_shot_events(path, year).get(game_id, ()) if path else ()
        nets = regulation_nets(history_game, events, obs["teams"])
        if nets:
            obs["goalies"] = nets
            obs["fact_version"] = digest([obs["fact_version"], nets])
    return obs


def regulation_nets(game, events, teams):
    # Подтверждённый бросок засчитываем как выход вратаря,
    # даже если время на льду неизвестно
    totals = Counter()
    nets = {}
    for home,away,side,author,player_id,empty,goal in events:
        if (home,away)!=(game["home"],game["away"]) or side not in SIDES:
            return []
        totals["shots",side]+=1
        totals["goals",side]+=goal
        if empty == 1 and not player_id:
            continue
        if empty != 0 or not player_id or player_id <= 0:
            return []
        defending="HOME" if side=="AWAY" else "AWAY"
        net=nets.setdefault(player_id,dict(side=defending,player_id=player_id,played=1,against=0,saves=0,
                                     source="MONEYPUCK_NET_EVENTS",time=None,start=None))
        if net["side"]!=defending:
            return []
        net["against"]+=goal
        net["saves"]+=1-goal
    if any([totals[m,s] for s in SIDES]!=teams.get(m) for m in ("shots","goals")):
        return []
    return list(nets.values())


def appearance(game, obs, pid, side, keeper):
    if not obs or side not in SIDES:
        return None
    players = [r for r in obs["players"] if r["player_id"] == pid]
    goalies = [r for r in obs["goalies"] if r["player_id"] == pid]
    if any(r["side"]!=side for r in players+goalies) or len(players)>1 or len(goalies)>1:
        return None
    row = (players or [{}])[0]
    if keeper:
        if not goalies or goalies[0].get("played") != 1 or goalies[0].get("time")==0:
            return None
        row = goalies[0]
        values = {k:row.get(k) for k in ("saves","against")}
        source = row["source"]
    else:
        if goalies or row.get("role")=="G":
            return None
        values = {m:row.get(m) if obs["player_fields"].get(m)!="CONFLICT" else None for m in ("shots","goals")}
        if participation_state(row.get("played"),row.get("time"),**values,
                               conflict=bool(row.get("conflict") or row.get("duplicate_team")))!="PLAYED":
            return None
        source = obs["provenance"]
    other = "AWAY" if side=="HOME" else "HOME"
    if not team_id(game,other) or not team_id(game,side):
        return None
    return dict(player_id=pid,game_id=game["game_id"],date=game["date"],start=game.get("start_time_utc"),
                home=game["home"],away=game["away"],start_time_utc=game.get("start_time_utc"),
                actual_start_time_utc=game.get("actual_start_time_utc"),
                club_id=team_id(game,side),club=team_name(game,side),side=side,opponent_id=team_id(game,other),
                opponent=team_name(game,other),played=True,role="G" if keeper else "SKATER",
                start_role=row.get("start"),scope=local.SCOPE,source=source,version=obs["fact_version"],
                time=row.get("time"),**values)


def _history_order(item):
    g = item[0]
    at = instant(g.get("start_time_utc"))
    return g["date"], at.timestamp() if at else float("-inf"), g["game_id"]


def collect(target,side,candidates,read):
    opponent=team_id(target,{"HOME":"AWAY","AWAY":"HOME"}.get(side))
    groups={"all":[],"opponent":[],"venue":[]}
    enabled={"all":True,"opponent":bool(opponent),"venue":side in SIDES}
    unique = {}
    for history_game,player_side in candidates:
        game_id = history_game["game_id"]
        if unique.setdefault(game_id,(history_game,player_side)) != (history_game,player_side):
            unique[game_id] = None
    ordered = sorted(filter(None,unique.values()),key=_history_order,reverse=True)
    for history_game,player_side in ordered:
        if not earlier(history_game,target):
            continue
        other=team_id(history_game,"HOME" if player_side=="AWAY" else "AWAY")
        matches={"all":True,"opponent":other==opponent,"venue":side==player_side}
        wanted=[k for k in groups if enabled[k] and matches[k] and len(groups[k])<5]
        if not wanted:
            continue
        row=read(history_game,player_side)
        if row:
            for k in wanted:
                groups[k].append(row)
        if all(not enabled[k] or len(rows)==5 for k,rows in groups.items()):
            break
    return dict(groups=groups,enabled=enabled,status="ok" if groups["all"] else "empty")


def stable_history(root, target, pid, side, keeper, stamp):
    # При изменении календаря, протоколов или индекса
    # заново читаем всю выборку
    for attempt in range(4):
        try:
            return stamp, history(root, target, pid, side, keeper, stamp)
        except SourcesChanged:
            if attempt == 3:
                raise
            stamp = version(root)


def _read_history(root, stamp, calendar, pid, keeper, g,s):
    obs=report(root,stamp,json.dumps(g,sort_keys=True),str(g["game_id"]) in calendar)
    return appearance(g,obs,pid,s,keeper)


def history(root,target,pid,side,keeper,stamp):
    if not stamp[0]:
        return {"status":"uncovered"}
    with closing(sqlite3.connect((root/INDEX).resolve().as_uri()+"?mode=ro",uri=True)) as db:
        result=db.execute("""SELECT g.identity,min(f.side),max(f.side) FROM facts f
            JOIN games g USING(gid) WHERE f.pid=? AND g.finished=1 GROUP BY g.gid""",(pid,)).fetchall()
    if not result:
        if version(root) != stamp:
            raise SourcesChanged("Observation sources changed")
        return {"status":"uncovered"}
    calendar=load_calendar(root)["games"]
    candidates=[]
    for raw,lo,hi in result:
        old=json.loads(raw)
        g=calendar.get(str(old["game_id"]),{}).get("game",old)
        if lo==hi and local.canonical_game(g)==local.canonical_game(old):
            candidates.append((g,lo))

    read = partial_function(_read_history, root, stamp, calendar, pid, keeper)

    data=collect(target,side,candidates,read)
    if version(root)!=stamp:
        raise SourcesChanged("Observation sources changed")
    return data
