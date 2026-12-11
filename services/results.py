import csv
import gzip
import json
import re
import sqlite3
import zlib
from collections import Counter, defaultdict
from contextlib import ExitStack, closing
from datetime import date, datetime
from functools import lru_cache
from html import unescape
from pathlib import Path

from ice_engine.core.files import digest, file_hash, json_bytes, read_json
from ice_engine.sources.moneypuck import TEAMS as TEAM_FILE
from ice_engine.sources.moneypuck import SyncError, club, current_files, regular_id
from ice_engine.sources.moneypuck import count as team_count
from ice_engine.sources.teams import FINAL, club_code
from ice_engine.sources.teams import normalize_player_name as normalize

from engine.goalies import WORK
from engine.goalies.projections import active, actual_sides
from engine.goalies.projections import lookup as lookup_goalie

from . import ABSENT, HISTORICAL_DIRECTORY
from .fixtures import classify, now_utc


def bench(db, gid):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='mp_bench'").fetchone():
        return []
    row = db.execute(
        "SELECT b.entries FROM mp_bench b JOIN mp_early e ON e.gid=b.gid AND e.sha=b.sha WHERE b.gid=?",
        (gid,),
    ).fetchone()
    return json.loads(row[0]) if row else []


def available(db):
    return (
        db.execute("SELECT 1 FROM sqlite_master WHERE name='mp_early'").fetchone()
        is not None
    )


def resolve_name(name, last, seconds, players, directory):
    # Сопоставляем тёзок в одной команде по полному времени на льду
    exact = {
        player_id
        for player_id, (label, _, _) in players.items()
        if player_id in directory or normalize(label) == name
    }
    if len(exact) != 1:
        candidates = set()
        for player_id, (label, _, full) in players.items():
            if full != seconds or (exact and player_id not in exact):
                continue
            actual = normalize(label)
            small, large = sorted((name, actual), key=len)
            it = iter(large)
            similar = (
                len(small) >= 6
                and len(large) - len(small) <= 2
                and all(ch in it for ch in small)
            )
            if actual[:1] == name[:1] and (actual.endswith(last) or similar):
                candidates.add(player_id)
        exact = candidates
    return {player_id: players[player_id][:2] for player_id in exact}


DATABASE = Path("data/database/results.sqlite")
ARCHIVE = Path("data/database/moneypuck.sqlite")
VERSION = 4


def connect(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=15)


def lookup(project, gid, *, details=False):
    path = project / DATABASE
    if not path.is_file():
        return None
    reserves = []
    cols = "summary,detail" if details else "summary"
    with closing(connect(path)) as db:
        row = db.execute(f"SELECT {cols} FROM results WHERE gid=?", (int(gid),)).fetchone()
        if not row:
            if available(db):
                row = db.execute(f"SELECT {cols} FROM mp_early WHERE gid=?", (int(gid),)).fetchone()
                if row and details:
                    reserves = bench(db,gid)
    if not row:
        return None
    game = json.loads(row[0])
    if details:
        game["detail"] = json.loads(zlib.decompress(row[1])) if row[1] else archive_detail(project, game)
        if reserves:
            game["detail"]["goalies"].extend(reserves)
    return game


def summaries(project, season, *, early=True):
    path = project / DATABASE
    if not path.is_file():
        return {}
    with closing(connect(path)) as db:
        rows = {game_id:json.loads(raw) for game_id,raw in db.execute(
            "SELECT gid,summary FROM results WHERE season=?", (int(season),))}
        if early and available(db):
            for game_id,raw in db.execute("SELECT gid,summary FROM mp_early WHERE season=?", (int(season),)):
                rows.setdefault(game_id,json.loads(raw))
        return rows


# Читаем матчи из одной версии базы.
# Карточки игроков остаются в сжатом виде
def meetings(project, games):
    path = project / DATABASE
    if not games or not path.is_file():
        return {}
    with closing(connect(path)) as db:
        sql = "SELECT gid,summary FROM results WHERE gid IN (" + ",".join("?" * len(games)) + ")"
        found = {game_id: json.loads(raw) for game_id, raw in db.execute(sql, tuple(games))}
        if available(db):
            for game_id, raw in db.execute(sql.replace("FROM results ", "FROM mp_early "), tuple(games)):
                found.setdefault(game_id, json.loads(raw))
    return {game_id: row for game_id, row in found.items() if all(
        row[k] == games[game_id][k] for k in ("date", "home", "away", "season"))}


# Учитываем обозначения клуба PHX в календаре и ARI в ранних данных MoneyPuck
def _source_club(code, year):
    return "ARI" if code == "PHX" and year <= 2009 else code


def _calendar_club(code, year):
    return "PHX" if code == "ARI" and year <= 2009 else code


# Получаем итоговые показатели обеих команд из общей таблицы
def team_games(path):
    games = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        header = next(rows)
        fields = [header.index(k) for k in (
            "gameId", "season", "gameDate", "team", "opposingTeam", "home_or_away",
            "iceTime", "goalsFor", "shotsOnGoalFor")]
        situation = header.index("situation")
        for row in rows:
            if row[situation] != "all":
                continue
            key, year, game_date, name, other, side, seconds, goals, shots = (row[i] for i in fields)
            game_id = regular_id(key, int(year))
            if game_id is None or side not in SIDES:
                continue
            home, away = (club(name), club(other)) if side == "HOME" else (club(other), club(name))
            # Если команда указана своим соперником,
            # определяем стороны по событиям матча
            if home == away:
                continue
            day = datetime.strptime(game_date, "%Y%m%d").date().isoformat()
            game = games.setdefault(game_id, dict(game_id=game_id, season=int(year), date=day, home=home, away=away))
            if (home, away, day) != (game["home"], game["away"], game["date"]):
                raise ValueError(f"MoneyPuck: неоднозначная пара команд {game_id}")
            values = team_count(seconds), team_count(goals), team_count(shots)
            if side in game and game[side] != values:
                raise ValueError(f"MoneyPuck: повторная строка команды {game_id}")
            game[side] = values
    result = {}
    for game_id, game in games.items():
        if not all(s in game for s in SIDES):
            continue
        duration, goals, shots = zip(*(game.pop(s) for s in SIDES))
        if min(duration) < 3600 or max(duration) > 3900:
            continue
        # Для матчей с овертаймом учитываем броски только за первые три периода
        reg = max(duration) == 3600 and goals[0] != goals[1]
        result[game_id] = game | dict(reg=reg, goals=list(goals) if reg else [min(goals)] * 2,
                                  shots=list(shots) if reg else None, source="MONEYPUCK_TEAMS")
    return result


# В старых сезонах берём события MoneyPuck даже при расхождении
# с итогом игрока на один бросок
def archived_games(project, games):
    if not (project / ARCHIVE).is_file():
        return
    calendar = project / "data/database/calendar.sqlite"
    dated = {}
    if calendar.is_file():
        with closing(connect(calendar)) as db:
            dated = {game_id: json.loads(obj) for game_id, obj in db.execute(
                "SELECT gid,identity FROM games WHERE game_type=2 AND gid<2008020001")}
    with closing(connect(project / ARCHIVE)) as db:
        sql = ("SELECT g.game_id,g.season,g.game_date,g.home,g.away,h.goals_60,a.goals_60,h.sog_60,a.sog_60 "
               "FROM games g JOIN team_games h ON g.game_id=h.game_id AND h.side='HOME' AND h.team=g.home "
               "JOIN team_games a ON g.game_id=a.game_id AND a.side='AWAY' AND a.team=g.away "
               "WHERE g.game_type=2 AND g.has_shots=1 AND g.metadata_conflict=0")
        for game_id, year, day, home, away, hg, ag, hs, als in db.execute(sql):
            if None in (hg, ag, hs, als):
                continue
            other = dated.get(game_id, {})
            if not day and (home, away) == tuple(_source_club(other.get(s), year) for s in ("home", "away")):
                day = other["date"]
            if not day:
                continue
            game = games.setdefault(game_id, dict(game_id=game_id, season=year, date=day, home=home, away=away,
                                              reg=hg != ag, goals=[team_count(hg), team_count(ag)],
                                              shots=None, source="MONEYPUCK_EVENTS"))
            if (day, home, away) == (game["date"], game["home"], game["away"]) and game["shots"] is None:
                game["shots"] = [team_count(hs), team_count(als)]


def _need_events(game, skaters, nets):
    return not game["reg"] or any(len({row[0] for row in group}) < len(SIDES) for group in (skaters, nets))


def _detail(game, skaters, nets, events):
    goals, shots, allowed, faced = (Counter() for _ in range(4))
    totals = Counter()
    for side, shooter, keeper, empty, goal in events:
        totals[side] += 1
        if shooter:
            shots[side, shooter] += 1
            goals[side, shooter] += goal
        if not empty and keeper:
            opposite = "HOME" if side == "AWAY" else "AWAY"
            faced[opposite, keeper] += 1
            allowed[opposite, keeper] += goal
    if not game["reg"] and events:
        game["shots"] = [totals[side] for side in SIDES]
    # Если состава нет, определяем участников по событиям матча.
    # Для второй команды сохраняем статистику из её таблицы
    listed_skaters = {r[0] for r in skaters}
    listed_nets = {r[0] for r in nets}
    extra_skaters = [(side, player_id, None, None, None, goals[side, player_id], value)
                     for (side, player_id), value in sorted(shots.items()) if side not in listed_skaters]
    extra_nets = [(side, player_id, None, None, allowed[side, player_id], value)
                  for (side, player_id), value in sorted(faced.items()) if side not in listed_nets]
    players, goalies = [], []
    for side, player_id, name, role, time, player_goals, player_shots in skaters + extra_skaters:
        if not game["reg"]:
            time = None
            player_goals, player_shots = (goals[side, player_id], shots[side, player_id]) if events else (None, None)
        players.append(dict(side=side, player_id=player_id, name=name, role=role, time=time, goals=player_goals, shots=player_shots))
    for side, player_id, name, time, player_goals, player_shots in nets + extra_nets:
        if not game["reg"]:
            time = None
            player_goals, player_shots = (allowed[side, player_id], faced[side, player_id]) if (side, player_id) in faced else (None, None)
        played = 1 if time or player_shots else 0 if time == 0 else None
        saves = player_shots - player_goals if player_shots is not None and player_goals is not None and player_shots >= player_goals else None
        goalies.append(dict(side=side, player_id=player_id, name=name, played=played, time=time, start=None,
                            shots=player_shots, against=player_goals, saves=saves, source="MONEYPUCK_CSV" if game["reg"] and side in listed_nets
                            else "MONEYPUCK_EVENTS"))
    data = dict(players=players, goalies=goalies)
    if extra_skaters:
        data["source"] = "MONEYPUCK_CSV_AND_EVENTS" if skaters and game["reg"] else "MONEYPUCK_EVENTS"
    return data


def _archive_rows(db, gid, game, table, fields):
    sql = (f"SELECT side,player_id,name,{fields},team,opponent FROM {table} "
                   "WHERE game_id=? AND game_date=? AND situation='all' AND player_id>0")
    for side, player_id, name, *values, team, opponent in db.execute(sql, (gid, game["date"])):
        if side in SIDES and team == game[side.lower()] and opponent == game["away" if side == "HOME" else "home"]:
            yield side, player_id, name, *values


def archive_detail(project, game):
    if not (project / ARCHIVE).is_file():
        return dict(players=[], goalies=[])
    game_id = game["game_id"]
    game = game | {s: _source_club(game[s], game["season"]) for s in ("home", "away")}
    with closing(connect(project / ARCHIVE)) as db:
        skaters = list(_archive_rows(db, game_id, game, "skaters", "position,toi_seconds,goals,sog"))
        nets = list(_archive_rows(db, game_id, game, "goalies", "toi_seconds,goals_against,sog_against"))
        events = []
        if _need_events(game, skaters, nets):
            events = db.execute("SELECT side,player_id,goalie_id,empty_net,goals FROM shots "
                                "WHERE game_id=? AND period BETWEEN 1 AND 3 AND sog=1 AND home=? AND away=?",
                                (game_id, game["home"], game["away"])).fetchall()
        return _detail(game, skaters, nets, events)


def snapshot_detail(game, files):
    year, game_id = game["season"], game["game_id"]
    roster = money_rosters(files[f"by_game/Skaters_{year}.csv"], year).get(game_id, {})
    skaters = [(side, player_id, r["name"], r["role"], r["time"], r["goals"], r["shots"])
               for (side, player_id), (day, team, opponent, r) in roster.items()
               if day == game["date"].replace("-", "") and team == game[side.lower()]
               and opponent == game["away" if side == "HOME" else "home"]]
    nets = []
    for row in money_nets(files[f"by_game/Goalies_{year}.csv"], year).get(game_id, []):
        side = row["home_or_away"]
        if (side in SIDES and club(row["playerTeam"]) == game[side.lower()]
                and club(row["opposingTeam"]) == game["away" if side == "HOME" else "home"]
                and row["gameDate"] == game["date"].replace("-", "") and int(row["playerId"]) > 0):
            nets.append((side, int(row["playerId"]), row["name"], count(row["icetime"]),
                         count(row["goals"]), count(row["ongoal"])))
    events = []
    if _need_events(game, skaters, nets):
        raw = money_shot_events(files[f"shots/shots_{year}.csv"], year).get(game_id, ())
        events = [(side, player_id, keeper, empty, goal) for h, a, side, player_id, keeper, empty, goal in raw
                  if (h, a) == (game["home"], game["away"]) and side in SIDES]
    return _detail(game, skaters, nets, events)


def _choose_result(conflicts, gid, group, side, pid, field, local, old, new):
    if new is None or new == old or local == new:
        return local
    if local is None or local == old:
        return new
    conflicts.append((gid, group, side, pid, field, old, local, new))
    return local


def _result_index(gid, rows):
    result = {(row["side"], row["player_id"]): row for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"MoneyPuck: неоднозначный участник матча {gid}")
    return result


# Сравнение двух выгрузок до учёта локальных исправлений
def _merge_result(gid, saved, previous, incoming, conflicts):
    saved["reg"] = _choose_result(conflicts, gid, "teams", "", 0, "reg", saved["reg"], previous["reg"], incoming["reg"])
    for field in ("shots", "goals"):
        if incoming.get(field) is None:
            continue
        local = saved.get(field) or [None, None]
        old = previous.get(field) or [None, None]
        saved[field] = [_choose_result(conflicts, gid, "teams", side, 0, field, local[i], old[i], incoming[field][i])
                        for i, side in enumerate(SIDES)]
    if not incoming.get("detail"):
        return
    if not saved.get("detail"):
        saved["detail"] = incoming["detail"]
        return

    # Порядок строк и пропуски в выгрузке не меняют уже опубликованный состав
    for group in ("players", "goalies"):
        rows = saved["detail"][group]
        current = _result_index(gid, rows)
        prior = _result_index(gid, (previous.get("detail") or {}).get(group, []))
        for key, row in _result_index(gid, incoming["detail"][group]).items():
            if key not in current:
                rows.append(row)
                continue
            target = current[key]
            old = prior.get(key, {})
            for field, value in row.items():
                if field in ("side", "player_id") or value is None or value == old.get(field):
                    continue
                target[field] = _choose_result(conflicts, gid, group, *key, field, target.get(field), old.get(field), value)


def _encode_detail(value):
    return zlib.compress(json_bytes(value), 1) if value else None


def _decode_detail(blob):
    return json.loads(zlib.decompress(blob)) if blob else None


# Поправки сохраняем одной транзакцией.
# При неполной выгрузке оставляем прежние значения
def refresh(project):
    root = project / "data/moneypuck"
    manifest = read_json(root / "current.json")
    seasons = manifest["seasons"]
    common = max(seasons.values(), key=lambda s: s["checked_at"])["files"][TEAM_FILE]
    archive = project / ARCHIVE
    signatures = {y: digest([VERSION] + [snapshot["files"][key]["sha256"] for key in
                              (f"by_game/Skaters_{y}.csv", f"by_game/Goalies_{y}.csv", f"shots/shots_{y}.csv")])
                  for y, snapshot in seasons.items()}
    key = digest([VERSION, common["sha256"], signatures, archive.stat().st_mtime_ns if archive.exists() else None])
    path = project / DATABASE
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=30)) as db, ExitStack() as cleanup:
        db.execute("CREATE TABLE IF NOT EXISTS meta (name TEXT PRIMARY KEY, value TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS results (gid INTEGER PRIMARY KEY, season INTEGER NOT NULL, "
                   "summary TEXT NOT NULL, detail BLOB)")
        db.execute("CREATE INDEX IF NOT EXISTS results_year ON results(season)")
        db.execute("CREATE TABLE IF NOT EXISTS money_source (gid INTEGER PRIMARY KEY, summary TEXT NOT NULL, detail BLOB)")
        db.execute("CREATE TABLE IF NOT EXISTS money_conflicts (version TEXT, gid INTEGER, category TEXT, "
                   "side TEXT, player_id INTEGER, field TEXT, prior, confirmed, incoming)")
        revision = db.execute("PRAGMA data_version").fetchone()
        meta = dict(db.execute("SELECT name,value FROM meta"))
        if meta.get("version") == key and meta.get("selective") == "1":
            return dict(changed=0, games=db.execute("SELECT count(*) FROM results").fetchone()[0])
        # Перед расчётом прогнозов освобождаем сезонные таблицы
        for reader in (money_rosters, money_nets, money_shot_events):
            cleanup.callback(reader.cache_clear)
        source = root / common["file"]
        if file_hash(source) != common["sha256"]:
            raise ValueError("Повреждена сводка MoneyPuck")
        games = team_games(source)
        archived_games(project, games)
        old = {game_id: json.loads(raw) for game_id, raw in db.execute("SELECT gid,summary FROM results")}
        updates, sources, conflicts = [], [], []
        baseline = {game_id: (summary, detail) for game_id, summary, detail in
                    db.execute("SELECT gid,summary,detail FROM money_source")}
        missing = old.keys() - games.keys()
        if not games or any(game_id in baseline or old[game_id]["source"] != "LOCAL_CORRECTION" for game_id in missing):
            raise ValueError("Неполная история MoneyPuck")
        for game_id, game in games.items():
            year = str(game["season"])
            previous = old.get(game_id)
            if previous and previous["source"] == "MONEYPUCK_TEAMS" and game["source"] == "MONEYPUCK_EVENTS":
                raise ValueError(f"В полной выгрузке пропал итог матча {game_id}")
            same = previous and game["date"] == previous["date"] and all(
                game[k] == _source_club(previous[k], int(year)) for k in ("home", "away"))
            source_summary, source_detail = baseline.get(game_id, (None, None))
            detail = None
            if year in seasons:
                if (same and source_summary and meta.get(year) == signatures[year]
                        and game["reg"] == json.loads(source_summary)["reg"]):
                    if not game["reg"]:
                        game["shots"] = json.loads(source_summary)["shots"]
                    detail = source_detail
                else:
                    files = {k: root / reference["file"] for k, reference in seasons[year]["files"].items()}
                    value = snapshot_detail(game, files)
                    if value["players"] or value["goalies"]:
                        detail = _encode_detail(value)
            for side in ("home", "away"):
                game[side] = _calendar_club(game[side], game["season"])
            summary = json_bytes(game).decode()
            if same and (source_summary, source_detail) == (summary, detail):
                continue
            sources.append((game_id, summary, detail))
            if not previous and source_summary and available(db):
                # До первой выгрузки за сезон поправка могла попасть
                # в суточную запись
                early = db.execute("SELECT summary,detail FROM mp_early WHERE gid=?", (game_id,)).fetchone()
                if early:
                    saved = json.loads(early[0])
                    prior = json.loads(source_summary)
                    if (saved.get("corrected_shots") and
                            canonical_game(saved) == canonical_game(prior) == canonical_game(game)):
                        saved.update(source=game["source"], detail=_decode_detail(early[1]))
                        prior["detail"] = _decode_detail(source_detail)
                        _merge_result(game_id, saved, prior, game | dict(detail=_decode_detail(detail)), conflicts)
                        detail = _encode_detail(saved.pop("detail"))
                        summary = json_bytes(saved).decode()
            if same:
                # При первом запуске фиксируем исходные значения,
                # сохраняя уже исправленные матчи
                if source_summary is None:
                    continue
                blob = db.execute("SELECT detail FROM results WHERE gid=?", (game_id,)).fetchone()[0]
                saved = previous | dict(detail=_decode_detail(blob))
                prior = json.loads(source_summary) | dict(detail=_decode_detail(source_detail))
                _merge_result(game_id, saved, prior, game | dict(detail=_decode_detail(detail)), conflicts)
                value = saved.pop("detail")
                if saved == previous and value == _decode_detail(blob):
                    continue
                if saved["goals"] != previous["goals"]:
                    saved.pop("final_score", None)
                    saved.pop("last_period_type", None)
                summary = json_bytes(saved).decode()
                detail = _encode_detail(value)
            updates.append((game_id, game["season"], summary, detail))
        if read_json(root / "current.json") != manifest:
            raise ValueError("Поставка MoneyPuck сменилась во время импорта")
        with db:
            db.execute("BEGIN IMMEDIATE")
            if revision != db.execute("PRAGMA data_version").fetchone():
                raise ValueError("База результатов изменилась во время импорта")
            db.executemany("INSERT INTO results VALUES (?,?,?,?) ON CONFLICT(gid) DO UPDATE SET "
                           "summary=excluded.summary,detail=excluded.detail "
                           "WHERE results.summary!=excluded.summary OR results.detail IS NOT excluded.detail", updates)
            changed = db.total_changes
            db.executemany("INSERT OR REPLACE INTO money_source VALUES (?,?,?)", sources)
            db.executemany("INSERT INTO money_conflicts VALUES (?,?,?,?,?,?,?,?,?)",
                           ((key, *row) for row in conflicts))
            db.executemany("INSERT OR REPLACE INTO meta VALUES (?,?)",
                           {"selective": "1", "version": key, "teams": common["sha256"], **signatures}.items())
    return dict(changed=changed, games=len(games) + len(missing))


# Расчёт игрового времени по сменам за первые три периода
SHIFT_REPORTS = "data/moneypuck/shift_reports"
PLAYER = re.compile(r'<td\b[^>]*class="playerHeading[^"]*"[^>]*>\s*\d+\s+([^<]+)</td>', re.I)
ROWS = re.compile(r"<tr\b[^>]*>((?:(?!<tr\b).)*?)</tr>", re.I | re.S)
CELLS = re.compile(r"<td\b[^>]*>([^<>]*)</td>", re.I)
CLOCK = re.compile(r"(\d{1,3}):([0-5]\d)\Z")
SUMMARY = ("Per", "SHF", "AVG", "TOI", "EV TOT", "PP TOT", "SH TOT")


def text(value):
    return " ".join(unescape(value).split())


def shift_seconds(value):
    match = CLOCK.fullmatch(value)
    if not match:
        raise ValueError("Invalid shift-report clock")
    return int(match[1]) * 60 + int(match[2])


def period_time(section):
    rows = (tuple(text(cell) for cell in CELLS.findall(row)) for row in ROWS.findall(section))
    for row in rows:
        if row == SUMMARY:
            break
    else:
        return None
    periods = {}
    totals = [0, 0, 0]
    for row in rows:
        if not any(row):
            continue
        if len(row) != 7:
            return None
        period, _, _, duration, ev, pp, sh = row
        total = shift_seconds(duration)
        parts = [shift_seconds(part) for part in (ev, pp, sh)]
        if total != sum(parts):
            return None
        if period == "TOT":
            if periods and total == sum(periods.values()) and totals == parts:
                return total, sum(value for number, value in periods.items() if number <= 3)
            return None
        number = 4 if period == "OT" else int(period)
        totals = [old + value for old, value in zip(totals, parts)]
        if number not in (1, 2, 3, 4) or number in periods or total > (300 if number == 4 else 1200):
            return None
        periods[number] = total
    return None


@lru_cache(maxsize=3)
def player_directory(path):
    if path.stem != file_hash(path):
        raise ValueError("Invalid MoneyPuck player directory")
    names = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            player_id = int(row["playerId"])
            name = row["name"]
            if player_id <= 0 or not name:
                continue
            # В некоторых протоколах буквы с диакритическими знаками пропущены
            for label in {normalize(name), normalize(name.encode("ascii", "ignore").decode("ascii"))} - {""}:
                names[label][player_id] = name, row.get("position")
    return names


def report_times(doc, game, side, directory, *, participants=None, starters=None, jerseys=None):
    doc = doc.replace("MONTRAL CANADIENS", "MONTREAL CANADIENS")
    season = game["season"]
    expected_title = "Home Team" if side == "HOME" else "Away Team"
    actual_team = re.search(r'<td\b[^>]*class="teamHeading[^"]*"[^>]*>([^<]+)', doc, re.I)
    headings = list(PLAYER.finditer(doc))
    if not headings or not actual_team or club_code(text(actual_team[1]), season) != game[side.lower()]:
        return {}
    header = doc[:headings[0].start()]
    day = date.fromisoformat(game["date"])
    date_label = day.strftime("%B ") + str(day.day) + day.strftime(", %Y")
    opponents = re.findall(r'<img\b[^>]*src="[^"]*htmlreports/images/logoc[^"]+"[^>]*alt="([^"]+)"', header, re.I)
    scores = re.findall(r'<td\b[^>]*font-size:\s*40px;[^>]*>\s*(\d+)\s*</td>', header, re.I)
    if (f"<title>Time On Ice Report {expected_title}</title>" not in header or date_label not in header
            or f">Game {game['game_id'] % 10000:04d}<" not in header or ">Final<" not in header
            or [club_code(text(label), season) for label in opponents[:2]] != [game["away"], game["home"]]
            or list(map(int, reversed(scores))) != game.get("final_score")):
        return {}
    found = {}
    repeated = set()
    for i, heading in enumerate(headings):
        last, comma, first = text(heading[1]).partition(",")
        options = directory.get(normalize(first + " " + last), {}) if comma else {}
        end = headings[i+1].start() if i+1 < len(headings) else len(doc)
        try:
            clock = period_time(doc[heading.end():end])
        except ValueError:
            continue
        if not clock or clock[0] <= 0 or not 0 <= clock[1] <= 3600:
            continue
        if game.get("last_period_type") == "REG" and clock[0] != clock[1]:
            continue
        if participants is not None:
            options = resolve_name(normalize(first+" "+last), normalize(last), clock[0], participants, options)
        if len(options) != 1:
            continue
        player_id, (name, role) = next(iter(options.items()))
        if jerseys is not None:
            number = int(re.search(r">\s*(\d+)\s+", heading[0])[1])
            if number in jerseys:
                raise ValueError("Повторный номер в составе")
            jerseys[number] = player_id
        if starters is not None and role == "G":
            for shift in ROWS.findall(doc[heading.end():end]):
                cells = [text(c) for c in CELLS.findall(shift)]
                if len(cells) == 6 and cells[:2] == ["1", "1"] and cells[2].split("/")[0].strip() in ("0:00", "00:00"):
                    starters.append((player_id, int(re.search(r">\s*(\d+)\s+", heading[0])[1])))
        if player_id in found:
            repeated.add(player_id)
        found[player_id] = dict(name=name, role=role, time=clock[1], played=True)
    return {(side, player_id): row for player_id, row in found.items() if player_id not in repeated}


def local_shift_times(project, game):
    if game.get("last_period_type") not in ("REG", "OT", "SO") or not game.get("final_score"):
        return {}
    folder = project / SHIFT_REPORTS / str(game["game_id"])
    if not folder.is_dir():
        return {}
    try:
        lookup = current_files(project, game["season"]).get("allPlayersLookup.csv")
        directory = player_directory(lookup) if lookup else {}
    except (*ABSENT, SyncError):
        return {}
    clocks = {}
    for side, tag in (("HOME", "TH"), ("AWAY", "TV")):
        try:
            with gzip.open(folder / f"{tag}.html.gz", "rt", encoding="utf-8-sig") as stream:
                clocks.update(report_times(stream.read(), game, side, directory))
        except (*ABSENT, EOFError):
            continue
    return clocks


# Подготовка командной и индивидуальной статистики матча
SIDES = ("HOME", "AWAY")
TEAMS = ("homeTeam", "awayTeam")
SCOPE = "REGULATION_P1_P3"
IDENTITY = ("game_id", "date", "season", "home", "away")
EDA = "data/database/moneypuck.sqlite"


def count(value):
    number = float(value) if value is not None else -1.0
    return int(number) if number.is_integer() and number >= 0 else None


def close_counts(players, totals):
    return (
        totals is not None
        and [sum(value for (team, _), value in players.items() if team == side) for side in SIDES] == totals
    )


def canonical_game(row):
    return {key: row[key] for key in IDENTITY}


# Расчёт командных показателей по событиям матча
def archive_teams(project, game_id):
    path = project / EDA
    if not path.is_file():
        return None
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        row = db.execute("SELECT * FROM games WHERE game_id=? AND eligible_team=1", (game_id,)).fetchone()
        if row is None:
            return None
        team_rows = {r["side"]: r for r in db.execute("SELECT * FROM team_games WHERE game_id=?", (game_id,))}
        game = {key: row[key] for key in ("game_id", "season", "home", "away")}
        game["date"] = row["game_date"]
        if set(team_rows) != set(SIDES) or any(
            team_rows[side]["team"] != game[side.lower()]
            or team_rows[side]["opponent"] != game[other.lower()]
            for side, other in zip(SIDES, reversed(SIDES), strict=True)
        ):
            return None
        teams = {
            metric: [count(team_rows[side][column]) for side in SIDES]
            for metric, column in (("goals", "goals_60"), ("shots", "sog_60"))
        }
        teams = {metric: values for metric, values in teams.items() if None not in values}
        goals = teams.get("goals")
        reg = bool(
            goals and goals[0] != goals[1] and goals == [count(team_rows[s]["event_goals"]) for s in SIDES]
        )
        return game, teams, reg, bool(row["eligible_player"])


def archive_players(project, game, teams, regulation, complete):
    path = (project / EDA).resolve().as_uri() + "?mode=ro"
    players = {}
    with closing(sqlite3.connect(path, uri=True)) as db:
        for table in ("skaters", "goalies"):
            for side, team, opponent, player_id, name, role, time in db.execute(
                f"SELECT side,team,opponent,player_id,name,position,toi_seconds FROM {table} "
                "WHERE game_id=? AND situation='all' AND game_date=?",
                (game["game_id"], game["date"]),
            ):
                if (
                    side in SIDES
                    and team == game[side.lower()]
                    and opponent == game[SIDES[side == "HOME"].lower()]
                    and player_id > 0
                ):
                    ice = count(time)
                    row = {
                        "name": name,
                        "role": "G" if table == "goalies" else role,
                        "time": ice if regulation and ice is not None and ice <= 3600 else None,
                    }
                    if regulation and ice and 0 < ice <= 3600:
                        row["played"] = True
                    players[side, player_id] = row
        if not complete or not players:
            return players, set()
        events = db.execute(
            "SELECT side,team,player_id,SUM(goals),SUM(sog) FROM shots "
            "WHERE game_id=? AND period BETWEEN 1 AND 3 GROUP BY side,team,player_id",
            (game["game_id"],),
        )
        by_player = {"goals": {}, "shots": {}}
        for side, team, player_id, goals, shots in events:
            if (side, player_id) in players and team == game[side.lower()]:
                for metric, value in (("goals", goals), ("shots", shots)):
                    if (value := count(value)) is not None:
                        by_player[metric][side, player_id] = value
    verified = {metric for metric, values in by_player.items() if close_counts(values, teams.get(metric))}
    for metric in verified:
        for key, row in players.items():
            row[metric] = by_player[metric].get(key, 0)
    return players, verified


@lru_cache(maxsize=3)
def money_rosters(path, year):
    if path.stem != file_hash(path):
        raise ValueError("Invalid MoneyPuck object")
    matches = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["situation"] != "all":
                continue
            game_id = regular_id(row["gameId"], year)
            if game_id is None or row["home_or_away"] not in SIDES:
                continue
            player_id = int(row["playerId"])
            key = row["home_or_away"], player_id
            value = (
                row["gameDate"],
                club(row["playerTeam"]),
                club(row["opposingTeam"]),
                {
                    "name": row["name"],
                    "role": row["position"],
                    "time": count(row["icetime"]),
                    "goals": count(row["I_F_goals"]),
                    "shots": count(row["I_F_shotsOnGoal"]),
                },
            )
            if player_id <= 0 or (key in matches[game_id] and value != matches[game_id][key]):
                raise ValueError(f"Ambiguous MoneyPuck player {game_id}/{player_id}")
            matches[game_id][key] = value
    return matches


def current_money(project, game, files=None):
    year = game["season"]
    try:
        path = (current_files(project, year) if files is None else files).get(f"by_game/Skaters_{year}.csv")
        rows = money_rosters(path, year).get(game["game_id"], {}) if path else {}
    except (*ABSENT, SyncError):
        return {}
    return {
        key: row
        for key, (date, team, opponent, row) in rows.items()
        if date == game["date"].replace("-", "")
        and team == game[key[0].lower()]
        and opponent == game[SIDES[key[0] == "HOME"].lower()]
    }


@lru_cache(maxsize=3)
def money_shot_events(path, year):
    if path.stem != file_hash(path):
        raise ValueError("Invalid MoneyPuck shot object")
    events = defaultdict(dict)
    inconsistent = set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if (
                row["season"] != str(year)
                or row["event"] not in ("SHOT", "GOAL")
                or not 1 <= int(row["period"]) <= 3
            ):
                continue
            game_id = regular_id(row["game_id"], year)
            if game_id is None:
                continue
            event = count(row["id"])
            value = (
                club(row["homeTeamCode"]),
                club(row["awayTeamCode"]),
                row["team"],
                count(row["shooterPlayerId"]),
                count(row.get("goalieIdForShot") or "0"),
                count(row.get("shotOnEmptyNet")),
                int(row["event"] == "GOAL"),
            )
            if not event or event in events[game_id] or count(row["shotWasOnGoal"]) != 1:
                inconsistent.add(game_id)
            events[game_id][event] = value
    return {game_id: tuple(rows.values()) for game_id, rows in events.items() if game_id not in inconsistent}


def current_money_shots(project, game, files=None):
    year = game["season"]
    try:
        path = (current_files(project, year) if files is None else files).get(f"shots/shots_{year}.csv")
        events = money_shot_events(path, year).get(game["game_id"], ()) if path else ()
    except (*ABSENT, SyncError):
        return {}
    if any(
        (home, away) != (game["home"], game["away"]) or side not in SIDES or not player_id
        for home, away, side, player_id, *_ in events
    ):
        return {}
    if len({player_id for _, _, _, player_id, *_ in events}) != len({(side, player_id) for _, _, side, player_id, *_ in events}):
        return {}
    return Counter((side, player_id) for _, _, side, player_id, *_ in events)


@lru_cache(maxsize=3)
def money_nets(path, year):
    if file_hash(path) != path.stem:
        raise ValueError("Invalid goalie object")
    result = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            if r["situation"] == "all" and r["position"] == "G":
                result[regular_id(r["gameId"], year)].append(r)
    return result


def verified_nets(files, game, teams):
    year = game["season"]
    game_id = game["game_id"]
    rows = money_nets(files[f"by_game/Goalies_{year}.csv"], year).get(game_id, [])
    events = money_shot_events(files[f"shots/shots_{year}.csv"], year).get(game_id, ())
    if not rows or not events or {goalie_row["home_or_away"] for goalie_row in rows} != set(SIDES):
        return []
    by_id = {int(goalie_row["playerId"]): goalie_row for goalie_row in rows}
    if len(by_id) != len(rows):
        return []
    net, goals, totals = Counter(), Counter(), Counter()
    for home, away, side, author, player_id, empty, goal in events:
        if (home, away) != (game["home"], game["away"]) or not author or side not in SIDES:
            return []
        totals["shots", side] += 1
        totals["goals", side] += goal
        if empty == 1 and player_id == 0:
            continue
        if empty != 0 or not player_id or player_id not in by_id or by_id[player_id]["home_or_away"] == side:
            return []
        net[player_id] += 1
        goals[player_id] += goal
    if any([totals[m, s] for s in SIDES] != teams.get(m) for m in ("shots", "goals")):
        return []
    result = []
    for player_id, goalie_row in by_id.items():
        side = goalie_row["home_or_away"]
        ice_seconds = count(goalie_row["icetime"])
        if (
            player_id <= 0
            or ice_seconds is None
            or ice_seconds > 3600
            or club(goalie_row["playerTeam"]) != game[side.lower()]
            or club(goalie_row["opposingTeam"]) != game["home" if side == "AWAY" else "away"]
            or goalie_row["gameDate"] != game["date"].replace("-", "")
            or net[player_id] != count(goalie_row["ongoal"])
            or goals[player_id] != count(goalie_row["goals"])
            or not ice_seconds
            and net[player_id]
        ):
            return []
        result.append(
            dict(
                side=side,
                player_id=player_id,
                name=goalie_row["name"],
                played=int(ice_seconds > 0),
                time=ice_seconds,
                start=None,
                shots=net[player_id],
                against=goals[player_id],
                saves=net[player_id] - goals[player_id],
                source="MONEYPUCK_NET_CHECKED",
            )
        )
    if any(sum(goalie_row["time"] for goalie_row in result if goalie_row["side"] == s) > 3600 for s in SIDES):
        return []
    return result


def money_games(path):
    if file_hash(path) != path.stem:
        raise ValueError("MoneyPuck game snapshot checksum mismatch")
    rows = json.loads(path.read_bytes())["games"]
    games = {r["game_id"]: r for r in rows}
    if len(games) != len(rows):
        raise ValueError("Duplicate game")
    return games


def money_snapshot(project, game):
    files = current_files(project, game["season"])
    path = files.get("games.json")
    row = money_games(path).get(game["game_id"]) if path else None
    if row and canonical_game(row) != canonical_game(game):
        raise ValueError("Game identity mismatch")
    return files, row or {}


# Учитываем сейвы отдельно от собственных бросков вратаря
def goalie_facts(project, game, players, teams):
    result = []
    # Учитываем роль вратаря только в том матче, для которого она подтверждена
    # Не переносим броски соперника на вышедшего вратаря без подтверждения

    path = project / WORK / "active.json"
    if not path.exists():
        return []
    game_id = game["game_id"]
    item = active(path, path.stat().st_mtime_ns)["releases"].get(str(game_id))
    reference = lookup_goalie(project, game_id, item[0]) if item else None
    if not reference:
        return []
    folder, card = reference
    if card["clubs"] != [game["home"], game["away"]] or str(card["day"]) != game["date"]:
        return []
    for i, block in enumerate(actual_sides(folder, game_id) or []):
        rows = block["players"]
        starters = [x["id"] for x in rows if x.get("start") == 1 and x.get("played") == 1]
        closed = all(
            metric in teams
            and all(type(r.get(key)) is int and r[key] >= 0 for r in rows)
            and sum(r[key] for r in rows) + (block.get("empty_goals") or 0) == teams[metric][1 - i]
            for key, metric in (("shots", "shots"), ("against", "goals"))
        )
        for r in rows:
            if not r.get("id") or r["id"] <= 0:
                continue
            value = {k: r.get(k) for k in ("time", "shots", "saves", "against", "played", "start")}
            if len(starters) != 1 or value["played"] != 1:
                value["start"] = None
            if not closed or r.get("saves") != r["shots"] - r["against"]:
                value.update(shots=None, against=None, saves=None)
            result.append(
                dict(side=SIDES[i], player_id=r["id"], name=r.get("name"), source="R1_ARCHIVE", **value)
            )
    return result


# Для роли вратаря и времени за три периода используем дополнительные сведения
# Ограничиваем их применение полями, которые отсутствуют в таблицах MoneyPuck
def _supplement(project, game, reg):
    clocks = {}
    if not reg:
        try:
            clocks = local_shift_times(project, game)
        except (*ABSENT, EOFError, IndexError, SyncError):
            pass
    try:
        # Определяем стартового вратаря по сохранённой заявке
        # Броски и сейвы получаем из статистики MoneyPuck
        goalies = goalie_facts(project, game, clocks, {})
    except (*ABSENT, EOFError, IndexError):
        goalies = []
    return clocks, {(r["side"], r["player_id"]): r for r in goalies}


def saves_basis(project, game, goalie):
    # Если броски исправлены отдельно, сверяем число сейвов
    # с исходной строкой MoneyPuck
    fields = ("shots", "against", "saves")
    total, allowed, saved = (goalie.get(field) for field in fields)
    if saved is None or total is None or allowed is None or total - allowed == saved:
        return None
    if goalie.get("source") != "NHL_OFFICIAL" or total + 1 - allowed != saved:
        return None
    with closing(connect(project / DATABASE)) as db:
        row = db.execute("SELECT summary,detail FROM money_source WHERE gid=?", (game["game_id"],)).fetchone()
    if not row:
        return None
    original = json.loads(row[0])
    if canonical_game(original) != canonical_game(game) or original["reg"] != game["reg"]:
        return None
    source = _decode_detail(row[1]) or archive_detail(project, original)
    rows = [p for p in source["goalies"] if (p["side"],p["player_id"]) == (goalie["side"],goalie["player_id"])]
    if len(rows) != 1 or [rows[0].get(k) for k in fields] != [total+1, allowed, saved]:
        return None
    return dict(source="MONEYPUCK", shots=rows[0]["shots"], against=rows[0]["against"], saves=rows[0]["saves"])


def _money_report(project, game, snapshot, report):
    detail = snapshot["detail"]
    restored = snapshot["source"] == "LOCAL_CORRECTION"
    teams = {m: snapshot[m] for m in ("goals", "shots") if snapshot[m] is not None}
    players = {(row["side"], row["player_id"]): row for row in detail["players"]}
    nets = {(row["side"], row["player_id"]): row for row in detail["goalies"]}
    # Для прежних сезонов сохраняем уже загруженные архивные сведения
    clocks, roles = _supplement(project, game, snapshot["reg"]) if game["season"] < 2026 and not restored else ({}, {})
    for key, row in players.items():
        if row.get("time") is None:
            row["time"] = clocks.get(key, {}).get("time")
        if row.get("time") or row.get("shots") or row.get("goals"):
            row["played"] = True
    for key, extra in roles.items():
        if key not in nets:
            continue
        row = nets[key]
        for field in ("start", "time", "played"):
            if row.get(field) is None:
                row[field] = extra.get(field)
    for key, row in nets.items():
        basis = saves_basis(project, snapshot, row)
        if basis:
            row["saves_basis"] = basis
        if row.get("time") is None:
            row["time"] = clocks.get(key, {}).get("time")
        if row.get("time"):
            row["played"] = 1
        if row.get("played") == 1:
            players[key] = dict(side=key[0], player_id=key[1], name=row.get("name"),
                                role="G", played=True, time=row["time"])
    skaters = detail["players"]
    fields = {}
    for metric in ("goals", "shots", "time"):
        available = sum(r.get(metric) is not None for r in skaters)
        fields[metric] = ("NOT_LOADED" if not available else
                          "AVAILABLE" if available == len(skaters) else "PARTIAL")
    provenance = dict(goals=snapshot["source"], shots=snapshot["source"] if snapshot["reg"] else "MONEYPUCK_EVENTS",
                      players=detail.get("source", "MONEYPUCK_CSV" if snapshot["reg"] else "MONEYPUCK_EVENTS"),
                      goalies=sorted({r["source"] for r in nets.values()}))
    if restored or snapshot.get("corrected_shots"):
        provenance["shots"] = "LOCAL_CORRECTION"
    if snapshot.get("clock_source"):
        provenance["time"] = snapshot["clock_source"]
    report.update(teams=teams, players=list(players.values()), goalies=list(nets.values()),
                  team_status="AVAILABLE" if len(teams) == 2 else "PARTIAL", player_fields=fields,
                  player_status="AVAILABLE" if all(v == "AVAILABLE" for v in fields.values()) else
                  "PARTIAL" if skaters else "NOT_LOADED", freshness="LOCAL", provenance=provenance,
                  source="LOCAL_CORRECTION" if restored else "MONEYPUCK",
                  completion="REG" if snapshot["reg"] else report["completion"] or snapshot.get("last_period_type"))
    # Объединяем результаты матча и статистику игроков в одну версию данных
    report["fact_version"] = digest([report["identity"], SCOPE, teams, report["players"], report["goalies"],
                                     provenance])
    for group in ("players", "goalies"):
        for item in report[group]:
            item["fact_version"] = report["fact_version"]
    return report


def observations(project, gid, calendar, *, at=None):
    entry = calendar["games"].get(str(gid), {})
    current = entry.get("game")
    primary = lookup(project, gid, details=True)
    if primary and current and canonical_game(primary) != canonical_game(current):
        primary = None
    try:
        archive = None if primary else archive_teams(project, gid)
    except sqlite3.Error:
        archive = None
    if not current and not archive and not primary:
        return None
    game = current or (canonical_game(primary) if primary else archive[0]) | {"state": "OFF"}
    identity = canonical_game(game)
    report = dict(
        identity=identity,
        calendar_status=classify(game,at or now_utc()),
        calendar_checked_at=(game.get("schedule_updated_at") or entry.get("checked_at")
                             or entry.get("received_at") or entry.get("at")),
        stat_scope=SCOPE,
        scope=SCOPE,
        known_fact_used_for_forecast=False,
        completion=game.get("last_period_type"),
        teams={},
        players=[],
        goalies=[],
        complete_counts=[],
        team_status="NOT_FINISHED",
        player_status="NOT_FINISHED",
        player_fields={},
        fact_version=None,
        checked_at=None,
        freshness="NOT_FINISHED",
        provenance={},
        reasons={},
    )
    if game["state"] not in FINAL:
        return report
    if primary:
        return _money_report(project, game, primary, report)
    teams, players, complete = {}, {}, set()
    provenance, reasons = report["provenance"], report["reasons"]
    archive_values, archive_rows, archive_full = {}, {}, set()
    if archive and archive[0] == identity:
        _, archive_values, reg, admits = archive
        report["completion"] = report["completion"] or ("REG" if reg else None)
        try:
            archive_rows, archive_full = archive_players(project, identity, archive_values, reg, admits)
        except sqlite3.Error:
            reasons["archive"] = "ARCHIVE_UNAVAILABLE"
    files, moneypuck_values = {}, {}
    if current:
        try:
            files, moneypuck_values = money_snapshot(project, game)
            if files:
                # При смене манифеста сохраняем время проверки исходных данных
                root = project / "data/moneypuck"
                if (root / "current.json").exists():
                    manifest = json.loads((root / "current.json").read_bytes())["seasons"][
                        str(game["season"])
                    ]
                    if files == {k: root / v["file"] for k, v in manifest["files"].items()}:
                        report["checked_at"] = manifest.get("checked_at")
        except (*ABSENT, SyncError):
            reasons["money"] = "INVALID_MANIFEST"
    report["freshness"] = "LOCAL" if archive or files else "UNAVAILABLE"
    for metric in ("shots", "goals"):
        archive_totals, moneypuck_totals = archive_values.get(metric), moneypuck_values.get(metric)
        if archive_totals and moneypuck_totals and archive_totals != moneypuck_totals:
            reasons[metric] = "CONFLICT"
            continue
        else:
            pair, source = (archive_totals, "ARCHIVE") if archive_totals else (moneypuck_totals, "MONEYPUCK")
        if isinstance(pair, list) and len(pair) == 2 and all(type(x) is int and x >= 0 for x in pair):
            teams[metric] = pair
            provenance[metric] = source
        else:
            reasons[metric] = "NO_INDEPENDENT_TOTAL"
    if "goals" in teams and game.get("last_period_type") in ("OT", "SO"):
        pair = teams["goals"]
        final = game.get("final_score") or []
        if pair[0] != pair[1] or sorted(archive_totals - b for archive_totals, b in zip(final, pair)) != [0, 1]:
            teams.pop("goals")
            provenance.pop("goals")
            reasons["goals"] = "CONFLICT"
    for key, row in archive_rows.items():
        players[key] = {k: v for k, v in row.items() if k not in ("shots", "goals")}
    money = current_money(project, game, files) if current else {}
    events = current_money_shots(project, game, files) if current else {}
    for metric in ("shots", "goals"):
        totals = teams.get(metric)
        field = "player_" + metric
        candidates = {}
        if totals:
            if metric in archive_full:
                candidates["ARCHIVE"] = {k: r[metric] for k, r in archive_rows.items() if metric in r}
            if game.get("last_period_type") == "REG" and money and {k[0] for k in money} == set(SIDES):
                values = {k: r[metric] for k, r in money.items()}
                if None not in values.values():
                    candidates["MONEYPUCK_CSV"] = values
            if metric == "shots" and events:
                candidates["MONEYPUCK_EVENTS"] = events
        if not candidates or not totals:
            reasons[field] = "NO_VERIFIED_AUTHORS" if totals else "NO_INDEPENDENT_TOTAL"
            continue
        source, values = next(iter(candidates.items()))
        if any(not close_counts(v, totals) or Counter(v) != Counter(values) for v in candidates.values()):
            reasons[field] = "CONFLICT"
            continue
        complete.add(metric)
        provenance[field] = source
        for key, value in values.items():
            players.setdefault(key, {})[metric] = value
    shifts = local_shift_times(project, game) if current else {}
    if shifts:
        for key, row in shifts.items():
            dest = players.setdefault(key, {})
            for field, value in row.items():
                if dest.get(field) is None:
                    dest[field] = value
    try:
        keepers = goalie_facts(project, game, players, teams)
    except (*ABSENT, EOFError, IndexError):
        keepers = []
        reasons["goalies"] = "INVALID_GOALIE_EVIDENCE"
    if not keepers and files and game.get("last_period_type") == "REG":
        try:
            keepers = verified_nets(files, game, teams)
        except ABSENT:
            reasons["goalies"] = "NO_VERIFIED_GOALIE_DATA"
    if keepers and any(r["played"] == 1 and r["start"] is None for r in keepers):
        reasons["goalie_role"] = "NO_CONFIRMED_START"
    if keepers and any(r["played"] == 1 and r["shots"] is None for r in keepers):
        reasons["goalie_counts"] = "INCOMPLETE_NET_EVIDENCE"
    if not keepers:
        reasons["goalies"] = "NO_VERIFIED_GOALIE_DATA"
    for goalie in keepers:
        key = goalie["side"], goalie["player_id"]
        if goalie["played"] == 1:
            row = players.setdefault(key, {})
            row.update(played=True, role="G")
            if goalie.get("name"):
                row["name"] = goalie["name"]
            if goalie["time"] is not None:
                row.setdefault("time", goalie["time"])
    rows = [
        dict(side=side, player_id=player_id, **row)
        for (side, player_id), row in sorted(players.items())
        if row.get("played") or any(row.get(metric_name) is not None for metric_name in ("shots", "goals", "time"))
    ]
    fields = {
        metric_name: (
            "VERIFIED"
            if metric_name in complete
            else (
                "CONFLICT"
                if reasons.get("player_" + metric_name) == "CONFLICT"
                else (
                    "PARTIAL"
                    if any(r.get(metric_name) is not None for r in rows) or metric_name == "shots" and events
                    else "NOT_LOADED"
                )
            )
        )
        for metric_name in ("goals", "shots", "time")
    }
    if (
        fields["time"] == "PARTIAL"
        and all(type(r.get("time")) is int for r in rows)
        and (money or archive_full)
    ):
        fields["time"] = "VERIFIED"
    if fields["time"] == "PARTIAL":
        reasons["time"] = "INCOMPLETE_REGULATION_CLOCK"
    if fields["time"] == "NOT_LOADED":
        reasons["time"] = "NO_VERIFIED_REGULATION_CLOCK"
    provenance["time"] = sorted(
        {
            label
            for label, available in (
                ("ARCHIVE", archive_rows),
                ("MONEYPUCK", money and game.get("last_period_type") == "REG"),

                ("SHIFT_REPORT", shifts),
            )
            if available
        }
    )
    provenance["goalies"] = sorted({x["source"] for x in keepers})
    report.update(
        teams=teams,
        players=rows,
        goalies=keepers,
        complete_counts=sorted(complete),
        player_fields=fields,
        team_status="VERIFIED" if len(teams) == 2 else "PARTIAL" if teams else "NOT_LOADED",
        player_status=(
            "VERIFIED"
            if len(complete) == 2 and fields["time"] == "VERIFIED"
            else "PARTIAL" if rows or complete or events else "NOT_LOADED"
        ),
    )
    report["fact_version"] = digest(
        [
            "fact-selection-v2",
            identity,
            SCOPE,
            teams,
            rows,
            keepers,
            provenance,
            report.get("official_version"),
            sorted(complete),
        ]
    )
    for group in ("players", "goalies"):
        report[group] = [dict(item, fact_version=report["fact_version"]) for item in report[group]]
    return report
