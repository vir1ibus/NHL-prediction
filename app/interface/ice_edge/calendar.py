import json
import sqlite3
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache, partial
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import streamlit as st
from ice_engine.ratings import OUTCOMES
from ice_engine.sources.moneypuck import SyncError
from ice_engine.sources.teams import GameMatcher, read_week

from services import SEASON_CALENDARS, results
from services import players as player_index
from services.fixtures import (
    LEAGUE_ZONE,
    REFRESH,
    fixture_time,
    instant,
    load_calendar,
    local_date,
    now_utc,
    start_at,
)
from services.players import latin_name
from services.releases import Reader
from services.results import archive_teams

from .charts import percent
from .comparison import SIDES, regulation_facts
from .components import club_name
from .project import PROJECT
from .search import clear_filters, restore_filters, search_fields
from .source import CENTRE, SourceError, observed_match, season_games
from .source import synced_game as synced_game


def credit():
    st.markdown('<p class="ice-history-credit">Исторические данные: '
                '<a href="https://moneypuck.com/data.htm" target="_blank" rel="noopener">MoneyPuck.com</a></p>',
                unsafe_allow_html=True)


def archive_candidates(source, fixture):
    game_id = int(fixture["game_id"])
    try:
        game = source.get(f"/api/games/{game_id}", information_mode="reconstructed_history")["data"]
        return [game]
    except SourceError as error:
        if error.code != "GAME_NOT_FOUND":
            raise

    rows = []
    while True:
        page = source.get("/api/games", date=fixture["date"], offset=len(rows), limit=200)["data"]
        rows.extend(page["games"])
        if len(rows) >= page["total"]:
            return rows
        if not page["games"]:
            raise SourceError("INVALID_RESPONSE")


def archive_match(source, fixture, origin):
    candidates = archive_candidates(source, fixture)
    return GameMatcher(candidates, source="archive").match(fixture, source=origin)



def match_sources(source, fixture):
    if fixture.get("game_type") != 2 or fixture.get("team_resolution") != "known":
        return {"archive_id": None, "observed": None, "conflict": fixture.get("team_resolution") == "conflict",
                "archive_status": "outside", "observed_status": "outside"}
    try:
        observed = observed_match(fixture, "nhl")
    except (SyncError, OSError, KeyError, ValueError):
        observed = None
    try:
        archived = archive_match(source, fixture, "nhl")
    except SourceError:
        archived = None
    statuses = (archived.status if archived else "unavailable", observed.status if observed else "unavailable")
    return {"archive_id": archived.row["game_id"] if archived and archived.row is not None else None,
            "observed": observed.row if observed else None, "conflict": any(s in ("ambiguous", "conflict") for s in statuses),
            "archive_status": statuses[0], "observed_status": statuses[1]}


DETAILED = "Есть подробный прогноз"
OUTCOME_ONLY = "Только исход"
NO_FORECAST = "Без прогноза"
UNCHECKED = "Доступность уточняется"
BLOCKED = {"PPD", "CNCL", "CANCELLED", "TBD", "SUSP"}


def time_label(row, zone, *, with_date=False, show_schedule=True):
    start_time, kind = fixture_time(row)
    if start_time is None:
        day = datetime.fromisoformat(row["date"]).strftime("%d.%m.%Y")
        return f"{day} · дата лиги" if with_date else "Дата лиги · время неизвестно"
    local = start_time.astimezone(zone)
    name = "МСК" if str(zone) == "Europe/Moscow" else local.tzname()

    clock = f"{local.strftime('%d.%m.%Y, %H:%M' if with_date else '%H:%M')} {name}"
    if kind == "По расписанию" and (not show_schedule or row.get("state") in {"FINAL", "OFF", "LIVE", "CRIT"}):
        return clock
    return f"{kind} · {clock}"


def history_date(row, zone):
    day = local_date(row, zone)
    return {"local_day": day.isoformat(), "date_label": day.strftime("%d.%m.%Y") +
            ("" if start_at(row) else " · дата лиги")}


def initial_date(project, now, zone):
    today = now.astimezone(zone).date()
    try:
        week = read_week(project, today-timedelta(days=1))
    except (OSError, KeyError, ValueError):
        week = None
    if not week:
        return today
    future = [when for row in week["games"] if row.get("state") in {"FUT", "PRE"}
              and row.get("schedule_state") not in BLOCKED and (when := start_at(row)) and when >= now]
    return min(future).astimezone(zone).date() if future else today


def _same_id(matcher, row, origin):
    result = matcher.match(row, source=origin)
    return result.row if result.status == "id" else None


def read_saved_outcome(project, fixture):
    return Reader(project).get(fixture["game_id"], read_detail=False)["outcome"]


def saved_elo(project, fixture):
    try:
        return read_saved_outcome(project, fixture) is not None
    except (OSError, KeyError, TypeError, ValueError):
        return False


def merged_games(schedule, archive, money, zone, has_saved_outcome, has_saved_detail=None):
    archive_index = GameMatcher(archive, source="archive")
    money_index = GameMatcher(money, source="moneypuck")
    schedule_ids = {row["game_id"] for row in schedule}
    archive_ids = {row["game_id"] for row in archive}
    for row in schedule:
        archived = _same_id(archive_index, row, "nhl")
        observed = _same_id(money_index, row, "nhl")
        status = UNCHECKED
        if row.get("team_resolution") in {"unknown", "conflict"}:
            status = UNCHECKED
        elif row.get("game_type") != 2 or row.get("schedule_state") in BLOCKED:
            status = NO_FORECAST
        elif has_saved_detail is not None and has_saved_detail(row):
            status = DETAILED
        elif row.get("state") in {"OFF", "FINAL"} and archived and archived.get("status") == "READY_ARCHIVED":
            status = DETAILED
        elif has_saved_outcome(row):
            status = OUTCOME_ONLY
        yield dict(row=row, day=local_date(row, zone), route="nhl_game_id", status=status, observed=observed)
    for row in archive:
        if row["game_id"] not in schedule_ids:
            observed = _same_id(money_index, row, "archive")
            status = DETAILED if row.get("status") == "READY_ARCHIVED" else UNCHECKED
            yield dict(row=row, day=local_date(row, zone), route="game_id", status=status, observed=observed)
    for row in money:
        if row["game_id"] not in schedule_ids | archive_ids:
            yield dict(row=row, day=local_date(row, zone), route="money_game_id", status=UNCHECKED, observed=row)


def archive_rows(source, days):
    rows = []
    error = None
    for day in days:
        try:
            offset = 0
            while True:
                result = source.get("/api/games", date=day.isoformat(), method="PERSONAL", offset=offset, limit=200)["data"]
                if (not isinstance(result, dict) or not isinstance(result.get("games"), list)
                        or type(result.get("total")) is not int or result["total"] < 0):
                    raise SourceError("INVALID_RESPONSE")
                page = result["games"]
                rows.extend(page)
                offset += len(page)
                if offset >= result["total"]:
                    break
                if not page:
                    raise SourceError("INVALID_RESPONSE")
        except SourceError as exc:
            error = exc
            if exc.code in {"CONNECTION", "TIMEOUT"}:
                break
    return rows, error


def list_when(entry, zone):
    row, observed = entry["row"], entry["observed"] or {}
    raw = observed.get("goals") if row.get("state") not in {"LIVE", "CRIT"} else None
    if isinstance(raw, (tuple, list)) and len(raw) == 2 and all(type(n) is int and n >= 0 for n in raw):
        return f"{raw[0]}:{raw[1]} за 60 мин"
    raw = row.get("final_score") or row.get("score")
    if isinstance(raw, (tuple, list)) and len(raw) == 2 and all(type(n) is int and n >= 0 for n in raw):
        suffix = {"SO":" после буллитов", "OT":" после ОТ", "REG":" за 60 мин"}.get(row.get("last_period_type"), "")
        return f"{raw[0]}:{raw[1]}{suffix}"
    start_time = start_at(row)
    return start_time.astimezone(zone).strftime("%H:%M") if start_time else ""


FINISHED = {"FINAL", "OFF"}
LIVE = {"LIVE", "CRIT"}
SCHEDULE_STATES = {"PPD":"Перенесён", "CNCL":"Отменён", "TBD":"Дата или время уточняются", "SUSP":"Приостановлен"}
STATES = {"FUT":"Предстоящий матч", "PRE":"Перед началом", "LIVE":"Идёт матч", "CRIT":"Идёт матч",
          "FINAL":"Завершён", "OFF":"Завершён"}


def local_zone():
    try:
        return ZoneInfo(st.context.timezone or "UTC")
    except (ValueError, ZoneInfoNotFoundError):
        return timezone.utc


def timestamp(value, zone):
    if not value:
        return "Время уточняется"
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            return "Время уточняется"
        return stamp.astimezone(zone).strftime("%d.%m.%Y, %H:%M")
    except ValueError:
        return "Время уточняется"


def side_name(game, side):
    identity = game.get(side + "_identity") or {}
    code = game[side]
    if identity.get("status") == "known" or game.get("team_resolution") == "known":
        return club_name(code, game["season"])
    label = club_name(identity.get("label"), game["season"])
    if label != "Team TBD":
        return label
    return latin_name(identity.get("abbrev")) or club_name(code, game["season"])


def state_text(game):
    return SCHEDULE_STATES.get(game.get("schedule_state")) or STATES.get(game.get("state"), "Статус уточняется")


# Отбор игр для календаря


UPCOMING, PLAYED, IN_PROGRESS = "Предстоящие", "Сыгранные", "Текущие"


def section_for(game, now=None):
    if game.get("schedule_state") in BLOCKED:
        return None
    if game.get("state") in FINISHED:
        return PLAYED
    if game.get("state") in LIVE:
        return IN_PROGRESS
    if game.get("state") in {"FUT", "PRE"}:
        if (start := start_at(game)) and start <= (now or now_utc()):
            return IN_PROGRESS
        return UPCOMING
    return None


def archive_row(record):
    identity, has_archive = record
    return json.loads(identity) | {"state": "OFF", "has_archive": bool(has_archive)}


@lru_cache(maxsize=6)
def season_schedule(path, modified):
    return json.loads(path.read_bytes()).get("games", {})


@lru_cache(maxsize=3)
def current_schedule(project, file_signature):
    snapshot = load_calendar(project)
    return {g["game"]["game_id"]: g["game"] | {"fact_seen":g.get("fact_seen"),"schedule_updated_at": g.get("received_at") or g.get("at")}
            for g in snapshot["games"].values()}, snapshot.get("coverage", {}) | {
                "days": snapshot.get("days", {}),
                "revisions": {int(k): v.get("revision") for k, v in snapshot["games"].items()}}


def local_snapshot_signature(project):
    versions = []
    for path in ("data/moneypuck/schedule/current.json", "data/moneypuck/current.json", "models/goalies/active.json","data/forecasts/upcoming/current.json","data/database/players.sqlite", results.DATABASE, "data/database/calendar.sqlite", "data/database/players.sqlite-wal"):
        try:
            stat = (project / path).stat()
        except OSError:
            versions.append(None)
        else:
            versions.append(None if str(path).endswith("-wal") and not stat.st_size else (stat.st_mtime_ns, stat.st_size))
    return tuple(versions)


class BoardCalendar:
    def __init__(self, source, zone, project=PROJECT):
        self.source = source
        self.zone = zone
        self.project = project
        self.database = None
        self.now = now_utc()
        self.signature = None
        self.signature = local_snapshot_signature(project)
        self.official, coverage = current_schedule(project, self.signature[0])
        self.coverage = coverage
        self.updated = coverage.get("last_successful_at")
        self.partial = not coverage.get("complete")
        path = project / "data/database/calendar.sqlite"
        if path.is_file():
            self.database = path.resolve().as_uri() + "?mode=ro"

    def next_status_change(self):
        future = []
        for game in self.official.values():
            phase = section_for(game, self.now)
            if phase == UPCOMING:
                when = start_at(game)
            elif phase == IN_PROGRESS and game.get("state") in LIVE:
                updated = instant(game.get("schedule_updated_at") or self.updated)
                when = updated + 2 * REFRESH if updated else None
            else:
                continue
            if when and when > self.now:
                future.append(when)
        return min(future, default=None)

    def entry(self, game):
        phase = section_for(game, self.now)
        status, status_note = None, None
        if phase == IN_PROGRESS:
            updated = game.get("schedule_updated_at") or self.updated
            checked = instant(updated)
            status = "Идёт матч" if game.get("state") in LIVE and checked and self.now < checked + 2 * REFRESH else "Статус матча уточняется"
            if game.get("state") in ("FUT","PRE") and not game.get("actual_start_time_utc"):
                status = "Статус матча не обновлён"
            if checked:
                age = max(0, int((self.now - checked).total_seconds() // 60))
                status_note = f"Обновлено · {timestamp(updated, self.zone)} · {age} мин назад"
        return {"row": game, "day": local_date(game, self.zone), "observed": None,
                "status": status, "status_note": status_note}

    def archive_entry(self, record):
        game = archive_row(record)
        path = self.project / SEASON_CALENDARS / f"{game['season']}.json"
        if path.is_file():
            official = season_schedule(path, path.stat().st_mtime_ns).get(str(game["game_id"]), {}).get("game")
            if (
                official
                and official.get("state") in FINISHED
                and all(official.get(k) == game.get(k) for k in ("game_id", "home", "away", "date", "season"))
            ):
                game = game | official
        return self.entry(game)

    def lookup(self, gid):
        if gid in self.official:
            return self.entry(self.official[gid])
        if self.database:
            with closing(sqlite3.connect(self.database, uri=True)) as db:
                row = db.execute(
                    "SELECT identity, archived_part IS NOT NULL FROM games WHERE gid=? "
                    "AND (phase='finished' OR source_status='FINISHED')",
                    (gid,),
                ).fetchone()
            if row:
                return self.archive_entry(row)
        if self.source.mode == "live":
            try:
                observed = synced_game(gid)
            except SyncError:
                observed = None
            if observed and observed.get("date"):
                return self.entry(observed | {"state": "OFF"}) | {"observed": observed}

            try:
                local = archive_teams(self.project, gid)
            except sqlite3.Error:
                local = None
            if local:
                identity, facts, regulation, _ = local
                return self.entry(identity | {"state": "OFF", "last_period_type": "REG" if regulation else None}) | {
                    "observed": identity | facts}
            try:
                historical = self.source.get(f"/api/games/{gid}")["data"]
            except SourceError as exc:
                if exc.code != "GAME_NOT_FOUND" and exc.status_code != 404:
                    raise
            else:
                if historical and historical.get("date"):
                    return self.entry(historical | {"state": "OFF"})
        return None

    def archive_period(self, first, last, club):
        if not self.database:
            for season in range(first.year - 1, last.year + 1):
                for game_id, row in season_games(season).items():
                    if (game_id not in self.official and (not club or club in (row["home"], row["away"]))
                            and first <= local_date(row, self.zone) <= last):
                        yield row | {"state": "OFF"}
            return
        sql = """SELECT identity, archived_part IS NOT NULL, gid FROM games
                 WHERE (phase='finished' OR source_status='FINISHED') AND day BETWEEN ? AND ?"""
        params = [(first - timedelta(days=2)).isoformat(), (last + timedelta(days=2)).isoformat()]
        if club:
            sql += " AND (home=? OR away=?)"
            params.extend((club, club))
        with closing(sqlite3.connect(self.database, uri=True)) as db:
            for identity, available, game_id in db.execute(sql, params):
                if game_id not in self.official:
                    entry = self.archive_entry((identity, available))
                    if first <= entry["day"] <= last and section_for(entry["row"], self.now):
                        yield entry["row"]


# Отображение календаря


MONTHS = ("января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября", "ноября", "декабря")


def pretty_day(d):
    return f"{d.day} {MONTHS[d.month-1]} {d.year}"


@st.cache_resource(show_spinner=False)
def match_list_component():
    script = Path(__file__).with_name("match_list.mjs").read_text("utf-8")
    return st.components.v2.component("ice_match_list", js=script)


@st.cache_resource(show_spinner=False)
def date_component():
    html = '<div class="ice-days"></div>'
    return st.components.v2.component("ice_board_day", html=html, js=Path(__file__).with_name("board_date.mjs").read_text("utf-8"))


@lru_cache(maxsize=3)
def _active_releases(project, stamp):
    index = json.loads((project / "data/forecasts/upcoming/current.json").read_bytes())
    receipts = {}
    for key, entry in index["games"].items():
        target = entry.get("target", {}).get("detail")
        if not target or target not in entry.get("published", []):
            continue
        job = entry["jobs"][target]
        if job.get("status") == "published" and job.get("revision") == entry.get("active_revision"):
            receipts[int(key)] = (job["receipt"]["release_id"], job["revision"])
    return receipts


def _athletes(board, games, pid):
    matches, uncertain = {}, set(games)
    if not games:
        return matches, uncertain
    try:
        with player_index.database(board.project) as db:
            if db is None:
                return matches, uncertain
            db.execute("BEGIN")
            ready = player_index.metadata(db)
            if not ready.get("version"):
                return matches, uncertain
            active = _active_releases(board.project, board.signature[4]) if ready.get("future_ready") else {}
            # Отмечаем расхождения в том, кто играл дома и в гостях
            query = """
                WITH requested(gid) AS (SELECT value FROM json_each(?)),
                played AS (SELECT gid, MIN(side) AS side, MAX(side) AS last_side
                           FROM facts JOIN requested USING(gid) WHERE pid=? GROUP BY gid)
                SELECT g.gid, g.identity, g.finished, p.side, p.last_side,
                       r.release, c.side, c.chance, k.release, v.side, v.chance, v.start,
                       EXISTS(SELECT 1 FROM facts f WHERE f.gid=g.gid)
                FROM requested JOIN games g USING(gid)
                LEFT JOIN played p USING(gid)
                LEFT JOIN releases r USING(gid)
                LEFT JOIN candidates c ON g.gid=c.gid AND c.pid=?
                LEFT JOIN goalie_index k USING(gid)
                LEFT JOIN goalie_candidates v ON g.gid=v.gid AND v.pid=?
            """
            for game_id, raw, done, side, other, release, skater, chance, keeper, goalie, prob, start, facts in db.execute(
                    query, (json.dumps(list(games)), pid, pid, pid)):
                row, indexed = games[game_id], json.loads(raw)
                if any(indexed.get(k) != row.get(k) for k in ("game_id", "date", "home", "away", "season")):
                    continue
                if row["state"] in FINISHED:
                    if not done or not ready.get("facts_ready") or not facts or side != other:
                        continue
                    chance = release = start = None
                else:
                    if (done or not release or not ready.get("future_ready")
                            or active.get(game_id) != (release, board.coverage["revisions"].get(game_id))):
                        continue
                    side = skater
                    if keeper == release and goalie:
                        side, chance = goalie, prob
                    elif not skater and keeper != release:
                        continue
                    else:
                        start = None
                uncertain.discard(game_id)
                if side:
                    matches[game_id] = dict(pid=pid, side=side, release_id=release, participation=chance, start=start)
    except (OSError, sqlite3.Error, KeyError, TypeError, ValueError):
        return {}, set(games)
    return matches, uncertain


def covered_day(day, zone, coverage):
    if not coverage.get("complete") or coverage.get("conflicts") or coverage.get("errors"):
        return False
    start = datetime.combine(day, datetime.min.time(), zone)
    end = start + timedelta(days=1) - timedelta(microseconds=1)
    first, last = (t.astimezone(LEAGUE_ZONE).date() for t in (start, end))
    stamps = coverage.get("days", {})
    return all(stamps.get((first + timedelta(days=i)).isoformat()) for i in range((last-first).days + 1))


@lru_cache(maxsize=36)
def month_index(project, zone, first, club, pid, signature):
    board = BoardCalendar(None, zone, project)
    last = (first.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)
    state = {}
    for i in range(last.day):
        day = first + timedelta(days=i)
        state[day.isoformat()] = "empty" if covered_day(day, zone, board.coverage) else "unknown"
    games = {game_id: g for game_id, g in board.official.items()
             if (not club or club in (g["home"], g["away"])) and section_for(g, board.now)
             and first <= local_date(g, zone) <= last}
    try:
        for row in board.archive_period(first, last, club):
            games[row["game_id"]] = row
    except (OSError, sqlite3.Error, KeyError, ValueError, SyncError):
        state = dict.fromkeys(state, "unknown")
    selected, uncertain = _athletes(board, games, pid) if pid else ({}, set())
    days = {}
    for game_id, row in games.items():
        day = local_date(row, zone).isoformat()
        if pid and game_id not in selected:
            if game_id in uncertain and state[day] != "games":
                state[day] = "unknown"
            continue
        days.setdefault(day, []).append((row, selected.get(game_id)))
        state[day] = "games"
    if signature != local_snapshot_signature(project):
        return days, {key: "games" if key in days else "unknown" for key in state}, True
    return days, state, bool(uncertain)


def candidate_months(board, club, player):
    months = {local_date(game, board.zone).replace(day=1) for game in board.official.values()
              if (not club or club in (game["home"], game["away"])) and section_for(game, board.now)}
    if not board.database:
        for path in (board.project / SEASON_CALENDARS).glob("*.json"):
            if path.stem.isdigit() and 1917 <= int(path.stem) < 2100:
                months.update(date(year, month, 1) for year in (int(path.stem), int(path.stem)+1)
                              for month in range(1, 13))
        return months

    sql = "SELECT DISTINCT day FROM games WHERE (phase='finished' OR source_status='FINISHED')"
    params = []
    if club:
        sql += " AND (home=? OR away=?)"
        params.extend((club, club))
    if player:
        with player_index.database(board.project) as players:
            if players is None:
                return months
            ids = [row[0] for row in players.execute("SELECT DISTINCT gid FROM facts WHERE pid=?", (player,))]
        sql += " AND gid IN (SELECT value FROM json_each(?))"
        params.append(json.dumps(ids))
    # Работа с датой с учётом часового пояса
    with closing(sqlite3.connect(board.database, uri=True)) as db:
        for (raw,) in db.execute(sql, params):
            day = date.fromisoformat(raw)
            months.add(day.replace(day=1))
            if day.day <= 2 or day.day >= 27:
                months.add((day + timedelta(days=-2 if day.day <= 2 else 2)).replace(day=1))
    return months


def _nearest_order(direction, pair):
    game = pair[0]
    start = start_at(game)
    return (start.timestamp() * direction if start else float("inf"), game["game_id"])


def nearest_match(board, day, club, player, direction):
    month = day.replace(day=1)
    for first in sorted(candidate_months(board, club, player), reverse=direction < 0):
        if (first - month).days * direction < 0:
            continue
        days, _, _ = month_index(board.project, board.zone, first, club, player, board.signature)
        for key in sorted(days, reverse=direction < 0):
            target = date.fromisoformat(key)
            if (target - day).days * direction <= 0:
                continue
            order = partial(_nearest_order, direction)

            game, _ = min(days[key], key=order)
            return target, game["game_id"]
    return None


def _select_date(ss):
    change = ss.ice_board_day_picker.get("selection") or {}
    seq = change.get("sequence")
    if (change.get("epoch") != ss.ice_board_date_epoch or type(seq) is not int
            or seq <= ss.ice_board_date_ack):
        return
    try:
        picked = date.fromisoformat(change["value"])
    except (ValueError, KeyError, TypeError):
        return
    if not 1917 <= picked.year <= 2100:
        return
    if change.get("kind") == "restore":
        restore_filters(change.get("filters"))
    ss.ice_board_date_ack = seq
    ss.ice_board_view_month = picked.replace(day=1)
    if change.get("kind") != "month":
        ss.ice_board_date = picked
        ss.ice_date_committed = True


@st.fragment
def date_strip(zone, club, player, signature, today):
    ss = st.session_state
    if ss.pop("ice_date_committed", False):
        st.rerun()
    day = ss.ice_board_date
    first = ss.get("ice_board_view_month", day.replace(day=1))

    select = partial(_select_date, ss)

    _, states, _ = month_index(PROJECT, zone, first, club, player, signature)
    date_component()(key="ice_board_day_picker", isolate_styles=False, on_selection_change=select,
                     data=dict(value=day.isoformat(), today=today.isoformat(), month=first.isoformat()[:7],
                               states=states, filters=[club, player], zone=str(zone),
                               epoch=ss.ice_board_date_epoch, ack=ss.ice_board_date_ack))


def centre_identity(row, summary):
    if not summary or summary.get("game_id") != row["game_id"]:
        return None
    identity = summary["identity"]
    if any(identity[key] != row[key] for key in ("season", "date", "home", "away")):
        return None
    return summary


def centre_card(entry, summary, zone, source, *, fetch_score=True, forecast_status=None):
    row, observed = entry["row"], entry.get("observed") or {}
    finished = row.get("state") in FINISHED or ("state" not in row and entry.get("route") != "nhl_game_id")
    final = (row.get("final_score") or observed.get("final_score")) if finished else None
    period = row.get("last_period_type") or observed.get("last_period_type")
    goals = observed.get("goals") if observed else row.get("goals")
    if finished and observed.get("reg") and goals and period not in ("OT", "SO"):
        final = goals
    ending = {"OT": "после ОТ", "SO": "по буллитам"}.get(period)
    if final is None and finished:
        if type(goals) in (list, tuple) and len(goals) == 2 and all(type(value) is int and value >= 0 for value in goals):
            final, ending = goals, "за 60 минут"
        elif fetch_score and source.mode == "live":
            try:
                archived_result = archive_teams(PROJECT, row["game_id"])
            except sqlite3.Error:
                archived_result = None
            if archived_result and all(row[k] == archived_result[0][k] for k in archived_result[0]):
                final = archived_result[1].get("goals")
                ending = "за 60 минут"
        if final is None and fetch_score and source.mode == "live" and (row.get("has_archive") or row.get("availability")):
            try:
                archive = source.get(f'/api/games/{row["game_id"]}/observations')["data"]
            except SourceError:
                archive = None
            measured = regulation_facts(row, archive=archive)
            if measured.outcome():
                final = [measured.teams["goals"][side] for side in SIDES]
                ending = None if archive["completion"] == "REG60" else "за 60 минут"
    probabilities = (summary or {}).get("probabilities", {})
    athlete = entry.get("athlete")
    if athlete and (finished or athlete["release_id"] == (summary or {}).get("release_id")):
        if finished:
            player_note = "Участие подтверждено · " + club_name_for_card(row, athlete["side"].lower())
        else:
            chance = athlete["participation"]
            player_note = "Кандидат · выход " + (percent(chance) if chance is not None else "—")
            if athlete.get("start") is not None:
                player_note += " · старт " + percent(athlete["start"])
        player = {"id": athlete["pid"], "note": player_note}
    else:
        player = None
    return {"id": row["game_id"], "day": f'{entry["day"].day} {MONTHS[entry["day"].month-1]}',
            "start": time_label(row, zone, show_schedule=False),
            "teams": [side_name(row, side) if row.get(side + "_identity") else club_name_for_card(row, side)
                      for side in ("home", "away")], "finished": finished, "score": final, "ending": ending,
            "game_status": None if finished else entry.get("status"),
            "updated": entry.get("status_note"),
            "probabilities": [percent(probabilities[k]) for k in OUTCOMES] if probabilities else [],
            "release": (summary or {}).get("release_id"), "forecast_status": forecast_status, "player": player}


def club_name_for_card(row, side):
    return club_name(row[side], row["season"])


def board_releases(source, ids, selected, version):
    summaries, pinned = {}, None
    try:
        latest = [game_id for game_id in ids if not version or game_id != selected]
        for offset in range(0, len(latest), 16):
            batch = ",".join(map(str, latest[offset:offset + 16]))
            summaries.update(source.get(CENTRE + "releases", ids=batch)["data"])
        if version and selected in ids:
            try:
                pinned = source.get(f"{CENTRE}releases/{selected}", version=version, view="summary")["data"]
                if pinned and (pinned.get("game_id") != selected or version not in
                               (pinned.get("release_id"), pinned.get("forecast_version"))):
                    raise SourceError("VERSION_MISMATCH")
            except SourceError as exc:
                if exc.status_code != 404:
                    raise
            summaries[str(selected)] = pinned
    except SourceError as exc:
        if exc.code not in {"TIMEOUT", "CONNECTION"} and (exc.status_code or 0) < 500:
            raise
        if version:
            summaries.pop(str(selected), None)
        return summaries, None, exc
    return summaries, pinned, None


@st.fragment(run_every=30)
def watch_local_calendar(source, signature, transition):
    if local_snapshot_signature(PROJECT) != signature:
        st.rerun()
    if transition and now_utc() >= transition:
        st.rerun()


def extend_cards(previous, entries, limit, build):
    if entries is None:
        return previous, True, "Не удалось загрузить матчи. Повторите попытку."
    wanted = entries[:limit]
    old = {card["id"]:card for card in previous}
    missing = {e["row"]["game_id"]:e for e in wanted if e["row"]["game_id"] not in old}
    if not missing:
        return previous, False, "Больше матчей нет."
    try:
        extra = build(list(missing.values()))
    except (SourceError, SyncError, OSError, sqlite3.Error):
        extra = None
    if not extra or {card["id"] for card in extra} != set(missing):
        return previous, True, "Не удалось загрузить матчи. Повторите попытку."
    old.update((card["id"],card) for card in extra)
    return [old[game_id] for game_id in dict.fromkeys(e["row"]["game_id"] for e in wanted)], len(entries)>limit, ""


def _reset_filters(ss, today):
    ss.ice_board_date = today
    ss.ice_board_date_epoch = uuid4().hex
    ss.ice_board_date_ack = 0
    ss.pop("ice_board_view_month", None)
    clear_filters()


def _match_order(item):
    when = start_at(item["row"])
    return when is None, when.timestamp() if when else 0, item["row"]["game_id"]


def _find_match(source, zone, day, club, player, ss, choose, direction):
    try:
        fresh = BoardCalendar(source, zone)
        found = nearest_match(fresh, day, club, player, direction)
    except (OSError, sqlite3.Error, SyncError):
        st.toast("Не удалось загрузить матчи. Повторите попытку.")
        return
    if not found:
        st.toast("Матчи не найдены")
        return
    target, game_id = found
    ss.ice_board_date = target
    ss.ice_board_view_month = target.replace(day=1)
    ss.ice_board_date_epoch = uuid4().hex
    ss.ice_board_date_ack = 0
    choose(game_id, None, player, False)


def _pick_match(ss, cards, choose):
    event = ss.ice_board_list.get("game") or {}
    card = next((r for r in cards if r["id"] == event.get("id")), None)
    if card and event.get("sequence", 0) > ss.get("ice_board_pick_sequence", 0):
        ss.ice_board_pick_sequence = event["sequence"]
        athlete = card["player"]
        choose(card["id"], None, athlete["id"] if athlete else None, bool(athlete and event.get("forecast")))


def render_match_list(source, selected, version, choose, zone, *, announce=None, display=None, show_model=None, allow_default=True):
    today = datetime.now(timezone.utc).astimezone(zone).date()
    ss = st.session_state
    board = BoardCalendar(source, zone)
    if source.mode == "live":
        watch_local_calendar(source, board.signature, board.next_status_change())
    if show_model:
        show_model(board.updated)
    current = board.lookup(selected) if selected else None
    if "ice_board_date" not in ss:
        ss.ice_board_date = current["day"] if current else today
    if "ice_board_date_epoch" not in ss:
        ss.ice_board_date_epoch = uuid4().hex
        ss.ice_board_date_ack = 0

    reset = partial(_reset_filters, ss, today)

    with st.container(key="ice_board_filter"):
        with st.container(key="ice_board_heading", horizontal=True, vertical_alignment="center"):
            st.html('<h2 class="ice-board-title">Матчи</h2>', width="content")
            st.button("Сбросить фильтры", key="ice_board_reset", on_click=reset, icon=":material/restart_alt:",
                      width="content")
        club, player = search_fields(source)
        day = ss.ice_board_date
        date_strip(zone, club, player, board.signature, today)

    # Для списка матчей и отметок в календаре берём одну выборку
    days, states, uncertain = month_index(PROJECT, zone, day.replace(day=1), club, player, board.signature)
    if board.signature != local_snapshot_signature(PROJECT):
        st.rerun()
    entries = {row["game_id"]: board.entry(row) | {"athlete": athlete}
               for row, athlete in days.get(day.isoformat(), [])}
    unknown = states[day.isoformat()] == "unknown"
    notice = "Данные об участии игроков пока неполны." if unknown and uncertain else None

    page = sorted(entries.values(), key=_match_order)
    if selected is None and allow_default:
        if "ice_initial_game" not in ss:
            ss.ice_initial_game = page[0]["row"]["game_id"] if page else None
        selected = ss.ice_initial_game
        current = board.lookup(selected) if selected else None
    if selected in entries:
        current = entries[selected]
    targets = dict(entries)
    if current:
        targets[selected] = current
    completed = {game_id: item["row"] for game_id,item in targets.items() if item["row"].get("state") in FINISHED}
    if completed and source.mode == "live":
        for game_id, values in results.meetings(PROJECT, completed).items():
            targets[game_id]["observed"] = values
    summaries, pinned, error = board_releases(source, list(targets), selected, version)
    summary = summaries.get(str(selected))
    if display and current:
        if announce:
            announce(current["row"])
        display(current, summary, version, error if not summary else None)

    find_match = partial(_find_match, source, zone, day, club, player, ss, choose)

    with st.container(key="ice_board_scroll"):
        if notice:
            st.caption(notice)
        if board.partial:
            st.caption("Расписание может быть неполным.")
        if not page:
            if not notice:
                st.caption("Недостаточно данных для проверки матчей" if unknown else
                           "Нет матчей по выбранным фильтрам" if club or player else "На эту дату матчей нет")
            with st.container(key="ice_board_nearest", horizontal=True, gap=None):
                st.button("Прошлый матч",
                          on_click=find_match, args=(-1,), key="ice_find_previous", width="stretch")
                st.button("Будущий матч",
                          on_click=find_match, args=(1,), key="ice_find_next", width="stretch")
        cards = [centre_card(item, centre_identity(item["row"], summaries.get(str(item["row"]["game_id"]))),
                             zone, source, forecast_status="Прогноз не загрузился" if error else "Прогноз пока недоступен")
                 for item in page]

        pick = partial(_pick_match, ss, cards, choose)

        match_list_component()(key="ice_board_list", isolate_styles=False, on_game_change=pick,
                               data=dict(matches=cards, day=day.isoformat(), selected=selected, zone=str(zone), pin=None,
                                         sequence=ss.get("ice_board_pick_sequence", 0)))
        if error:
            st.button("Повторить загрузку прогнозов", key="ice_board_retry", on_click=source.clear)
    return current, summary, pinned, board.updated, error, selected, version
