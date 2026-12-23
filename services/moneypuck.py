import csv
import gzip
import io
import json
import math
import re
import sqlite3
import time
from collections import Counter, defaultdict
from contextlib import closing
from copy import deepcopy
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from functools import lru_cache, partial
from hashlib import sha256
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

import numpy as np
from ice_engine.core.files import atomic_write, digest, json_bytes, read_json, state_lock
from ice_engine.forecast.runtime.projection import BUDGET, pmf
from ice_engine.sources.moneypuck import STORE, _reference, club
from ice_engine.sources.teams import FINAL, _cache_path, _load

from . import fixtures as calendar
from . import results
from .fixtures import instant, now_utc
from .results import available as available
from .results import bench as bench
from .results import resolve_name as resolve_name

BASE = "https://moneypuck.com/moneypuck/"
FOLDER = Path("data/moneypuck/supplements")
LIMIT = 8 * 1024**2


class FeedRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Проверяем адрес до отправки следующего запроса
        dest = urlparse(newurl)
        if (
            dest.scheme != "https"
            or dest.hostname not in ("moneypuck.com", "www.moneypuck.com")
            or (
                dest.username is not None
                or dest.password is not None
                or dest.port not in (None, 443)
            )
        ):
            raise ValueError("Недопустимый адрес перенаправления MoneyPuck")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def get(path):
    if (
        not re.fullmatch(r"[a-zA-Z0-9._/-]+", path)
        or ".." in path
        or path.startswith("/")
    ):
        raise ValueError(path)
    for attempt in range(3):
        try:
            request = Request(
                BASE + path, headers={"User-Agent": "ICE-EDGE (student research)"}
            )
            with build_opener(FeedRedirect()).open(request, timeout=16) as response:
                if urlparse(response.url).hostname not in (
                    "moneypuck.com",
                    "www.moneypuck.com",
                ):
                    raise ValueError("Неизвестный адрес ответа")
                data = response.read(LIMIT + 1)
                if not data or len(data) > LIMIT:
                    raise ValueError("Недопустимый размер ответа")
                return data, response.headers.get("Last-Modified")
        except HTTPError as err:
            if err.code not in (429, 502, 503, 504) or attempt == 2:
                raise
            delay = err.headers.get("Retry-After", "")
            wait = int(delay) if delay.isdigit() else 10
            if wait > 90:
                raise
            time.sleep(max(wait, 5))
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def store(project, label, content, modified, received):
    key = sha256(content).hexdigest()
    directory = project / FOLDER / label
    (directory / "history").mkdir(parents=True, exist_ok=True)
    file = directory / (key + ".gz")
    if not file.exists():
        atomic_write(file, gzip.compress(content, compresslevel=3, mtime=0))
    pointer = directory / "current.json"
    previous = read_json(pointer) if pointer.is_file() else {}
    at = received.isoformat()
    if previous.get("checked_at", "") > at:
        raise ValueError("Устаревший ответ MoneyPuck")
    known = previous["known_at"] if previous.get("sha256") == key else at
    reference = dict(sha256=key, known_at=known, checked_at=at, modified=modified)
    if known == at:
        atomic_write(
            directory / "history" / (received.strftime("%Y%m%dT%H%M%S%f") + ".json"),
            json_bytes(reference),
        )
    atomic_write(pointer, json_bytes(reference))
    return reference


def latest(project, label, at, max_age=None):
    directory = project / FOLDER / label
    pointer = directory / "current.json"
    if not pointer.exists():
        return None, None
    reference = read_json(pointer)
    if instant(reference["known_at"]) > at:
        return None, None
    if max_age:
        verified = instant(reference["checked_at"])
        issued = (
            parsedate_to_datetime(reference["modified"]) if reference.get("modified") else verified
        )
        if at - min(verified, issued) > max_age or issued > at + timedelta(minutes=5):
            return None, None
    with gzip.open(directory / (reference["sha256"] + ".gz")) as stream:
        data = stream.read(LIMIT + 1)
    if sha256(data).hexdigest() != reference["sha256"]:
        raise ValueError("Изменён снимок MoneyPuck")
    return reference, data


def injuries(raw):
    rows = {}
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    for entry in reader:
        player_id = int(entry["playerId"])
        day = entry["dateOfReturn"].strip()
        if day:
            datetime.fromisoformat(day)
        if player_id in rows or player_id <= 0 or not entry["teamCode"]:
            raise ValueError("Неоднозначный список травм")
        rows[player_id] = (entry["teamCode"], entry["playerInjuryStatus"], day)
    if not rows:
        raise ValueError("Пустой список травм")
    return rows


def update_injuries(project, fetch=get):
    raw, modified = fetch("playerData/playerNews/current_injuries.csv")
    entries = injuries(raw)
    at = now_utc()
    if modified and parsedate_to_datetime(modified) > at + timedelta(minutes=5):
        raise ValueError("Список травм датирован будущим")
    return dict(count=len(entries), **store(project, "injuries", raw, modified, at))


def report_path(project, gid, kind):
    if kind not in ("TH", "TV", "OI") or not 2007020000 < gid < 2200000000:
        raise ValueError((gid, kind))
    return project / FOLDER / "games" / str(gid) / (kind + ".gz")


def load_report(project, gid, kind):
    path = report_path(project, gid, kind)
    if path.is_file():
        with gzip.open(path) as stream:
            return stream.read(LIMIT + 1).decode("utf-8-sig", "replace")
    return None


def download(project, jobs, fetch=get, *, revised=()):
    counts = Counter()
    errors = []
    queue = sorted(set(jobs))
    for i, (game_id, kind) in enumerate(queue):
        path = report_path(project, game_id, kind)
        if path.exists() and game_id not in revised:
            counts["cached"] += 1
            continue
        year = game_id // 1000000
        prefix, ext = ("on_ice", "csv") if kind == "OI" else ("nhl/shiftReports", "HTM")
        route = f"{prefix}/{year}{year+1}/{kind}{game_id%1000000:06d}.{ext}"
        try:
            time.sleep(0.65)
            body, _ = fetch(route)
            if kind == "OI":
                if not re.match(rb"\d+,\|\[", body.lstrip()):
                    raise ValueError("Неверная таблица событий")
            elif (
                b"Time On Ice Report" not in body
                or b">Final<" not in body
                or f">Game {game_id%10000:04d}<".encode() not in body
            ):
                raise ValueError("Не подтверждён отчёт о сменах")
            path.parent.mkdir(exist_ok=True, parents=True)
            if path.exists():
                before = path.read_bytes()
                if gzip.decompress(before) == body:
                    counts["unchanged"] += 1
                    continue
                archive = path.parent / "history"
                archive.mkdir(exist_ok=True)
                atomic_write(
                    archive / (kind + "-" + sha256(before).hexdigest() + ".gz"), before
                )
            atomic_write(path, gzip.compress(body, compresslevel=3, mtime=0))
            counts[kind] += 1
        except (ValueError, OSError) as exc:
            errors.append((game_id, kind, str(exc)))
            if isinstance(exc, HTTPError) and exc.code == 429:
                errors.extend((g, k, "HTTP 429") for g, k in queue[i + 1 :])
                break
    return dict(counts=dict(counts), errors=errors)


def fixtures(raw, year):
    result = {}
    for entry in json.loads(raw):
        game_id = entry["id"]
        if type(game_id) is not int or game_id // 10000 != year * 100 + 2 or str(game_id) in result:
            raise ValueError(f"Недопустимый номер игры {game_id}")
        day = datetime.strptime(entry["est"], "%Y%m%d %H:%M:%S").replace(
            tzinfo=calendar.LEAGUE_ZONE
        )
        home, away = club(entry["h"]), club(entry["a"])
        if not home or not away or home == away or calendar.season_for(day.date()) != year:
            raise ValueError(f"Ошибка расписания {game_id}")
        result[str(game_id)] = dict(
            game_id=game_id,
            date=day.date().isoformat(),
            season=year,
            game_type=2,
            home=home,
            away=away,
            start_time_utc=day.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
    if not result:
        raise ValueError("Пустое расписание")
    return result


# Проверка окончания игры по результатам на странице матча
def final_from_page(doc, game):
    game_id = str(game["game_id"])
    for row in re.findall(r"<tr\b.*?</tr>", doc, re.I | re.S):
        numbers = set(re.findall(r"g\.htm\?id=(\d+)", row))
        if numbers != {game_id}:
            continue
        teams = re.findall(r"/logos/([A-Za-z.]+)\.png", row)
        if [club(t) for t in teams] != [game["away"], game["home"]]:
            continue
        cells = re.findall(r"<td\b[^>]*>(.*?)</td>", row, re.I | re.S)
        matches = []
        for cell in cells or [row]:
            text = re.sub(r"<[^>]*>", " ", cell).replace("&nbsp;", " ")
            match = re.fullmatch(
                r"\s*(\d+)\s*-\s*(\d+)\s+Final(?:\s*\((OT|SO|Shootout)\))?\s*", text, re.I
            )
            if match:
                matches.append(match)
        if len(matches) != 1:
            continue
        hit = matches[0]
        score = [int(hit[2]), int(hit[1])]
        period = (hit[3] or "REG").upper()
        if period == "SHOOTOUT":
            period = "SO"
        if score[0] != score[1] and (
            period == "REG" or abs(score[0] - score[1]) == 1
        ):
            return period, score
    return None


def refresh(project, clock=calendar.now_utc, fetch=get):
    at = clock()
    year = calendar.season_for(at.astimezone(calendar.LEAGUE_ZONE).date())
    name = f"schedule_{year}"
    raw, modified = fetch(f"OldSeasonScheduleJson/SeasonSchedule-{year}{year+1}.json")
    rows = fixtures(raw, year)
    file = _cache_path(project)
    history = calendar.load(project, year)["games"]
    old = _load(file)
    known = history | old["games"]
    missing = {
        k
        for k, v in known.items()
        if v["game"]["season"] == year and v["game"]["game_type"] == 2 and k not in rows
    }
    if missing:
        raise ValueError(f"Выгрузка без ранее известных матчей {sorted(missing)[:4]}")
    for key, event in rows.items():
        prev = known.get(key, {}).get("game", {})
        if not prev:
            game = event | dict(state="FUT", schedule_state="OK", team_resolution="known", neutral_site=None)
            known[key] = dict(game=game, at=at.isoformat())
            continue
        if any(event[field] != prev.get(field) for field in ("home", "away")):
            raise ValueError(f"Изменились участники игры {key}")
        if prev["state"] in FINAL and event["date"] != prev["date"]:
            raise ValueError(f"Изменилась дата завершённой игры {key}")
    reference = store(project, name, raw, modified, clock())
    reports = {}
    pending = []
    for key, event in rows.items():
        prev = known[key]["game"]
        if prev["state"] in FINAL or calendar.instant(event["start_time_utc"]) > at:
            continue
        day = event["date"]
        if day not in reports:
            try:
                content, stamp = fetch(f"dates/{day.replace('-', '')}.htm")
                reports[day] = content.decode("utf-8-sig", "replace")
            except OSError:
                reports[day] = ""
        if not final_from_page(reports[day], event):
            pending.append(key)
    with state_lock(file.parent):
        current = _load(file)
        if current.get("coverage", {}).get("attempted_at", "") > at.isoformat():
            return current["coverage"]
        stamp = clock().isoformat()
        for key, event in rows.items():
            prior = current["games"].get(key, known[key])
            previous_game = prior["game"]
            # Завершённые игры из сезонной истории уже учтены в признаках
            if previous_game["state"] in FINAL:
                continue
            game = previous_game | event
            start = calendar.instant(event["start_time_utc"])
            if start <= at:
                result = final_from_page(reports.get(event["date"], ""), event)
                if result:
                    phase, score = result
                    game.update(
                        state="OFF",
                        last_period_type=phase,
                        final_score=score,
                        score=score,
                    )
                elif game["state"] not in ("LIVE", "CRIT"):
                    game.update(state="FUT")
            elif previous_game["state"] in ("LIVE", "CRIT"):
                raise ValueError(f"Перенос уже начавшейся игры {key}")
            revision = calendar.revision(game)
            first = (
                prior.get("first_seen", prior["at"])
                if revision == calendar.revision(previous_game)
                else stamp
            )
            record = dict(
                game=game,
                revision=revision,
                first_seen=first,
                at=stamp,
                page=reference["sha256"],
                received_at=stamp,
                provider="MoneyPuck",
                metadata_origin=prior.get("metadata_origin", "unknown"),
                schedule_provider="MoneyPuck",
                schedule_sha256=reference["sha256"],
            )
            if game["state"] in FINAL:
                record["fact_seen"] = stamp
            current["games"][key] = record
            current["days"][event["date"]] = stamp
        coverage = dict(
            complete=True,
            provider="MoneyPuck",
            attempted_at=at.isoformat(),
            imported_at=stamp,
            last_successful_at=stamp,
            errors={},
            conflicts={},
            snapshot_sha256=reference["sha256"],
            expected_weeks=[],
            pages={},
            pending_finals=pending,
            first_date=min(scheduled_game["date"] for scheduled_game in rows.values()),
            last_date=max(scheduled_game["date"] for scheduled_game in rows.values()),
        )
        current["coverage"] = coverage
        atomic_write(file, json_bytes(current))
    return coverage


def history(project, year, clock=calendar.now_utc, training_only=False):
    if training_only:
        return calendar.load(project, year, training_only=True)
    directory = project / calendar.DIRECTORY
    schedule = calendar.load_calendar(project)
    with state_lock(directory):
        data = calendar.load(project, year)
        for key, row in schedule["games"].items():
            game = row["game"]
            if (
                game["season"] != year
                or game["game_type"] != 2
                or game["state"] not in FINAL
            ):
                continue
            prior = data["games"].get(key, {})
            if (
                prior
                and prior["game"]["state"] in FINAL
                and row.get("provider") != "MoneyPuck"
            ):
                continue
            signature = digest(
                [
                    game[k]
                    for k in (
                        "date",
                        "home",
                        "away",
                        "state",
                        "last_period_type",
                        "final_score",
                    )
                ]
            )
            seen = (
                prior["known_at"]
                if prior.get("signature") == signature
                else row.get("fact_seen", row["at"])
            )
            data["games"][key] = dict(
                game=game, known_at=seen, signature=signature, page=row["page"]
            )
        data.update(
            season=year, checked_at=clock().isoformat(), errors={}, provider="MoneyPuck"
        )
        atomic_write(directory / f"{year}.json", json_bytes(data))
    return data

def refresh_history(project, *, clock=calendar.now_utc, historic_season=None, training_only=False):
    day = clock().astimezone(calendar.LEAGUE_ZONE).date()
    return history(project, historic_season or calendar.season_for(day), clock, training_only)


def table(project, gid, kind, fetch):
    directory = f"daily/{gid}/{kind}"
    reference, raw = latest(project, directory, calendar.now_utc())
    # Повторно запрашиваем незавершённые таблицы, если их ещё не приняли в базу
    if fetch and (
        not raw
        or calendar.now_utc() - calendar.instant(reference["checked_at"])
        >= timedelta(minutes=15)
    ):
        route = "gameData" if kind == "events" else "playerData/games"
        year = gid // 1000000
        raw, updated = get(f"{route}/{year}{year+1}/{gid}.csv")
        if not raw.startswith((b"id,", b"gameId,", b"\xef\xbb\xbf")):
            raise ValueError(f"Недоступны события {gid}")
        reference = store(project, directory, raw, updated, calendar.now_utc())
    if not raw:
        raise ValueError(f"Нет данных {gid}")
    return csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))


def _goalie_count(row, field):
    try:
        return results.count(row.get(field))
    except (TypeError, ValueError):
        return None


def _assign_goalie_stats(goalies, individual, against, allowed, regulation):
    for side in results.SIDES:
        active = [goalie for goalie in goalies if goalie["side"] == side and goalie["played"]]
        for goalie in goalies:
            if goalie["side"] == side:
                goalie.update(shots=None, against=None, saves=None)
        if len(active) == 1:
            active[0].update(shots=against[side], against=allowed[side])
        elif active and regulation:
            # Проверка статистики вратарей с учётом овертайма
            for field, total in (("shots", against[side]), ("against", allowed[side])):
                values = [individual[side, goalie["player_id"]][field] for goalie in active]
                if None not in values and sum(values) == total:
                    for goalie, value in zip(active, values, strict=True):
                        goalie[field] = value
                        goalie["source"] = "MONEYPUCK_CSV"
        for goalie in active:
            if goalie["shots"] is not None and goalie["against"] is not None and goalie["shots"] >= goalie["against"]:
                goalie["saves"] = goalie["shots"] - goalie["against"]


def read_match(project, game, fetch):
    game_id = game["game_id"]
    players, goalies, numbers = [], [], {}
    individual = {}
    both = {"HOME": {}, "AWAY": {}}
    for player_row in table(project, game_id, "players", fetch):
        if player_row["situation"] != "all" or player_row["position"] in (
            "Team Level",
            "line",
            "pairing",
        ):
            continue
        if not player_row["playerId"].isdecimal() or int(player_row["gameId"]) != game_id:
            raise ValueError("Неверная строка состава")
        side = "HOME" if club(player_row["team"]) == game["home"] else "AWAY"
        if club(player_row["team"]) != game[side.lower()]:
            raise ValueError("Не совпадают команды")
        player_id = int(player_row["playerId"])
        total = int(float(player_row["I_F_iceTime"]))
        if total > 0:
            if player_id in both[side] or player_id < 1:
                raise ValueError(f"Неоднозначный игрок {game_id}/{player_id}")
            both[side][player_id] = (player_row["playerName"], player_row["position"], total)
            if player_row["position"] == "G":
                individual[side, player_id] = dict(
                    shots=_goalie_count(player_row, "OnIce_A_shotsOnGoal"),
                    against=_goalie_count(player_row, "OnIce_A_goals"),
                )
    for side, tag in zip(results.SIDES, ("TH", "TV")):
        people = both[side]
        jerseys, starters = {}, []
        doc = load_report(project, game_id, tag)
        if not doc:
            raise ValueError("Не загружены смены")
        clocks = results.report_times(
            doc, game, side, {}, participants=people, starters=starters, jerseys=jerseys
        )
        if not people or len(clocks) != len(people):
            raise ValueError(
                f"Неполный состав {game_id}/{side} {len(clocks)}/{len(people)}"
            )
        numbers[side] = jerseys
        for player_id, (name, role, _) in people.items():
            row = dict(
                player_id=player_id,
                name=name,
                side=side,
                time=clocks[side, player_id]["time"],
                time_verified=True,
            )
            if role == "G":
                goalies.append(
                    row
                    | dict(
                        played=int(row["time"] > 0),
                        start=int(player_id == starters[0][0]) if len(starters) == 1 else None,
                        source="MONEYPUCK_EVENTS",
                    )
                )
            else:
                players.append(row | dict(role=role))
    shots, goals, against, allowed = Counter(), Counter(), Counter(), Counter()
    end = []
    for event in table(project, game_id, "events", fetch):
        if event["event"] == "PEND":
            end.append(int(event["time"]))
            if len(end) == 3:
                break
        if event["event"] not in ("GOAL", "SHOT"):
            continue
        side = event["team"]
        match = re.match(
            r"^([A-Z.]+)\s+(?:ONGOAL\s*-\s*)?#(\d+)\b",
            event["eventDescriptionRaw"].strip(),
        )
        if side not in both or not match or club(match[1]) != game[side.lower()]:
            raise ValueError("Не определён автор броска")
        player_id = numbers[side][int(match[2])]
        shots[side, player_id] += 1
        goals[side, player_id] += int(event["event"] == "GOAL")
        if float(event["shotOnEmptyNet"]) == 0:
            opposite = "HOME" if side == "AWAY" else "AWAY"
            against[opposite] += 1
            allowed[opposite] += int(event["event"] == "GOAL")
    if end != [1200, 2400, 3600]:
        raise ValueError("Неполные периоды")
    for p in players:
        idx = p["side"], p["player_id"]
        p.update(shots=shots[idx], goals=goals[idx])
    _assign_goalie_stats(goalies, individual, against, allowed, game["last_period_type"] == "REG")
    game_summary = {
        k: game[k]
        for k in (
            "game_id",
            "home",
            "away",
            "date",
            "season",
            "last_period_type",
            "final_score",
        )
    }
    game_summary.update(
        reg=game["last_period_type"] == "REG",
        source="MONEYPUCK_EVENTS",
        shots=[sum(v for (s, _), v in shots.items() if s == t) for t in results.SIDES],
        goals=[sum(v for (s, _), v in goals.items() if s == t) for t in results.SIDES],
    )
    expected = game["final_score"] if game_summary["reg"] else [min(game["final_score"])] * 2
    if game_summary["goals"] != expected or sum(game_summary["shots"]) != sum(p["shots"] for p in players):
        raise ValueError("Расхождение итогов матча")
    return game_summary, dict(players=players, goalies=goalies)


def reserves(doc, game, played):
    # Получаем информацию о запасных вратарях
    if doc["id"] != game["game_id"] or doc["gameDate"] != game["date"]:
        raise ValueError("Не совпадает игра в заявке")
    sides = {}
    for side in results.SIDES:
        team = doc[side.lower() + "Team"]
        if club(team["abbrev"]) != game[side.lower()] or team["id"] in sides:
            raise ValueError("Не совпадают команды в заявке")
        sides[team["id"]] = side
    active = {(p["side"], p["player_id"]) for p in played if p.get("played")}
    found = set()
    out = []
    for person in doc["rosterSpots"]:
        if person["positionCode"] != "G":
            continue
        player_id = person["playerId"]
        side = sides[person["teamId"]]
        if type(player_id) != int or player_id <= 0 or any(k[1] == player_id for k in found):
            raise ValueError("Неоднозначный вратарь в заявке")
        found.add((side, player_id))
        if (side, player_id) not in active:
            name = " ".join(
                person[field]["default"] for field in ("firstName", "lastName")
            )
            out.append(
                dict(
                    side=side,
                    player_id=player_id,
                    name=name,
                    played=0,
                    start=0,
                    time=0,
                    saves=None,
                    shots=None,
                    against=None,
                    source="MONEYPUCK_ROSTER",
                )
            )
    if not active <= found or not all(
        any(s == side for s, _ in active) for side in results.SIDES
    ):
        raise ValueError("Играющий вратарь отсутствует в заявке")
    return out


def update_reserves(project, year, fetch):
    errors = {}
    received = []
    with closing(sqlite3.connect(project / results.DATABASE, timeout=30)) as db:
        with db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS mp_bench(gid INTEGER PRIMARY KEY, sha TEXT, entries TEXT, received TEXT)"
            )
        pending = db.execute(
            "SELECT e.gid,e.summary,e.detail,e.sha FROM mp_early e LEFT JOIN mp_bench b ON b.gid=e.gid "
            "WHERE e.season=? AND (b.gid IS NULL OR b.sha!=e.sha) "
            "AND NOT EXISTS(SELECT 1 FROM results r WHERE r.gid=e.gid)",
            (year,),
        ).fetchall()
        if fetch:
            for game_id, sm, de, key in pending:
                try:
                    raw, _ = get(f"nhl/gamecenter/play-by-play/{year}/{game_id}.json")
                    extra = reserves(
                        json.loads(raw),
                        json.loads(sm),
                        results._decode_detail(de)["goalies"],
                    )
                    received.append(
                        (
                            game_id,
                            key,
                            json_bytes(extra).decode(),
                            calendar.now_utc().isoformat(),
                        )
                    )
                except (OSError, ValueError, TypeError, KeyError) as exc:
                    errors[game_id] = str(exc)
                time.sleep(0.65)
        with db:
            db.executemany("INSERT OR REPLACE INTO mp_bench VALUES(?,?,?,?)", received)
    return dict(imported=len(received), errors=errors)


def update(project, year, fetch=True):
    matches = calendar.load_calendar(project)["games"]
    errors = {}
    saved = {}
    with closing(sqlite3.connect(project / results.DATABASE, timeout=30)) as db:
        with db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS mp_early(gid INTEGER PRIMARY KEY,season INTEGER,summary TEXT,"
                "detail BLOB,sha TEXT,received TEXT)"
            )
        present = {
            r[0]
            for r in db.execute(
                "SELECT gid FROM results UNION SELECT gid FROM mp_early"
            )
        }
        pending = [
            row["game"]
            for row in matches.values()
            if row["game"]["game_id"] not in present
            and row["game"]["season"] == year
            and row["game"]["game_type"] == 2
            and row["game"]["state"] in ("OFF", "FINAL")
        ]
        if fetch:
            download(
                project, [(g["game_id"], tag) for g in pending for tag in ("TH", "TV")]
            )
        for game in pending:
            game_id = game["game_id"]
            try:
                g, data = read_match(project, game, fetch)
                saved[game_id] = (
                    game_id,
                    year,
                    json_bytes(g).decode(),
                    results._encode_detail(data),
                    digest([g, data]),
                    calendar.now_utc().isoformat(),
                )
            except (OSError, ValueError, TypeError, KeyError) as error:
                errors[game_id] = str(error)
        with db:
            db.executemany(
                "INSERT OR IGNORE INTO mp_early VALUES(?,?,?,?,?,?)", saved.values()
            )
    return dict(
        imported=len(saved), errors=errors, bench=update_reserves(project, year, fetch)
    )


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def season_inputs(project, year, matches):
    files = read_json(project / "data/moneypuck/current.json")["seasons"][str(year)][
        "files"
    ]
    people = defaultdict(dict)
    periods = defaultdict(set)
    events = defaultdict(list)
    for category in ("Skaters", "Goalies"):
        for player_row in rows(_reference(project, files, f"by_game/{category}_{year}.csv")):
            game_id = int(player_row["gameId"])
            if (
                game_id not in matches
                or player_row["situation"] != "all"
                or float(player_row["icetime"]) <= 0
            ):
                continue
            side = player_row["home_or_away"]
            if results.club(player_row["playerTeam"]) != matches[game_id][side.lower()]:
                raise ValueError(f"Изменилась команда {game_id}")
            player_id = int(player_row["playerId"])
            if player_id in people[game_id, side]:
                raise ValueError(f"Повторный участник {game_id}/{player_id}")
            people[game_id, side][player_id] = (
                player_row["name"],
                "G" if category == "Goalies" else player_row["position"],
                int(float(player_row["icetime"])),
            )
    for player_row in rows(_reference(project, files, f"shots/shots_{year}.csv")):
        game_id = year * 1000000 + int(float(player_row["game_id"])) % 1000000
        if game_id not in matches or player_row["period"] not in ("1", "2", "3"):
            continue
        if any(
            results.club(player_row[k + "TeamCode"]) != matches[game_id][k] for k in ("home", "away")
        ):
            raise ValueError(f"Изменились участники {game_id}")
        periods[game_id].add(player_row["period"])
        if (
            player_row["team"] in ("HOME", "AWAY")
            and player_row["goalieIdForShot"]
            and float(player_row["shotOnEmptyNet"]) == 0
            and player_row["event"] in ("GOAL", "SHOT", "MISS")
        ):
            side = "AWAY" if player_row["team"] == "HOME" else "HOME"
            events[game_id, side].append(
                (
                    int(float(player_row["id"])),
                    int(float(player_row["goalieIdForShot"])),
                    int(player_row["period"]),
                )
            )
    directory = results.player_directory(
        _reference(project, files, "allPlayersLookup.csv")
    )
    return people, events, periods, directory


def numbers(doc, side):
    out = {}
    j = 1 if side == "HOME" else 3
    for row in csv.reader(io.StringIO(doc), quotechar="|"):
        if not row:
            continue
        if len(row) != 5 or not row[0].isdecimal() or int(row[0]) in out:
            return {}
        jerseys = re.findall("'([0-9]+)'", row[j])
        positions = re.findall("'([A-Z]+)'", row[j + 1])
        if len(jerseys) != len(positions) or positions.count("G") > 1:
            return {}
        out[int(row[0])] = (
            int(jerseys[positions.index("G")]) if "G" in positions else None
        )
    return out


def starter(pool, shots, lineup, shifts, complete):
    if not complete or not pool:
        return None, "incomplete"
    opening = [player_id for _, player_id, period in sorted(shots) if period == 1]
    if len(pool) == 1:
        if opening and set(opening) == pool:
            return opening[0], "single"
        return None, "unknown"
    if not lineup or min(lineup) > 8 or not lineup[min(lineup)]:
        return None, "no_opening"
    first = lineup[min(lineup)]
    jerseys = set(lineup.values()) - {None}
    mapping = defaultdict(set)
    for eid, player_id, _ in shots:
        number = lineup.get(eid)
        if number:
            mapping[number].add(player_id)
    used = set().union(*mapping.values())
    clean = (
        len(pool) == len(jerseys)
        and len(used) == len(mapping)
        and all(len(ids) == 1 and ids <= pool for ids in mapping.values())
    )
    if clean and first in mapping:
        return next(iter(mapping[first])), "on_ice"
    if clean and len(pool - used) == 1:
        return next(iter(pool - used)), "remaining"
    # Если номера при замене расходятся, связываем первое
    # появление игрока с началом смены
    if len(shifts) == 1 and shifts[0][1] == first and shifts[0][0] in pool:
        if not mapping.get(first) or mapping[first] == {shifts[0][0]}:
            return shifts[0][0], "shift"
    return None, "ambiguous"


def source_changes(project, year):
    with closing(results.connect(project / results.DATABASE)) as db:
        source = {
            game_id: sha256(raw.encode("utf-8") + (detail or b"")).hexdigest()
            for game_id, raw, detail in db.execute(
                "SELECT gid,summary,detail FROM money_source WHERE gid BETWEEN ? AND ?",
                (year * 1000000, (year + 1) * 1000000 - 1),
            )
        }
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='mp_supplement_source'"
        ).fetchone():
            return source, set()
        previous = dict(db.execute("SELECT gid,sha FROM mp_supplement_source"))
    return source, {
        game_id
        for game_id, value in source.items()
        if game_id in previous and previous[game_id] != value
    }


def initialize_tracking(db):
    db.execute(
        "CREATE TABLE IF NOT EXISTS mp_filled("
        "gid INTEGER,side TEXT,pid INTEGER,field TEXT,value INTEGER,"
        "PRIMARY KEY(gid,side,pid,field))"
    )
    db.execute(
        "CREATE TABLE IF NOT EXISTS mp_supplement_source(gid INTEGER PRIMARY KEY, sha TEXT)"
    )


def enrich(db, gid, data, clocks, starts, differences):
    # Обновляем автоматически заполненные поля, сохраняя ручные исправления
    auto = {
        (s, p, k): v
        for s, p, k, v in db.execute(
            "SELECT side,pid,field,value FROM mp_filled WHERE gid=?", (gid,)
        )
    }
    blocked = set()
    for entry in data["goalies"]:
        side, player_id = entry["side"], entry["player_id"]
        old = entry.get("start")
        if (
            side in starts
            and old is not None
            and old != int(starts[side] == player_id)
            and auto.get((side, player_id, "start")) != old
        ):
            blocked.add(side)
            differences.append([gid, player_id, "start", old, int(starts[side] == player_id)])
    dirty = False
    for group in ("players", "goalies"):
        for entry in data[group]:
            side, player_id = entry["side"], entry["player_id"]
            values = {"time": clocks.get((side, player_id))}
            if group == "goalies" and side in starts and side not in blocked:
                values["start"] = int(player_id == starts[side])
            for field, value in values.items():
                prior = entry.get(field)
                if value is None or value == prior:
                    continue
                if prior is not None and auto.get((side, player_id, field)) != prior:
                    differences.append([gid, player_id, field, prior, value])
                    continue
                db.execute(
                    "INSERT OR REPLACE INTO mp_filled VALUES(?,?,?,?,?)",
                    (gid, side, player_id, field, value),
                )
                entry[field] = value
                dirty = True
                if field == "time":
                    entry["time_verified"] = True
                    if group == "goalies" and value:
                        entry["played"] = 1
    return dirty


def prepare(project, year, fetch=True, *, revised=()):
    matches = results.summaries(project, year, early=False)
    known = (
        calendar.load(project, year)["games"] | calendar.load_calendar(project)["games"]
    )
    people, events, periods, directory = season_inputs(project, year, matches)
    jobs = []
    for game_id, game in matches.items():
        for side, tag in (("HOME", "TH"), ("AWAY", "TV")):
            multiple = sum(x[1] == "G" for x in people[game_id, side].values()) > 1
            if not game["reg"] or multiple:
                jobs.append((game_id, tag))
            if multiple:
                jobs.append((game_id, "OI"))
    network = download(project, jobs, revised=revised) if fetch else {}
    output, audit = {}, Counter()
    for game_id, match in matches.items():
        calendar_game = known.get(str(game_id), {}).get("game", {})
        if any(calendar_game.get(k) != match[k] for k in ("home", "away", "date")) or calendar_game.get(
            "state"
        ) not in ("OFF", "FINAL"):
            audit["not_final"] += 1
            continue
        clocks, starts = {}, {}
        complete = periods[game_id] == {"1", "2", "3"}
        for side, tag in (("HOME", "TH"), ("AWAY", "TV")):
            participants = people[game_id, side]
            pool = {player_id for player_id, row in participants.items() if row[1] == "G"}
            shifts = []
            doc = load_report(project, game_id, tag)
            if doc:
                parsed = results.report_times(
                    doc, calendar_game, side, directory, participants=participants, starters=shifts
                )
                for (_, player_id), player in parsed.items():
                    clocks[side, player_id] = player["time"]
            else:
                parsed = {}
            if not match["reg"]:
                audit["ot_expected"] += len(participants)
                audit["ot_matched"] += len(parsed)
            lineup = (
                numbers(load_report(project, game_id, "OI") or "", side)
                if len(pool) > 1
                else {}
            )
            player_id, how = starter(pool, events[game_id, side], lineup, shifts, complete)
            audit[how] += 1
            if player_id is not None:
                starts[side] = player_id
        output[game_id] = (calendar_game, clocks, starts)
    return output, dict(audit), network


def fill_daily_times(db, game, data):
    # Сводка матча иногда приходит раньше сезонной таблицы с временем игроков
    groups = ("players", "goalies")
    if not any(row.get("time") is None for group in groups for row in data[group]):
        return False
    if not results.available(db):
        return False
    early = db.execute("SELECT summary,detail,sha FROM mp_early WHERE gid=?", (game["game_id"],)).fetchone()
    if not early:
        return False
    summary, daily = json.loads(early[0]), results._decode_detail(early[1])
    if (not daily or digest([summary, daily]) != early[2]
            or results.canonical_game(summary) != results.canonical_game(game)
            or summary["reg"] != game["reg"] or summary["goals"] != game["goals"]):
        return False
    changed = False
    for group in groups:
        verified = results._result_index(game["game_id"], daily[group])
        for row in data[group]:
            if row.get("time") is not None or (group == "goalies" and row.get("played") == 0):
                continue
            source = verified.get((row["side"], row["player_id"]), {})
            seconds = source.get("time")
            if source.get("time_verified") and type(seconds) is int and 0 <= seconds <= 3600:
                row.update(time=seconds, time_verified=True)
                if group == "goalies" and seconds:
                    row["played"] = 1
                changed = True
    return changed


def supplement(project, *, fetch=True, season=None):
    year = season or read_json(project / "data/moneypuck/current.json")["latest_season"]
    manifest = (project / "data/moneypuck/current.json").read_bytes()
    versions_by_game, revised = source_changes(project, year)
    output, audit, network = prepare(project, year, fetch=fetch, revised=revised)
    retry = {i[0] for i in network.get("errors", [])} | (set() if fetch else revised)
    changed = []
    differences = []
    when = calendar.now_utc().isoformat()
    with closing(sqlite3.connect(project / results.DATABASE, timeout=30)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        initialize_tracking(db)
        db.execute(
            "CREATE TABLE IF NOT EXISTS mp_facts(gid INTEGER PRIMARY KEY, sha TEXT, received TEXT)"
        )
        if manifest != (project / "data/moneypuck/current.json").read_bytes():
            raise ValueError("Сменилась выгрузка MoneyPuck")
        for game_id, (fixture, clocks, starts) in output.items():
            sm, raw = db.execute(
                "SELECT summary,detail FROM results WHERE gid=?", (game_id,)
            ).fetchone()
            game = json.loads(sm)
            data = results._decode_detail(raw)
            if not data:
                continue
            dirty = False
            for field in ("last_period_type", "final_score"):
                if not game["reg"] and fixture.get(field) and not game.get(field):
                    game[field] = fixture[field]
                    dirty = True
            if game_id not in retry:
                dirty = enrich(db, game_id, data, clocks, starts, differences) or dirty
                if game_id in versions_by_game:
                    db.execute(
                        "INSERT INTO mp_supplement_source VALUES(?,?) ON CONFLICT(gid) "
                        "DO UPDATE SET sha=excluded.sha WHERE sha!=excluded.sha",
                        (game_id, versions_by_game[game_id]),
                    )
            dirty = fill_daily_times(db, game, data) or dirty
            if dirty:
                changed.append(game_id)
                db.execute(
                    "UPDATE results SET summary=?,detail=? WHERE gid=?",
                    (json_bytes(game).decode(), results._encode_detail(data), game_id),
                )
            key = digest([game, data])
            db.execute(
                "INSERT INTO mp_facts VALUES(?,?,?) ON CONFLICT(gid) DO UPDATE SET "
                "sha=excluded.sha,received=excluded.received WHERE sha!=excluded.sha",
                (game_id, key, when),
            )

    early = update(project, year, fetch)
    versions = defaultdict(dict)
    for game_id, (game, _, key, _) in confirmed_inputs(
        project, year, calendar.now_utc()
    ).items():
        for team in (game["home"], game["away"]):
            versions[team][str(game_id)] = key
    path = project / "runtime/maintenance/mp_teams.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, json_bytes({k: digest(v) for k, v in versions.items()}))
    return dict(
        year=year,
        games=len(output),
        changed=len(changed),
        conflicts=differences,
        audit=audit,
        network=network,
        early=early,
        pending=len(early["errors"]) + len(network.get("errors", [])),
    )


def confirmed_inputs(project, year, at):
    values = {}
    path = project / results.DATABASE
    if not path.is_file():
        return values
    with closing(results.connect(path)) as db:
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='mp_facts'"
        ).fetchone():
            return values
        for game_id, raw, detail, key, received in db.execute(
            "SELECT gid,summary,detail,sha,received FROM results JOIN mp_facts USING(gid) WHERE season=?",
            (year,),
        ):
            if calendar.instant(received) > at or not detail:
                continue
            g, data = json.loads(raw), results._decode_detail(detail)
            if digest([g, data]) == key:
                values[game_id] = (g, data, key, received)
    return values


def apply_confirmed(fact, receipt):
    confirmed_game, detail, version, received = receipt
    if (
        any(confirmed_game[k] != fact["frame"][k] for k in ("home", "away", "game_id", "season"))
        or confirmed_game["date"] != fact["frame"]["game_date"]
    ):
        raise ValueError("Разные матчи при подготовке истории")
    people = {(p["side"], p["player_id"]): p for p in detail["players"]}
    for index, name in enumerate(("HOME", "AWAY")):
        team_code = confirmed_game[name.lower()]
        for metric, field in (("sog", "shots"), ("goals", "goals")):
            if confirmed_game.get(field) and type(confirmed_game[field][index]) is int:
                fact["sides"][team_code]["counts"][metric] = (
                    confirmed_game[field][index],
                    "ATTESTED",
                    version,
                    "MONEYPUCK",
                )
    for team, player_id, actor in fact["actors"]:
        player = people.get(("HOME" if team == confirmed_game["home"] else "AWAY", player_id))
        if not player or actor["role"] != "SKATER":
            continue
        for metric, field in (("sog", "shots"), ("goals", "goals")):
            if type(player.get(field)) is int:
                actor["counts"][metric] = (
                    player[field],
                    "ATTESTED",
                    version,
                    "MONEYPUCK",
                )
        # Если голов больше, чем бросков в створ, отмечаем расхождение.
        # В данных для обучения число голов оставляем неизвестным
        goals, shots = actor["counts"]["goals"][0], actor["counts"]["sog"][0]
        if type(goals) is int and type(shots) is int and goals > shots:
            actor["counts"]["goals"] = (None, "CONFLICT", version, "GOAL_WITHOUT_SHOT")
        sec = player.get("time")
        if type(sec) is int and 0 <= sec <= 3600:
            actor["time"].update(reg=sec, reg_play=int(sec > 0))
    fact["known_at"] = max(received, fact["known_at"])


def training_fact(project, game, at):
    game_id = game["game_id"]
    with closing(results.connect(project / results.DATABASE)) as db:
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='mp_facts'"
        ).fetchone():
            return None
        row = db.execute(
            "SELECT r.summary,r.detail,m.sha,m.received FROM results r JOIN mp_facts m USING(gid) "
            "WHERE gid=?",
            (game_id,),
        ).fetchone()
        if not row:
            if available(db):
                row = db.execute(
                    "SELECT summary,detail,sha,received FROM mp_early WHERE gid=? "
                    "AND NOT EXISTS (SELECT 1 FROM results WHERE gid=?)",
                    (game_id, game_id),
                ).fetchone()
    if not row or calendar.instant(row[3]) > at:
        return None
    game_summary, data = json.loads(row[0]), results._decode_detail(row[1])
    if (
        not data
        or digest([game_summary, data]) != row[2]
        or any(game_summary[k] != game[k] for k in ("date", "home", "away"))
    ):
        return None
    players = [r | {"role": "SKATER"} for r in data["players"]]
    complete = all(
        game_summary.get(m) is not None
        and all(isinstance(p.get(m), int) for p in players)
        and [sum(p[m] for p in players if p["side"] == side) for side in results.SIDES]
        == game_summary[m]
        for m in ("shots", "goals")
    )
    return game_summary | dict(
        verified_at=row[3],
        keepers=data["goalies"],
        named=dict(
            teams=[game_summary["home"], game_summary["away"]],
            status="MONEYPUCK",
            players=players,
            complete_shot_and_goal_authors=complete,
        ),
    )


VERSION = "MONEYPUCK_ATTENDANCE_10_RESERVE_V2"
WEIGHTS = (4, 1, 1, 1, 1)
RECENCY = (8, 1, 1, 1, 1)
SKATERS = {"D", "C", "R", "L", "F", "RW", "LW"}


def participation(path, before):
    teams, latest = defaultdict(dict), {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for player_row in csv.DictReader(stream):
            if player_row["situation"] != "all" or float(player_row["icetime"]) <= 0:
                continue
            game_id, player_id = int(player_row["gameId"]), int(player_row["playerId"])
            ymd = player_row["gameDate"]
            day = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:]}"
            if day >= before or game_id // 10000 % 100 != 2 or player_id <= 0:
                continue
            team, pos = club(player_row["playerTeam"]), player_row["position"]
            if pos not in SKATERS:
                continue
            label = (day, game_id)
            group = teams[team].setdefault(label, {})
            if player_id in group:
                raise ValueError(f"Дублируется игрок {player_id} в матче {game_id}")
            group[player_id] = ("D" if pos == "D" else "F", player_row["name"])
            if player_id not in latest or label > latest[player_id][:2]:
                latest[player_id] = (day, game_id, team)
    return teams, latest


def pool(data, team, *, owners=None, depth=10, recency=WEIGHTS):
    teams, latest = data
    games = sorted(teams[team], reverse=True)[:depth]
    players, names, scores = {}, {}, Counter()
    for i, key in enumerate(games):
        for player_id, (role, name) in teams[team][key].items():
            if latest[player_id][2] != team or (owners and owners.get(player_id, team) != team):
                continue
            players.setdefault(str(player_id), role)
            names.setdefault(str(player_id), name)
            scores[str(player_id)] += recency[i] if i < len(recency) else 0
    return dict(players=players, names=names, games=games[:5], scores=dict(scores))


def _unit(row, field, seconds):
    size = {"pairing": 14, "line": 21}.get(row["position"])
    if size and row["situation"] == "5on5" and float(row[seconds]) >= 120:
        raw = row[field]
        if len(raw) != size or not raw.isdecimal():
            return None
        ids = frozenset(int(raw[i : i + 7]) for i in range(0, size, 7))
        if len(ids) == size // 7:
            return ids


def _lines(path, teams):
    units = defaultdict(set)
    needed = {
        (t, game_id)
        for t, history in teams.items()
        for _, game_id in sorted(history, reverse=True)[:5]
    }
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = club(row["playerTeam"]), int(row["gameId"])
            if key in needed and (unit := _unit(row, "lineId", "icetime")):
                units[key].add(unit)
    return units


def _daily(project, known, at, before, year, data, units):
    teams, last_appearance = data
    included = {g for history in teams.values() for _, g in history}
    refs = defaultdict(dict)
    for record in known["games"].values():
        game = record["game"]
        game_id, day = int(game["game_id"]), game["date"]
        if (
            game_id // 10000 != year * 100 + 2
            or game_id in included
            or day >= before
            or game["state"] not in {"FINAL", "OFF"}
        ):
            continue
        reference, raw = latest(project, f"daily/{game_id}/players", at)
        if not raw:
            continue
        # Используем только целый матч с обеими командами
        members = {game[s]: {} for s in ("home", "away")}
        pairs = defaultdict(set)
        seen = set()
        for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
            team = club(row["team"])
            if team not in members or int(row["gameId"]) != game_id:
                raise ValueError(f"Не совпадают участники матча {game_id}")
            if unit := _unit(row, "playerId", "OnIce_F_iceTime"):
                pairs[team].add(unit)
            pos = row["position"]
            if (
                pos not in SKATERS
                or row["situation"] != "all"
                or float(row["I_F_iceTime"]) <= 0
            ):
                continue
            player_id = int(row["playerId"])
            if player_id <= 0 or player_id in seen or not row["playerName"].strip():
                raise ValueError(f"Ошибочная строка {game_id}/{player_id}")
            seen.add(player_id)
            members[team][player_id] = ("D" if pos == "D" else "F", row["playerName"])
        if len(members) != 2 or any(
            not 12 <= len(players) <= 20 for players in members.values()
        ):
            continue
        for team, players in members.items():
            teams[team][day, game_id] = players
            units[team, game_id] = pairs[team]
            refs[team][str(game_id)] = reference["sha256"]
            for player_id in players:
                if player_id not in last_appearance or (day, game_id) > last_appearance[player_id][:2]:
                    last_appearance[player_id] = (day, game_id, team)
    return refs


def _directory(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {
            int(row["playerId"]): (
                club(row["team"]),
                "D" if row["position"] == "D" else "F",
                row["name"],
            )
            for row in csv.DictReader(stream)
            if row["position"] in SKATERS and row["team"] and row["name"]
        }


def _transfers(project, old, current, directory, latest, day):
    moves = {}
    previous = set()
    for team, row in old.items():
        key = row.get("inputs", {}).get("directory")
        if key and re.fullmatch(r"[a-f0-9]{64}", key):
            previous.add(key)
        for player_id, stamp in row.get("transfers", {}).items():
            if int(player_id) in current and current[int(player_id)][0] == team:
                moves[int(player_id)] = (team, stamp)
    # Изменившийся справочник учитываем до первого более свежего выхода на лёд
    if len(previous) == 1 and directory.stem not in previous:
        key = previous.pop()
        rel = f"objects/{key}.csv"
        if (project / "data/moneypuck" / rel).is_file():
            former = _directory(
                _reference(project, {"book": dict(file=rel, sha256=key)}, "book")
            )
            for player_id, (team, _, _) in current.items():
                if player_id not in former or former[player_id][0] != team:
                    moves[player_id] = (team, day)
    return {
        i: move
        for i, move in moves.items()
        if i not in latest or latest[i][0] < move[1]
    }


@lru_cache(maxsize=1)
def _prior(path, season):
    # Берём последнюю команду прошлого сезона только для кандидатов в резерв
    data, last = participation(path, f"{season}-09-01")
    return {i: (t, *data[t][d, g][i], d) for i, (d, g, t) in last.items()}


def _health(project, at):
    reference, raw = latest(project, "injuries", at, timedelta(hours=26))
    if not raw:
        return {}, None
    injuries(raw)
    players = {
        int(r["playerId"]): r
        for r in csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
        if r["position"] in SKATERS
    }
    return players, reference["sha256"]


def _add_member(players, names, scores, pid, role, name):
    players.setdefault(str(pid), role)
    names.setdefault(str(pid), name)
    scores.setdefault(str(pid), 0)


def _add_backup(players, owners, team, reserve, i, role, name, stamp, weight):
    if str(i) not in players and owners.get(i, team) == team:
        reserve.setdefault(
            str(i), dict(role=role, name=name, date=stamp, weight=weight)
        )


def _members(team, data, units, prior, book, moves, health, old, day):
    teams, latest = data
    owners = {i: row[2] for i, row in latest.items()}
    owners.update({i: move[0] for i, move in moves.items()})
    owners.update({i: club(r["teamCode"]) for i, r in health.items()})
    members = pool(data, team, owners=owners, recency=RECENCY)
    players, names, scores = (members[k] for k in ("players", "names", "scores"))
    games = members["games"]
    if len(games) < len(RECENCY):
        raise ValueError(f"Не хватает истории команды {team}")

    for i, (dest, _) in moves.items():
        if dest == team == owners[i]:
            _add_member(players, names, scores, i, *book[i][1:])
    injuries = {}
    for i, row in health.items():
        if owners[i] == team:
            _add_member(players, names, scores, i, "D" if row["position"] == "D" else "F", row["playerName"])
            injuries[str(i)] = [row["playerInjuryStatus"], row["dateOfReturn"].strip()]
    if len(players) < 18:
        raise ValueError(f"Не хватает игроков команды {team}")

    counts = Counter()
    for key in games:
        counts.update(
            u for u in units.get((team, key[1]), ()) if u <= teams[team][key].keys()
        )
    last_units = units.get((team, games[0][1]), ())
    linked = sorted(
        {str(i) for u in last_units if counts[u] >= 2 for i in u if str(i) in players}
    )
    reserve = {}

    backup = partial(_add_backup, players, owners, team, reserve)

    for i, (stamp, game_id, t) in latest.items():
        if t == team:
            backup(i, *teams[t][stamp, game_id][i], stamp, 0.5)
    for i, (t, role, name, stamp) in prior.items():
        if t == team and book.get(i, (team,))[0] == team:
            backup(i, role, name, stamp, 0.1)
    # После возвращения игрока повышаем его вес до следующего выхода
    # или новой травмы
    returns = {}
    if health:
        returned = set(old.get("injuries", {})) - set(injuries)
        active_names = {r["playerName"] for r in health.values()}
        for player_id, signal in old.get("returns", {}).items():
            if 0 <= (date.fromisoformat(day) - date.fromisoformat(signal)).days < 7:
                returns[player_id] = signal
        for player_id in returned:
            if old.get("names", {}).get(player_id) not in active_names:
                returns.setdefault(player_id, day)
        for player_id, stamp in list(returns.items()):
            i = int(player_id)
            if (
                i in health
                or owners.get(i, team) != team
                or latest.get(i, ("",))[0] >= stamp
                or (i not in latest and book.get(i, (team,))[0] != team)
            ):
                del returns[player_id]
                continue
            if (
                player_id not in players
                and player_id not in reserve
                and player_id in old.get("players", {})
            ):
                backup(i, old["players"][player_id], old["names"][player_id], None, 0.75)
            if (
                player_id not in players
                and player_id not in reserve
                and player_id in old.get("reserve", {})
            ):
                original = old["reserve"][player_id]
                backup(
                    i, original["role"], original["name"], original.get("date"), 0.75
                )
            if player_id in reserve:
                reserve[player_id]["weight"] = 0.75
    return members | dict(
        injuries=injuries,
        club=team,
        policy=VERSION,
        linked=linked,
        units_available=bool(last_units),
        reserve=reserve,
        returns=returns,
        transfers={str(i): stamp for i, (t, stamp) in moves.items() if t == team},
    )


def refresh_rosters(project, known, at):
    local = at.astimezone(calendar.LEAGUE_ZONE).date()
    year, day = calendar.season_for(local), local.isoformat()
    seasons = read_json(project / "data/moneypuck/current.json")["seasons"]
    info = seasons[str(year)]
    if (
        not calendar.instant(info["checked_at"])
        or calendar.instant(info["checked_at"]) > at
    ):
        raise ValueError("Недоступный предматчевый срез")
    files = info["files"]
    skaters = _reference(project, files, f"by_game/Skaters_{year}.csv")
    directory = _reference(project, files, "allPlayersLookup.csv")
    lines = _reference(project, files, f"by_game/Lines_{year}.csv")
    data = participation(skaters, day)
    units = _lines(lines, data[0])
    daily = _daily(project, known, at, day, year, data, units)
    book = _directory(directory)
    prior, previous = {}, None
    archived = seasons.get(str(year - 1))
    key = f"by_game/Skaters_{year-1}.csv"
    if (
        archived
        and key in archived["files"]
        and calendar.instant(archived["checked_at"]) <= at
    ):
        older = _reference(project, archived["files"], key)
        previous = older.stem
        prior = _prior(older, year)
    injuries, injury_ref = _health(project, at)
    teams = {
        row["game"][side]
        for row in known["games"].values()
        if calendar.classify(row["game"], at) == "ELIGIBLE"
        and row["game"]["game_type"] == 2
        and row["game"]["team_resolution"] == "known"
        for side in ("home", "away")
    }
    if not teams:
        return {}
    folder = project / STORE
    path = folder / "rosters.json"
    output = {}
    seen = set()
    with state_lock(folder):
        old = read_json(path) if path.is_file() else {}
        moves = _transfers(project, old, book, directory, data[1], day)
        stamp = at.isoformat()
        if any(
            (calendar.instant(r.get("checked_at")) or at) > at for r in old.values()
        ):
            raise ValueError("Получен устаревший срез составов")
        for team in sorted(teams):
            prev = old.get(team, {})
            body = _members(
                team,
                data,
                units,
                prior,
                book,
                moves,
                injuries,
                prev if prev.get("policy") == VERSION else {},
                day,
            )
            ids = body["players"].keys() | body["reserve"].keys()
            if seen & ids:
                raise ValueError(f"Двойная заявка игрока в {team}")
            seen.update(ids)
            key = digest(body)
            output[team] = dict(
                **body,
                players_sha256=key,
                raw_sha256=key,
                uri="MoneyPuck/by_game",
                known_at=(
                    prev["known_at"] if prev.get("players_sha256") == key else stamp
                ),
                checked_at=stamp,
                inputs=dict(
                    skaters=skaters.stem,
                    directory=directory.stem,
                    lines=lines.stem,
                    daily=daily.get(team, {}),
                    previous=previous,
                    injuries=injury_ref,
                ),
            )
        atomic_write(path, json_bytes(output))
    return output


def include_reserve(bundle, rosters, teams):
    # Отделяем список для расчёта от полного перечня карточек выпуска
    sides = dict(zip(("HOME", "AWAY"), teams, strict=True))
    groups = {s: rosters[t]["reserve"] for s, t in sides.items()}
    if not any(groups.values()):
        return bundle
    expected = bundle["expected_roster"]
    core = expected["players"]
    players = {s: sorted(core[s] + list(map(int, groups[s]))) for s in sides}
    if set(players["HOME"]) & set(players["AWAY"]) or any(
        len(v) != len(set(v)) for v in players.values()
    ):
        raise ValueError("Дублирование игрока в составе")
    return bundle | dict(
        main_roster=core,
        reserve=groups,
        expected_roster=expected | dict(players=players, version=digest(players)),
    )


def weights(roster, day):
    if roster.get("policy") != VERSION or roster.get("inputs", {}).get("active"):
        raise ValueError("Не подтверждён источник состава")
    if len(roster["games"]) != len(WEIGHTS) or any(
        t[0] >= day for t in roster["games"]
    ):
        raise ValueError("В составе есть сведения после даты среза")
    result = {}
    for player_id, value in roster["scores"].items():
        status, expected = roster.get("injuries", {}).get(player_id, ("", ""))
        reduction = 1.0
        if expected and expected > day:
            if status in ("IR", "IR-NR", "IR-LT", "O"):
                reduction = 0.5
            elif status in ("DD", "DTD"):
                reduction = 0.8
        if "linked" in roster:
            frequency = value / sum(RECENCY)
            if roster["units_available"]:
                score = 0.5 + 0.45 * frequency + 0.05 * (player_id in roster["linked"])
            else:
                score = 0.5 + 0.5 * frequency
        else:
            score = 0.5 + value / (2 * sum(WEIGHTS))
        if "linked" in roster and (
            player_id in roster.get("returns", {}) or (expected and expected == day)
        ):
            score = max(score, 0.75)
        result[int(player_id)] = score * reduction
    return result


def apply(docs, direct, scales):
    # Согласуем вероятность участия и вероятность хотя бы одного броска.
    # Вероятности исходов матча сохраняем
    for side, data in enumerate(docs["flex"]["sides"]):
        for p in data["named"]:
            if p[3] is not None:
                p[3] *= scales[side][p[0]]
    for (side, player_id), values in zip(direct["keys"], direct["classes"], strict=True):
        k = scales[side][player_id]
        if k != 1.0:
            values[0] = 1 - (1 - values[0]) * k
            for j in range(1, len(values)):
                values[j] *= k


SIDES = ("HOME", "AWAY")
SHARE = 0.25


def slot_times(card):
    values = []
    for side in card.base_draw[2]:
        longest = side.anonymous.max(axis=1)
        if np.any((longest == 0) & (side.shots[:, -4] > 0)):
            raise ValueError("Бросок без времени на льду")
        if np.any((side.time > 0).sum(axis=1) + (longest > 0) > 18):
            raise ValueError("Слишком много участников")
        values.append(np.bincount(longest, minlength=3601) / len(longest))
    return values


def split_law(values, share):
    p = np.asarray(values, dtype=float) * share
    p[0] += 1 - share
    return p


def events(row, k, share):
    original = row[k]
    tail = original["tail_mass_upper"]
    if tail is None and original.get("scenarios"):
        tail = 0.0
    return pmf(
        split_law(original["probabilities"], share),
        unit=original["units"],
        tail=share * tail,
        trials=original.get("scenarios"),
        moment_bound=original["tail_first_moment_upper"],
    )


def fractions(group, share):
    if not 0 <= share <= 1:
        raise ValueError("Недопустимая доля резерва")
    positive = {int(k): r["weight"] for k, r in group.items()}
    if not all(math.isfinite(v) and v > 0 for v in positive.values()):
        raise ValueError("Недопустимый вес игрока")
    mass = math.fsum(positive.values())
    return {i: share * positive[i] / mass for i in sorted(positive)}


def _reserve_clock(values, condition):
    return pmf(
        values,
        unit="REGULATION_SECONDS",
        condition=condition,
        maximum=3600,
        trials=BUDGET,
    )


def reserve_row(base, i, actor, weight, histogram):
    mass = float(histogram[1:].sum())
    if not mass:
        raise ValueError("Для запасного не осталось времени на льду")
    prob = mass * weight
    conditional = histogram.copy()
    conditional[0] = 0
    conditional /= mass
    unconditional = split_law(histogram, weight)

    shots = events(base, "shots", weight)
    goals = events(base, "goals", weight)
    if 1 - shots["probabilities"][0] > prob + 1e-8:
        raise ValueError("Вероятность броска превышает вероятность выхода")
    return dict(
        player_id=i,
        club=base["club"],
        name=actor["name"],
        side=base["side"],
        role=actor["role"],
        prior_club=[base["club"]],
        prior_club_date=actor.get("date"),
        role_source="MONEYPUCK_RESERVE",
        residual_category=None,
        shots=shots,
        goals=goals,
        participation=dict(
            probability=prob,
            condition="T>0",
            accuracy="SCENARIO_ESTIMATE",
            fact_calibration="NOT_EVALUATED",
            scenarios=BUDGET,
        ),
        time=dict(
            status="OK_APPROXIMATE",
            unit="REGULATION_SECONDS",
            condition="T>0",
            participation=prob,
            unconditional=_reserve_clock(unconditional, "UNCONDITIONAL"),
            conditional=_reserve_clock(conditional, "T>0"),
        ),
    )


# Передаём самое длинное незанятое время одному запасному в каждом сценарии
def transfer_sample(sample, side, coords, probabilities, seed):
    values = sample["sides"][side]
    before = sample["coordinate_keys"][side]
    names = coords + before[-4:]
    sample["coordinate_keys"][side] = names
    indexes = [names.index(i) for i in before[:-4]]
    rng = np.random.default_rng(seed)
    cdf = np.cumsum(list(probabilities.values()))
    reserve = list(probabilities)
    for scenario_index in range(sample["scenarios"]):
        for key in ("time", "goals", "shots"):
            initial = values[key][scenario_index]
            expanded = [0] * len(coords)
            for i, j in enumerate(indexes):
                expanded[j] = initial[i]
            if key != "time":
                expanded.extend(initial[-4:])
            values[key][scenario_index] = expanded
        pick = int(np.searchsorted(cdf, rng.random(), side="right"))
        anon = values["anonymous"][scenario_index]
        if pick == len(reserve) or not any(anon):
            continue
        pos = coords.index(reserve[pick])
        j = anon.index(max(anon))
        values["time"][scenario_index][pos], anon[j] = anon[j], 0
        for key in ("goals", "shots"):
            row = values[key][scenario_index]
            row[pos], row[-4] = row[-4], 0


# Сохраняем данные основных игроков и командные распределения без округления
def extend(result, expected, groups, histograms, share, game_id):
    if set(groups) != set(SIDES) or set(expected["players"]["HOME"]) & set(
        expected["players"]["AWAY"]
    ):
        raise ValueError("Несовместимые составы")
    extra = []
    sample = deepcopy(result["scenario_check"])
    for side_index, side in enumerate(SIDES):
        actors = groups[side]
        names = expected["players"][side]
        if any(
            not a.get("name") or a.get("role") not in {"F", "D"}
            for a in actors.values()
        ):
            raise ValueError("Недостаточно данных резервного игрока")
        weights = fractions(actors, share)
        initial = set(result["expected_roster"]["players"][side])
        if initial.intersection(weights) or sorted(initial | weights.keys()) != names:
            raise ValueError("Нарушена принадлежность к основному составу или резерву")
        others = []
        for player_row in result["players"]:
            if player_row["side"] != side:
                continue
            if player_row["player_id"] is not None:
                extra.append(player_row)
            else:
                others.append(player_row)
        (base,) = [player_row for player_row in others if player_row["residual_category"] == "OTHER_SKATERS"]
        for i, k in weights.items():
            extra.append(reserve_row(base, i, actors[str(i)], k, histograms[side_index]))
        for player_row in others:
            if player_row is base and weights:
                player_row = player_row | {k: events(player_row, k, 1 - share) for k in ("shots", "goals")}
            extra.append(player_row)
        transfer_sample(sample, side_index, names, weights, [game_id, side_index, 20261219])
    calc = result["calculation"] | dict(
        roster_sha256=digest(expected["players"]), scenario_sha256=digest(sample)
    )
    return result | dict(
        players=extra, scenario_check=sample, expected_roster=expected, calculation=calc
    )
