from services.moneypuck import training_fact
import json
import logging
import sqlite3
from contextlib import closing
from html import escape

from ice_engine.sources.moneypuck import SyncError
from services import HISTORICAL_DIRECTORY, results
from services.fixtures import BLOCKED
from services.fixtures import FINAL
from services.fixtures import instant
from services.fixtures import now_utc
from services.results import EDA, money_snapshot

from .calendar import current_schedule, local_snapshot_signature
from .calendar import history_date


def _window_values(field, units, cutoff, row, entity):
    if not isinstance(row, dict) or row.get("entity", entity) != entity:
        return {}
    if field and (row.get("metric", field) != field or
                  row.get("unit", units) != units or row.get("condition", "0") != "0"):
        return {}
    reference = row.get("reference") or {}
    reference = reference.get("window", reference) or {}
    if cutoff and reference.get("cutoff", cutoff) != cutoff:
        return {}
    ids, counts = reference.get("game_ids") or [], reference.get("values") or []
    if len(ids) != len(counts) or not all(type(game_id) is int for game_id in ids):
        return {}
    if len(set(ids)) != len(ids):
        return {}
    return dict(zip(ids, counts))


def _windows(metric, home, away, *, field=None, cutoff=None):
    units = "SOG" if field == "shots" else "goals"
    totals = _window_values(field, units, cutoff, metric.get("match", {}), "match")
    clubs = {}
    sides = {"HOME": home, "AWAY": away}
    for side, row in zip(sides, metric.get("teams") or []):
        if isinstance(row, dict) and row.get("side", side) in sides:
            club = sides[row.get("side", side)]
            clubs[club] = _window_values(field, units, cutoff, row, "team") if club not in clubs else {}
    return totals, clubs


def _count(value):
    return type(value) in (int, float) and value >= 0 and value % 1 == 0


def _counts(pair):
    if isinstance(pair, (list, tuple)) and len(pair) == 2 and all(map(_count, pair)):
        return int(pair[0]), int(pair[1])
    return None


def _window_pair(game, totals, clubs, fallback=None):
    game_id = game["game_id"]
    total = totals.get(game_id)
    home, away = (clubs.get(game[side], {}).get(game_id) for side in ("home", "away"))
    if any(v is not None and not _count(v) for v in (total, home, away)):
        return None
    if total is not None:
        if home is None and away is not None:
            home = total - away
        elif away is None and home is not None:
            away = total - home
    if home is None or away is None:
        if not _counts(fallback) or any(v is not None and v != x for v,x in zip((home,away),fallback)):
            return None
        home,away = fallback
    if total is not None and home + away != total:
        return None
    return _counts((home, away))


def _local_pair(project, game, at):
    fact = training_fact(project, game, at) if at else None
    if fact:
        return _counts(fact.get("goals")), _counts(fact.get("shots"))
    goals = None
    if at is None:
        try:
            _, row = money_snapshot(project, game)
            return _counts(row.get("goals")), _counts(row.get("shots"))
        except (OSError, KeyError, ValueError, TypeError, SyncError):
            return goals, None
    return goals, None


def _known_total(at, totals, current, game, gid,g):
    if not at:
        return True
    start = instant(g.get("actual_start_time_utc") or g.get("start_time_utc"))
    if start and start>=at:
        return False
    seen = instant(g.get("fact_seen"))
    if gid in totals or seen:
        return gid in totals or seen <= at
    return gid not in current and g["season"]<game["season"] and g["date"]<at.date().isoformat()


def groups(project, game, block, *, display_at=None):
    home, away = game["home"], game["away"]
    cutoff = min(game["date"], block.get("cutoff") or game["date"])
    at = instant(block.get("as_of"))
    if block.get("as_of") is not None and at is None:
        return [[], [], []]
    totals, clubs = _windows(block.get("goals") or {}, home, away, field="goals", cutoff=cutoff)
    shot_windows = _windows(block.get("shots") or {}, home, away, field="shots", cutoff=cutoff)
    games = {}
    path = project / "data/database/calendar.sqlite"
    if path.exists():
        with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)) as db:
            sql = """SELECT gid,identity FROM games WHERE game_type=2 AND day<?
                     AND (phase='finished' OR source_status='FINISHED') AND ({})
                     ORDER BY day DESC,gid DESC LIMIT 20"""
            for clause,args in [("home=? OR away=?",(club,club)) for club in (home,away)] + [
                    ("(home=? AND away=?) OR (home=? AND away=?)",(home,away,away,home))]:
                for game_id, raw in db.execute(sql.format(clause),(cutoff,*args)):
                    games[game_id] = json.loads(raw) | {"state":"OFF"}
    current,_ = current_schedule(project,local_snapshot_signature(project)[0])
    games.update(current)

    rows = [meeting for game_id,meeting in games.items() if game_id==meeting.get("game_id") and game_id!=game["game_id"] and meeting["date"]<cutoff
            and meeting.get("game_type")==2 and meeting["state"] in FINAL and meeting.get("schedule_state") not in BLOCKED
            and {home,away}.intersection((meeting["home"],meeting["away"])) and _known_total(at, totals, current, game, game_id,meeting)]
    rows.sort(key=lambda g:(g.get("actual_start_time_utc") or g.get("start_time_utc") or g["date"],g["game_id"]),reverse=True)
    lists = [[meeting for meeting in rows if pair <= {meeting["home"],meeting["away"]}][:5] for pair in ({home,away},{home},{away})]
    selected = {meeting["game_id"]:meeting for group in lists for meeting in group}
    # В истории обновляем результаты, сохраняя исходные признаки прогноза
    published = results.meetings(project, selected) if display_at or not at else {}
    archived = {}
    ledger = project / EDA

    stamp = ledger.stat() if ledger.is_file() else None
    local_at = max(stamp.st_mtime, getattr(stamp,"st_birthtime",stamp.st_ctime)) if stamp else None
    archived_before = (local_at is not None and at and local_at <= at.timestamp()
                       and not ledger.with_name(ledger.name+"-wal").exists())
    archive_ids = [game_id for game_id,meeting in selected.items() if game_id not in published and (
                   not at or archived_before and game_id not in current and meeting["season"]<game["season"])]
    if archive_ids and ledger.exists():
        with closing(sqlite3.connect(ledger.resolve().as_uri()+"?mode=ro",uri=True)) as db:
            sql = """SELECT g.game_id,g.game_date,g.home,g.away,h.goals_60,a.goals_60,h.sog_60,a.sog_60 FROM games g
              JOIN team_games h ON g.game_id=h.game_id AND h.side='HOME' AND h.team=g.home AND h.opponent=g.away
              JOIN team_games a ON g.game_id=a.game_id AND a.side='AWAY' AND a.team=g.away AND a.opponent=g.home
              WHERE g.eligible_team=1 AND g.game_id IN (""" + ",".join("?"*len(archive_ids)) + ")"
            for game_id,day,h,a,x,y,sx,sy in db.execute(sql,tuple(archive_ids)):
                meeting = selected[game_id]
                if (day,h,a)==(meeting["date"],meeting["home"],meeting["away"]):
                    archived[game_id] = _counts((x,y)), _counts((sx,sy))
    for game_id,meeting in selected.items():
        if game_id in published:
            result = published[game_id]
            selected[game_id] = {**meeting, "reg": "–".join(map(str, result["goals"])), "shots_60": _counts(result["shots"])}
            continue
        archive_score, archive_shots = archived.get(game_id, (None, None))
        score = _window_pair(meeting, totals, clubs, archive_score)
        shots = _window_pair(meeting, *shot_windows, archive_shots)

        if game_id in current and (shots is None or score is None and meeting.get("last_period_type")):
            local_score, local_shots = _local_pair(project, meeting, at)
            if shots is None:
                shots = _window_pair(meeting, *shot_windows, local_shots)
            if score is None:
                score = _window_pair(meeting, totals, clubs, local_score)
        if score is None and meeting.get("last_period_type")=="REG" and not at:
            score = _window_pair(meeting, totals, clubs, meeting.get("final_score"))

        updated_shots = False
        if (shots is None and score is not None and game_id in current and at and display_at
                and at < display_at and meeting.get("last_period_type") in {"REG", "OT", "SO"}):
            recent_score, recent_shots = _local_pair(project, meeting, display_at)
            if recent_score == score:
                shots = _window_pair(meeting, *shot_windows, recent_shots)
                updated_shots = shots is not None
        if score is None:
            logging.getLogger(__name__).debug(
                "Regulation goals excluded game=%s as_of=%s reason=%s", game_id, at,
                "WINDOW_CONFLICT" if game_id in totals or any(game_id in v for v in clubs.values())
                else "NO_VERIFIED_PAIR_AT_CUTOFF")
        selected[game_id] = {**meeting, "reg": "–".join(map(str, score)) if score else "—", "shots_60": shots}
        if updated_shots:
            selected[game_id]["updated_shots"] = True
    return [[selected[meeting["game_id"]] for meeting in group] for group in lists]


def markup(project, game, block, names, zone):
    try:
        sections = groups(project,game,block,display_at=now_utc())
    except (sqlite3.Error,OSError,ValueError,TypeError,KeyError):
        sections = [[],[],[]]
    out = ['<section class="ice-recent"><strong>Последние матчи · За 60 минут</strong>']
    for i,(name,rows) in enumerate(zip(("Очные встречи",*names),sections)):
        out.append(f'<input type="radio" name="meet" id="meet{i}" {"checked" if not i else ""}><label for="meet{i}">{escape(name)}</label>')
        out.append('<div><strong>'+escape(name)+'</strong>')
        for meeting in rows:
            day = history_date(meeting, zone)
            label = day["date_label"] if i else day["date_label"].removesuffix(" · дата лиги")
            home_shots, away_shots = meeting["shots_60"] or ("—", "—")
            hint = ""
            if meeting.get("updated_shots"):
                hint = ' title="За 60 минут по обновлённому протоколу НХЛ"'
            elif meeting["shots_60"] is None:
                hint = ' title="Нет данных о бросках за три периода"'
            out.append(f'<a target="_blank" rel="noopener" href="/match?game_id={int(meeting["game_id"])}">'
                       f'<time datetime="{day["local_day"]}">{escape(label)}</time><b>{escape(meeting["home"])}</b>'
                       f'<span class="ice-recent-score">{escape(meeting["reg"])}</span><b>{escape(meeting["away"])}</b>'
                       '<span aria-hidden="true">↗</span><span class="ice-sr-only">Откроется в новой вкладке</span>'
                       f'<span class="ice-recent-label"{hint}>Броски в створ</span>'
                       f'<span class="ice-recent-sog">{home_shots}</span>'
                       f'<span class="ice-recent-sog">{away_shots}</span></a>')
        out.append('</div>')
    return "".join(out)+'</section>'
