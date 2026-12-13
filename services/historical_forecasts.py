import csv
import gzip
import json
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from dataclasses import dataclass
from datetime import timedelta
from functools import lru_cache, partial
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
from zoneinfo import ZoneInfo

from ice_engine.baselines import parent
from ice_engine.core.files import (
    atomic_write,
    csv_bytes,
    digest,
    file_hash,
    json_bytes,
    read_json,
    state_lock,
)
from ice_engine.core.state import TABLES
from ice_engine.forecast.counts.shape import fit_issue
from ice_engine.forecast.direct.model import Predictor
from ice_engine.forecast.runtime import registry
from ice_engine.forecast.runtime.cli import installed_runtime
from ice_engine.individual.storage import read_game
from ice_engine.ratings import match_forecast
from ice_engine.recovery.store import reader as bank_reader
from ice_engine.sources.teams import FINAL
from ice_engine.team.partitions import documents

from app.backend import database
from app.backend.assembly import archive_rows

from . import HISTORICAL_DIRECTORY as DIRECTORY
from .direct_training import accepted_sources, prepare_direct
from .fixtures import DIRECTORY as CALENDAR_DIRECTORY
from .fixtures import IDENTITY, LEAGUE_ZONE, classify, instant, now_utc, revision, season_for
from .fixtures import load as past_schedule
from .forecast_job import compute
from .model_registry import checked_input as checked
from .pregame import (
    APPROVED,
    HISTORY,
    SCHEMA,
    InputError,
    _accepted_index,
    _numerical_template,
    bank,
    calculation_task,
    inspect_direct,
    matches_direct,
    raw_history,
    register_recipe,
    stored,
)
from .releases import SCOPE, Reader, _database, load_index, validate_detail
from .releases import reconstructed as reconstructed
from .releases import reconstructed_receipt as reconstructed_receipt

CLOSED_PHASES = ("future", "outside", "conflict", "excluded")
EARLY_RATES = dict(file=f"{TABLES}/personal_goal_allocation/objects/e937ccdbd712441d9e1f34ef5c83b5a9.sqlite",
                   sha256="5ab9d84ed3c783425e10953cafcf2b1d8d52a1d9fa367d57c37c85c9bfb9a623")


@lru_cache(maxsize=3)
def _confirmed_history(project):
    root = project / parent.PARENT_PATH
    key = "evidence/match_selection.csv.gz"
    if file_hash(root / "manifest.json") != parent.PARENT_MANIFEST:
        raise InputError("NHL_HISTORICAL_SELECTION_MANIFEST_CHANGED", str(root))
    expected = read_json(root / "manifest.json")["output_sha256"][key]
    if file_hash(root / key) != expected:
        raise InputError("NHL_HISTORICAL_SELECTION_TABLE_CHANGED", key)
    result = {}
    with gzip.open(root / key, "rt", encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            if r["game_type"] == "2" and r["history"] == "1" and r["game_date"] and r["home"] and r["away"]:
                result[int(r["game_id"])] = (r["game_date"], r["home"], r["away"], r["duration"])
    return result


def inventory(project, calendar, at=None):
    """Для оценки покрытия объединяем локальные, официальные
    и архивные идентификаторы матчей."""

    at = at or now_utc()
    project = Path(project).resolve()
    snapshot = Reader(project, calendar=calendar, at=at)
    history = _past(snapshot, at)
    reviewed = _confirmed_history(project)
    accepted = _accepted_index(project)
    before_personal = _personal(accepted, project)
    prospective = load_index(project)["games"]
    current = season_for(at.astimezone(LEAGUE_ZONE).date())
    old_season = past_schedule(project, current)["games"]
    archived_official = {game_id: row for p in (project / CALENDAR_DIRECTORY).glob("*.json")
                         if p.stem.isdigit() and int(p.stem) < current for game_id, row in read_json(p)["games"].items()}
    official = archived_official | old_season | calendar["games"]
    today = at.astimezone(LEAGUE_ZONE).date().isoformat()
    for key, row in accepted["calendar"].items():
        h, a = row["teams"]
        history.setdefault(int(key), dict(game_id=int(key), season=row["season"], type=2,
                                          date=row["date"], home=h, away=a))
    for key, row in official.items():
        game = row["game"]
        history.setdefault(int(key), {k: game[k] for k in ("game_id", "season", "date", "home", "away")}
                           | {"type": game["game_type"]})
    for key, row in prospective.items():
        if int(key) not in history and (revs := list(row.get("revisions", {}).values())):
            fixture = revs[-1]["identity"]
            identity = {k: fixture.get(k) for k in ("game_id", "season", "date", "home", "away")}
            history[int(key)] = identity | {"type": fixture["game_type"]}
    work = project / DIRECTORY
    changed = 0
    with state_lock(work, wait=False), closing(_database(project, writable=True)) as db, db:
        retained = {game_id: json.loads(value) for game_id, value in db.execute(
            "SELECT gid,identity FROM games WHERE input_file IS NOT NULL OR latest_release IS NOT NULL")}
        for game_id, source in sorted(history.items()):
            key = str(game_id)
            game = official.get(key, {}).get("game")
            model = accepted["calendar"].get(key)
            identity = {k: source.get(k) for k in ("game_id", "date", "season", "home", "away")}
            identity["game_type"] = source["type"]
            phoenix = {side for side in ("home", "away") if game and game["season"] <= 2013
                       and identity[side] == "ARI" and game[side] == "PHX"
                       and game.get(f"{side}_identity", {}).get("team_id") == 27}
            conflicts = bool(game and any(identity[k] not in (None, game.get(k)) for k in (
                "home", "away", "season", "game_type") if k not in phoenix))
            if game:
                identity = {k: game.get(k) for k in IDENTITY}
            confirmed = reviewed.get(game_id)
            locally_verified = confirmed and confirmed[:3] == (identity["date"], identity["home"], identity["away"])
            status = (classify(game, at) if game else "ACCEPTED_DATED_MATCH_SELECTION" if locally_verified
                      else "LOCAL_HISTORICAL_ID")
            finished = (game and game.get("state") in FINAL) or (not game and (source.get("published_result")
                        or locally_verified or model and model["date"] < today))
            phase = ("outside" if identity["game_type"] != 2 else "conflict" if conflicts else
                     "finished" if finished else "future" if status == "ELIGIBLE" else
                     "excluded" if status in {"CNCL", "CANCELLED", "PPD", "TBD", "SUSP"} else "historical_status_unproven")
            original = retained.get(game_id)
            if original and phase not in CLOSED_PHASES and all(original[k] == identity[k] for k in (
                "date", "home", "away", "season", "game_type"
            )):
                # Другой источник может подтвердить итог и уточнить время
                # начала в UTC. Для прошлых расчётов сохраняем местную дату
                identity = original
            available_versions = list(registry.available(model)) if model else []
            archived = before_personal.get(game_id)
            archived_sha = accepted["banks"][archived]["sha256"] if archived else None
            issued = prospective.get(key, {})
            actual_detail = any(issued.get("jobs", {}).get(k, {}).get("kind") == "detail" for k in issued.get("published", []))
            if actual_detail:
                selection = snapshot.resolve_release(game_id, read_detail=False)
                actual_detail = (selection.get("context", {}).get("origin") == "LIVE_PREMATCH"
                                 and selection["context"]["players"])
            if any(issued.get("jobs", {}).get(k, {}).get("kind") == "outcome" for k in issued.get("published", [])):
                available_versions.append("PREGAME_OUTCOME")
            date = identity.get("date")
            if phase == "outside":
                queue, reason = "outside", "OUTSIDE_REGULAR_CHAMPIONSHIP"
            elif phase in ("excluded", "conflict"):
                queue, reason = "blocked", "SOURCE_COORDINATE_CONFLICT" if conflicts else status
            elif phase == "future":
                queue, reason = "future_worker", None
            elif archived:
                queue, reason = "archived", None
            elif actual_detail:
                queue, reason = "prospective", None
            elif not date or not identity["home"] or not identity["away"]:
                queue, reason = "blocked", "HISTORICAL_CANONICAL_DATE_OR_TEAMS_UNKNOWN"
            elif identity["season"] <= 2008:
                queue, reason = "missing_inputs", f"NO_ADMITTED_PREVIOUS_SEASON_CLOCK_FEATURES/{identity['season']-1}"
            elif model and "ANCHOR" in available_versions and not model["fallback"] and 2020 <= model["season"] <= 2022:
                queue, reason = "pending", None
            elif phase == "historical_status_unproven" and (date >= today or game):
                queue, reason = "blocked", "WAITING_FOR_CONFIRMED_COMPLETION"
            elif identity["season"] == current:
                queue, reason = "pending", "CURRENT_SEASON_DATED_RECIPE"
            else:
                queue, reason = "missing_inputs", f"DIRECT_V2_PREVIOUS_SEASON_SEQUENTIAL_FEATURES/{identity['season']-1}"
            first = (issued.get("first_seen") or official.get(key, {}).get("first_seen") or at.isoformat())
            source_status = "OFFICIAL_PHOENIX_TEAM_ID_27" if phoenix and not conflicts else status
            params = (game_id, identity["season"], identity["game_type"], date, phase, identity["home"], identity["away"],
                      json_bytes(identity).decode(), source_status, archived, archived_sha, json.dumps(available_versions), int(actual_detail),
                      first, queue, reason)
            changed += db.execute("""INSERT INTO games
                (gid,season,game_type,day,phase,home,away,identity,source_status,archived_part,archived_sha,partial_models,
                 real_detail,obligation,state,reason,attempts) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0)
                ON CONFLICT(gid) DO UPDATE SET day=excluded.day, phase=excluded.phase,
                  home=excluded.home, away=excluded.away, identity=excluded.identity, source_status=excluded.source_status,
                  archived_part=excluded.archived_part,archived_sha=excluded.archived_sha,partial_models=excluded.partial_models,
                  real_detail=excluded.real_detail,
                  input_file=CASE WHEN games.identity=excluded.identity THEN games.input_file END,
                  input_sha=CASE WHEN games.identity=excluded.identity THEN games.input_sha END,
                  latest_release=CASE WHEN games.identity=excluded.identity THEN games.latest_release END,
                  next_attempt=CASE WHEN games.identity=excluded.identity THEN games.next_attempt END,
                  state=CASE WHEN games.latest_release IS NOT NULL AND games.identity=excluded.identity THEN 'complete'
                    WHEN games.input_file IS NOT NULL AND games.identity=excluded.identity THEN games.state
                    WHEN games.state IN ('running','retry') AND games.identity=excluded.identity AND excluded.state='pending' THEN games.state
                    ELSE excluded.state END, reason=CASE WHEN games.input_file IS NOT NULL
                    AND games.identity=excluded.identity THEN games.reason ELSE excluded.reason END""", params).rowcount
    return {"games": changed, "archived_personal": len(before_personal), "official_current_ids": len(old_season)}


def _early_package(project, row, frozen, readers, reported_at, fits=None):
    game_id = row["gid"]
    game = frozen["calendar"][str(game_id)]
    task = registry.prepared_task(frozen, game, readers, personal=False)
    if game["fallback"] or not task.get("support") or "training" not in task["recipe"]:
        raise InputError("EARLY_ARCHIVED_RECIPE_UNAVAILABLE", str(game_id))
    checked_path = readers.address(EARLY_RATES)[0]
    with closing(bank_reader(checked_path)) as db:
        previous = read_game(db, "rates", game_id)
    if not previous or not previous.get("latest_fact") or previous["latest_fact"] >= row["day"]:
        raise InputError("EARLY_DATED_CONVERSION_UNAVAILABLE", str(game_id))
    ix = previous["taus"].index(150)
    rates = previous | {"taus": [150], "sides": [
        side | {"players": [p | {"personal": [p["personal"][ix]]} for p in side["players"]]}
        for side in previous["sides"]]}
    address = bank(project, "rates", [(row["day"], game_id, rates)])
    task = {k: v for k, v in task.items() if k != "proof"}
    task["rates"] = address
    task["allow"] = task["allow"] | {address["file"]: address | {"tables": ["rates"]}}
    task["proof"] = digest(task)
    ids = {s: [r["player"] for r in p["players"]] for s, p in zip(("HOME", "AWAY"), rates["sides"], strict=True)}
    with closing(bank_reader(readers.address(task["recipe"]["direct"])[0])) as db:
        direct = read_game(db, "direct", game_id)
    if not direct or direct["season"] != row["season"] or (game["date"], game["teams"]) != (
        row["day"], [row["home"], row["away"]]
    ):
        raise InputError("HISTORICAL_RECIPE_DATE_OR_COORDINATES_CHANGED", str(game_id))
    fit_refs = fits if fits is not None else accepted_sources(project)["direct_fit_manifest"]
    annual = fit_refs[f"{row['season']}/DIRECT_V2"]
    fit_path, _ = readers.address(annual)
    if direct["version"] != annual["sha256"] or not matches_direct(inspect_direct(fit_path, annual["sha256"]), row["season"]):
        raise InputError("HISTORICAL_ARCHIVE_DIRECT_FIT_NOT_ADMITTED", str(game_id))
    training = task["recipe"]["training"]
    issued, clock_fit = fit_issue({"training": readers.address(training)[0]}, row["day"], game_id)
    if (any(len(side) < 2 or len(side) != len(set(side)) for side in ids.values())
            or list(ids.values()) != [side["keys"] for side in issued["sides"]]
            or [side["team"] for side in issued["sides"]] != game["teams"]):
        raise InputError("HISTORICAL_ARCHIVE_ROSTER_NOT_ADMITTED", str(game_id))
    bundle = dict(mode=HISTORY, schema=SCHEMA, fixture=json.loads(row["identity"]),
                  as_of=reported_at, information_cutoff=row["day"], identities=APPROVED,
                  expected_roster={"players": ids, "version": digest(ids), "as_of": reported_at,
                                   "sources": [task["support"]["sha256"], EARLY_RATES["sha256"]]},
                  sources={"archived_pregame": task["support"], "accepted_conversion_window": EARLY_RATES,
                           "direct_fit": registry.source(annual), "dated_clocks": training,
                           "clocks_cutoff": clock_fit["cutoff"], "clocks_maximum_fact_date": issued["before"]},
                  task=task, direct_fit_sha256=direct["version"])
    return bundle


def prepare_archived_history(project, *, clock=now_utc, limit=None):
    """Берём сохранённые данные ANCHOR и показатели реализации
    бросков на дату расчёта."""
    project = Path(project).resolve()
    with closing(_database(project, writable=True)) as db:
        rows = db.execute("""SELECT * FROM games WHERE latest_release IS NULL AND input_file IS NULL
                          AND phase NOT IN ('future','outside','excluded','conflict')
                          AND season BETWEEN 2020 AND 2022 AND state IN ('pending','retry')
                          ORDER BY season DESC, day, gid LIMIT ?""", (-1 if limit is None else limit,)).fetchall()
    if not rows:
        return {"prepared": [], "rejected": {}, "examined": 0}
    frozen, readers = _accepted_index(project), registry.Sources(project)
    fits = accepted_sources(project)["direct_fit_manifest"]
    at = clock().isoformat()
    prepared, rejected = [], {}
    for row in rows:
        game_id = row["gid"]
        try:
            candidate = _early_package(project, row, frozen, readers, at, fits)
            if register_recipe(project, game_id, candidate):
                prepared.append(game_id)
        except (OSError, KeyError, ValueError, ArithmeticError, TypeError) as error:
            rejected[str(game_id)] = f"{getattr(error, 'code', type(error).__name__)} {getattr(error, 'resource', str(error))}"
    return {"prepared": prepared, "rejected": rejected, "examined": len(rows), "checked_at": at}


@dataclass
class _HistoryBuilder:
    project: Path
    tree: tuple
    ref: dict
    base: dict
    clock: Callable
    targets: dict
    completed: list
    rejects: dict

    def create(self, fixture, prediction, pools, fit, rolling, opening):
        game_id = fixture.game_id
        try:
            task = calculation_task(self.project, prediction, fixture, self.tree, self.ref, fit["fit"], rolling, opening, self.base)
            roster = {side: [p["player_id"] for p in pools[t][1]]
                      for side, t in zip(("HOME", "AWAY"), (fixture.home, fixture.away), strict=True)}
            stamp = self.clock().isoformat()
            register_recipe(self.project, game_id, dict(mode=HISTORY, schema=SCHEMA, fixture=self.targets[game_id],
                as_of=stamp, information_cutoff=fixture.day, identities=APPROVED,
                expected_roster=dict(players=roster, version=digest(roster), as_of=stamp,
                                     sources=[task["recipe"]["days"][fixture.day]["sha256"]]),
                sources=dict(monthly=fit["fit"], operational_pregame=task["recipe"]["days"][fixture.day]),
                direct_fit_sha256=self.ref["sha256"], task=task))
            self.completed.append(game_id)
        except (OSError, KeyError, ValueError, ArithmeticError) as error:
            self.rejects[str(game_id)] = f"{getattr(error, 'code', type(error).__name__)} {getattr(error, 'resource', str(error))}"


def prepare_current_history(project, *, clock=now_utc):
    """Отдельно готовим даты прошлых матчей,
    в том числе встреч с неизвестным результатом."""

    at = clock()
    season = season_for(at.astimezone(LEAGUE_ZONE).date())
    official = past_schedule(project, season)
    if not official["games"]:
        return {"prepared": 0}
    with closing(_database(project, writable=True)) as db:
        targets = {game_id: json.loads(identity) for game_id, identity in db.execute(
            """SELECT gid,identity FROM games WHERE season=? AND phase='finished'
               AND state='pending' AND input_file IS NULL""", (season,))}
    requested = set(targets)
    if not requested:
        return {"prepared": 0}
    direct = prepare_direct(project, season)["direct_fit"]
    reference = {k: direct[k] for k in ("file", "sha256")}
    model, = documents(checked(project, reference), "fit")
    tree = Predictor(model["tree"]), model["q"]
    base = _numerical_template(project)
    completed = []
    rejects = {}

    builder = _HistoryBuilder(project, tree, reference, base, clock, targets, completed, rejects)

    raw_history(project, official, season, at, base, build_history=builder.create, history_ids=requested)
    return {"prepared": len(completed), "game_ids": completed, "rejected": rejects,
            "unknown_date_or_status": sorted(requested - set(completed) - {int(k) for k in rejects})}


def _publish(project, row, doc, output, resource, started_at, calculated_at, clock):
    game_id = row["gid"]
    reference = stored(project, "historical_inputs", doc)
    identity = doc["fixture"]
    if json_bytes(identity).decode() != row["identity"] or row["phase"] in CLOSED_PHASES:
        raise InputError("HISTORICAL_INPUT_IDENTITY_OR_STATUS_CHANGED", str(game_id), retry=True)
    item = output | dict(information_mode=HISTORY, scope=SCOPE, identity=identity, game_id=game_id,
                        job_key=digest([game_id, HISTORY, doc["task"]["proof"]]), kind="detail",
                        schema=2, revision=revision(identity), forecast_version=digest([game_id, HISTORY, doc["task"]["proof"]]),
                        information_cutoff=doc["information_cutoff"], calculation_recipe=reference, as_of=doc["as_of"],
                        sources=doc["sources"], resources=resource, calculated_at=calculated_at,
                        prospective_publication_verified=False)
    validate_detail(item)
    body = json_bytes(item)
    key = sha256(body).hexdigest()
    packed = gzip.compress(body, compresslevel=4, mtime=0)
    database.save(project, archive_rows("history", game_id, key, body, packed))
    # Сохраняем прежний путь для совместимости с архивными прогнозами
    p = project / DIRECTORY / "objects" / (key + ".json.gz")
    issued = clock().isoformat()
    receipt = dict(release_id=key, game_id=game_id, forecast_version=item["forecast_version"], issued_at=issued,
                   calculated_at=calculated_at, started_at=started_at, bytes=len(packed),
                   file=p.relative_to(project).as_posix(), sha256=sha256(packed).hexdigest(), coordinate_counts={
                       s: len(v) for s, v in item["expected_roster"]["players"].items()})
    with closing(_database(project, writable=True)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        current = db.execute("SELECT identity,phase FROM games WHERE gid=?", (game_id,)).fetchone()
        if current is None or current["identity"] != row["identity"] or current["phase"] in CLOSED_PHASES:
            raise InputError("HISTORICAL_CALENDAR_CHANGED_BEFORE_COMMIT", str(game_id), retry=True)
        db.execute("""INSERT OR IGNORE INTO releases(release_id,gid,task_proof,computed,issued,receipt)
                      VALUES(?,?,?,?,?,?)""", (key, game_id, doc["task"]["proof"], calculated_at, issued,
                                             json_bytes(receipt).decode()))
        found, original = db.execute("SELECT release_id,receipt FROM releases WHERE gid=? AND task_proof=?",
                                     (game_id, doc["task"]["proof"])).fetchone()
        db.execute("UPDATE games SET state='complete',latest_release=?,reason=NULL,next_attempt=NULL WHERE gid=?",
                   (found, game_id))
    return json.loads(original)


def _finish_backfill(clock, project, frozen, readers, work, row):
    game_id = row["gid"]
    at = clock()
    with closing(_database(project, writable=True)) as db, db:
        if not db.execute("""UPDATE games SET state='running',attempts=attempts+1,last_attempt=? WHERE gid=?
                              AND identity=? AND latest_release IS NULL""", (at.isoformat(), game_id, row["identity"])).rowcount:
            return game_id, None, "HISTORICAL_CALENDAR_CHANGED_BEFORE_COMPUTE"
    try:
        if row["input_file"]:
            obj = checked(project, dict(file=row["input_file"], sha256=row["input_sha"]))
            doc = read_json(obj)
        else:
            doc = _early_package(project, row, frozen, readers, at.isoformat())
        output, resource = compute(project, work, doc)
        calculated_at = clock().isoformat()
        return game_id, _publish(project, row, doc, output, resource, at.isoformat(), calculated_at, clock), resource
    except (OSError, KeyError, ValueError, ArithmeticError) as error:
        reason = f"{getattr(error, 'code', type(error).__name__)} {getattr(error, 'resource', str(error))}"
        retry = clock() + timedelta(minutes=min(2 ** min(row["attempts"], 5), 30))
        with closing(_database(project, writable=True)) as db, db:
            db.execute("""UPDATE games SET state=?,reason=?,next_attempt=? WHERE gid=?
                                  AND identity=? AND latest_release IS NULL AND state='running'""",
                       ("unsupported" if "NAMED_RESIDUAL_GOALS_DO_NOT_SUM_IN_SCOPE" in reason else "retry",
                        reason[-900:], None if "NAMED_RESIDUAL_GOALS_DO_NOT_SUM_IN_SCOPE" in reason else retry.isoformat(), game_id, row["identity"]))
        return game_id, None, reason


def backfill(project, *, limit, clock=now_utc, workers=1, capacity=None):
    """Обрабатываем матчи частями. Прерванные расчёты повторяем,
    сохраняя опубликованные прогнозы."""
    project = Path(project).resolve()
    finished = []
    blocked = {}
    started = perf_counter()
    work = project / DIRECTORY
    with ExitStack() as stack:
        try:
            stack.enter_context(state_lock(work / "runner", wait=False))
        except (BlockingIOError, PermissionError) as error:
            if isinstance(error, PermissionError) and error.filename:
                raise
            return dict(published=[], failures={}, attempted=0, runner_busy=True, seconds=perf_counter()-started)
        frozen = _accepted_index(project)
        readers = registry.Sources(project)
        current = season_for(clock().astimezone(LEAGUE_ZONE).date())
        priority_path = work / "priority.json"
        priority = read_json(priority_path)["game_ids"] if priority_path.is_file() else []
        with closing(_database(project, writable=True)) as db, db:
            db.execute("""UPDATE games SET state='retry',reason=COALESCE(reason,'HISTORICAL_RUN_INTERRUPTED')
                          WHERE state='running'""")
            rows = db.execute("""SELECT games.* FROM games
                  LEFT JOIN json_each(?) AS priority ON priority.value=games.gid
                  WHERE latest_release IS NULL AND COALESCE(reason,'') NOT LIKE '%NAMED_RESIDUAL_GOALS_DO_NOT_SUM_IN_SCOPE%'
                  AND (state='ready'
                  OR (phase NOT IN ('future','outside','excluded','conflict') AND season IN (2020,2021,2022)
                      AND state IN ('pending','retry')) OR (state='retry' AND input_file IS NOT NULL))
                  AND (next_attempt IS NULL OR next_attempt<=?)
                  ORDER BY (season=?) DESC, priority.key IS NULL, priority.key,
                           input_file IS NULL, season DESC, day DESC, gid DESC LIMIT ?""",
                              (json.dumps(priority), clock().isoformat(), current, limit)).fetchall()
        finish = partial(_finish_backfill, clock, project, frozen, readers, work)

        metrics = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for game_id, result, detail in pool.map(finish, rows):
                if result:
                    finished.append(result)
                    if detail:
                        metrics.append(detail)
                else:
                    blocked[str(game_id)] = detail
    total_observed = [m for m in metrics if m.get("project_peak_rss_bytes")]
    report = dict(published=finished, failures=blocked, attempted=len(rows), seconds=perf_counter()-started)
    if capacity is not None:
        report["capacity"] = capacity
    if total_observed:
        report["resources"] = dict(workers=workers,
             maximum_project_rss_bytes=max(m["project_peak_rss_bytes"] for m in total_observed),
             maximum_project_processes=max(m["project_peak_processes"] for m in total_observed),
             minimum_system_available_bytes=min(m["minimum_system_available_bytes"] for m in total_observed),
             measured_worker_cpu_seconds=sum(m["worker_cpu_seconds"] for m in total_observed),
             numerical_threads=1, releases_with_complete_sampling=sum(m["resource_scopes_measured"] for m in total_observed))
    if rows:
        p = work / "runs" / (digest(report) + ".json")
        p.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(p, json_bytes(report))
    return report


def listing(project, *, limit, after=0, season=None):
    db = _database(project)
    if db is None:
        return ()
    with closing(db):
        rows = [dict(row) for row in db.execute(
            """SELECT g.gid AS game_id,g.season,g.game_type,g.day,g.phase,g.home,g.away,g.archived_part,g.real_detail,
               g.state,g.reason,g.attempts,r.receipt FROM games g LEFT JOIN releases r ON r.release_id=g.latest_release
               WHERE g.gid>? AND (g.season=? OR ? IS NULL) ORDER BY g.gid LIMIT ?""", (after, season, season, limit))]
    reader=Reader(project)
    for row in rows:
        result=reader.resolve_release(row["game_id"],read_detail=False)
        context=result.get("context",{})
        row["real_detail"]=int(context.get("origin")=="LIVE_PREMATCH" and context.get("players",False))
        row["selected_release"]=context.get("release_id")
        row["origin"]=context.get("origin")
    return rows


def ready_on_dates(project, days):
    db = _database(project)
    if db is None or not days:
        if db is not None:
            db.close()
        return []
    with closing(db):
        variables = ",".join("?" for _ in days)
        return [json.loads(body) for (body,) in db.execute(
            f"SELECT identity FROM games WHERE latest_release IS NOT NULL AND day IN ({variables})", days)]


# Проверка полноты архива по номерам матчей
def _past(final_reader, at):
    project = final_reader.project
    data = project / "data/database/moneypuck.sqlite"
    games = {}
    with closing(sqlite3.connect(data.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        for game_id, season, kind, day, home, away in db.execute(
            "SELECT game_id,season,game_type,game_date,home,away FROM games ORDER BY game_id"
        ):
            game_id = int(game_id)
            if game_id in games:
                raise ValueError(f"Duplicate game in EDA: {game_id}")
            games[game_id] = {"game_id": game_id, "season": season, "type": kind, "date": day, "home": home, "away": away,
                          "eda": True, "published_result": False, "official_final": False}
    today = at.astimezone(ZoneInfo("America/New_York")).date().isoformat()
    money = project / "data/moneypuck/current.json"
    final_days = {}
    if money.is_file():
        for season in read_json(money)["seasons"].values():
            if (published := instant(season.get("checked_at"))) is None or published > at:
                continue
            reference = season["files"]["games.json"]
            path = project / "data/moneypuck" / reference["file"]
            if file_hash(path) != reference["sha256"]:
                raise ValueError("MoneyPuck results hash mismatch")
            for row in read_json(path)["games"]:
                if row["date"] < today and (row["goals"] is not None or row["shots"] is not None):
                    final_days[row["game_id"]] = row
    for row in final_reader.calendar["games"].values():
        game = row["game"]
        when = instant(game.get("start_time_utc"))
        if game["state"] in {"FINAL", "OFF"} and when and when < at and game["team_resolution"] == "known":
            game_id = game["game_id"]
            stored_game = games.setdefault(game_id, {"game_id": game_id, "season": game["season"], "type": game["game_type"],
                                           "date": game["date"], "home": game["home"], "away": game["away"]})
            stored_game["official_final"] = True
    for game_id, row in final_days.items():
        stored_game = games.setdefault(game_id, {k: row[k] for k in ("game_id", "season", "date", "home", "away")} | {"type": 2})
        stored_game["published_result"] = True
    return games


def _personal(index, project):
    sources = registry.Sources(project)
    found = {}
    for partition, reference in index["banks"].items():
        path, _ = sources.address(reference)
        with closing(bank_reader(path)) as db:
            for day, game_id in db.execute("SELECT day,gid FROM personal"):
                game = index["calendar"][str(game_id)]
                if game_id in found or (game["personal_partition"], game["date"]) != (partition, day):
                    raise ValueError(f"Archive bank game does not match index: {game_id}")
                found[game_id] = partition
    if set(found) != {g["game_id"] for g in index["calendar"].values() if g["personal_partition"]}:
        raise ValueError("Archive registry and stored PERSONAL IDs differ")
    return found


def _research(project):
    with ZipFile(project / "tests/evidence/personal.zip") as bundle:
        manifest = json.loads(bundle.read("manifest.json"))
        raw = bundle.read("match_losses.csv.gz")
    if sha256(raw).hexdigest() != manifest["output_sha256"]["evidence/match_losses.csv.gz"]:
        raise ValueError("Research score table hash mismatch")
    ids, targets = defaultdict(set), defaultdict(set)
    with gzip.open(BytesIO(raw), "rt", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["status"] in {"OK", "OK_APPROXIMATE"} and row["loss"]:
                ids[row["method"]].add(int(row["game_id"]))
                targets[row["method"]].add(row["target"])
    return {k: {"games_with_metric": len(v), "targets": sorted(targets[k])} for k, v in sorted(ids.items())}


def build(project, output):
    final_reader = Reader(project)
    at = final_reader.at
    project = project.resolve()
    release, runtime = installed_runtime(project)
    path = runtime / "index.json"
    index = read_json(path)
    personal_versions = _personal(index, project)
    games = _past(final_reader, at)
    archived_methods, pregame_methods, pregame_counts, yearly = Counter(), Counter(), Counter(), defaultdict(Counter)
    source_counts, all_available = Counter(), set()
    for game in sorted(games.values(), key=lambda value: value["game_id"]):
        game_id = game["game_id"]
        row = index["calendar"].get(str(game_id))
        flags = yearly[game["season"]]
        flags["local_history"] += 1
        flags["regular_season"] += game["type"] == 2
        flags["playoffs"] += game["type"] == 3
        for key in ("eda", "published_result", "official_final"):
            source_counts[key] += bool(game.get(key))
        methods = list(registry.available(row)) if row else []
        historical_elo = False
        if row:
            home, away = row["teams"]
            fixture = {k: row[k] for k in ("game_id", "date", "season")} | {"home": home, "away": away}
            historical_elo = match_forecast(fixture, project=project, live=True) is not None
        published = final_reader.get(game_id) if str(game_id) in final_reader.calendar["games"] else {}
        outcome = published.get("outcome")
        detail = published.get("detail")
        if outcome:
            pregame_methods[outcome["method"]] += 1
            pregame_counts["outcome_issued_pre_game"] += 1
            pregame_counts["personal_issued_pre_game"] += bool(detail)
        flags["historical_api_catalog"] += bool(row)
        flags["historical_elo"] += historical_elo
        flags["historical_detailed"] += bool(methods)
        flags["personal_saved"] += game_id in personal_versions
        flags["personal_recomputable"] += bool(row and row["prepared_personal"])
        flags["outcome_issued_pre_game"] += bool(outcome)
        flags["personal_issued_pre_game"] += bool(detail)
        archived_methods.update(methods)
        if historical_elo or methods or outcome:
            all_available.add(game_id)
        game.update(in_historical_api=bool(row), historical_elo=historical_elo, historical_methods=",".join(methods),
                    historical_personal_saved=game_id in personal_versions, personal_recomputable=bool(row and row["prepared_personal"]),
                    pregame_outcome=outcome["method"] if outcome else None,
                    pregame_release_id=outcome["release_id"] if outcome else None,
                    pregame_issued_at=outcome["issued_at"] if outcome else None,
                    pregame_personal=bool(detail))
    omitted = sorted(set(map(int, index["calendar"])) - set(games))
    if omitted:
        raise ValueError(f"Historical API games absent from local results: {omitted[:8]}")
    summary = {"as_of_utc": at.isoformat(), "population": "unique game IDs in local EDA or publicly verified played games",
               "local_history": len(games), "regular_season": sum(x["regular_season"] for x in yearly.values()),
               "playoffs": sum(x["playoffs"] for x in yearly.values()),
               "seasons": [min(yearly), max(yearly)],
               "historical_api_catalog": len(index["calendar"]), "historical_elo": sum(x["historical_elo"] for x in yearly.values()),
               "historical_detailed": sum(x["historical_detailed"] for x in yearly.values()),
               "historical_model_counts": dict(archived_methods), "personal_verified_banks": len(index["banks"]),
               "historical_personal_saved": len(personal_versions),
               "historical_personal_recomputable": sum(x["personal_recomputable"] for x in yearly.values()),
               "historical_or_pregame_forecast_available": len(all_available),
               "pregame_on_played_matches": {k: pregame_counts[k] for k in ("outcome_issued_pre_game", "personal_issued_pre_game")},
               "pregame_outcome_methods": dict(pregame_methods), "source_counts_overlap": dict(source_counts),
               "sources": {"runtime_index_sha256": file_hash(path), "runtime_run_id": release["run_id"],
                           "runtime_manifest_sha256": release["runtime_manifest_sha256"]},
               "research_evaluation_counts_overlap": _research(project),
               "by_season": {str(season): dict(yearly[season]) for season in sorted(yearly)}}
    output.mkdir(parents=True, exist_ok=True)
    rows = [r for _, r in sorted(games.items())]
    fields = list(dict.fromkeys(k for row in rows for k in row))
    atomic_write(output / "history-coverage.csv", b"\xef\xbb\xbf" + csv_bytes(fields, rows))
    atomic_write(output / "history-coverage.json", json_bytes(summary, pretty=True))
    return summary
