import csv
import gzip
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import timedelta
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic, sleep
from zipfile import BadZipFile

from app.backend import database
from engine.goalies.upcoming import enqueue
from ice_engine.core.files import atomic_write, digest, json_bytes, state_lock
from ice_engine.sources.moneypuck import SyncError, sync
from ice_engine.sources.teams import _cache_path

from . import forecast_job, players
from .activity import bind_league
from .activity import prepare
from .historical_forecasts import backfill
from .historical_forecasts import inventory
from .historical_forecasts import prepare_current_history
from .fixtures import IDENTITY
from .fixtures import LEAGUE_ZONE
from .fixtures import REFRESH
from .fixtures import classify
from .fixtures import instant
from .fixtures import load_calendar
from .fixtures import now_utc
from .fixtures import revision
from .fixtures import season_for
from .releases import publish
from .moneypuck import refresh, refresh_history, supplement
from engine.goalies.upcoming import records as goalie_records
from .outcome_policy import (
    ABSENT,
    DETAIL_VERSION,
    METHOD as UNIFIED_METHOD,
    OUTCOME_VERSION,
    History,
    load_policy,
    request as elo_request,
)
from .players import update_published
from .pregame import Inputs, prepare_live
from .releases import STORE, Reader, legacy, load_index, valid_outcome
from .direct_training import PARENT
from .releases import validated
from .ui_build import BUILD, build_sha

try:
    import psutil
except ImportError:
    psutil = None

BUDGET = {"outcome": timedelta(minutes=15), "detail": timedelta(hours=6)}
BUFFER = timedelta(hours=1)
MAX_SOURCE_AGE = REFRESH + timedelta(minutes=2)
FINALIZE_MARGIN = timedelta(seconds=2)
BATCH = 64
DETAIL_PASS_SECONDS = 10 * 60


def deadline(first_seen, start, kind):
    buffer = start - BUFFER
    return min(first_seen + BUDGET[kind], buffer if first_seen < buffer else start)


def _job(entry, game, kind, rev, input_id, since, clock, *, method=None):
    method = method or (OUTCOME_VERSION if kind == "outcome" else DETAIL_VERSION)
    key = digest([game["game_id"], kind, rev, method, input_id])
    start = instant(game["start_time_utc"])
    job = entry["jobs"].setdefault(key, {
        "key": key, "kind": kind, "revision": rev, "method_version": method, "input_id": input_id,
        "trigger": "schedule" if not any(j["revision"] == rev and j["kind"] == kind for j in entry["jobs"].values()) else "inputs",
        "start_time_utc": game["start_time_utc"], "first_seen": since.isoformat(),
        "due_at": deadline(since, start, kind).isoformat(), "late_discovery": since >= start-BUFFER,
        "attempts": 0, "status": "pending", "error": None, "next_attempt_at": clock().isoformat(),
    })
    entry["target"][kind] = key
    return job


def _file_bytes(path):
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _retry(job, error, at):
    delay = min(timedelta(minutes=2 ** min(job["attempts"], 6)), REFRESH)
    job.update(status="retry", error=str(error), next_attempt_at=(at + delay).isoformat())


def _write_object(directory, obj):
    raw = json_bytes(obj)
    ident = digest(obj)
    path = directory / "objects" / (ident + ".json")
    if obj["kind"] == "detail":
        path = path.with_suffix(".json.gz")
        raw = gzip.compress(raw, mtime=0)
    if directory.parts[-3:] == Path(STORE).parts:
        project = directory.parents[2]
        with closing(database.connect(project, write=True)) as db:
            database.store(db, [("live", obj["game_id"], ident, "card", raw)])
        return ident
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        atomic_write(path, raw)
    stored = path.read_bytes()
    if stored != raw and (obj["kind"] != "detail" or gzip.decompress(stored) != json_bytes(obj)):
        raise OSError("FORECAST_WRITE_VERIFICATION_FAILED")
    return ident


def _fresh(calendar, gid, row, at):
    evidence = calendar.get("coverage", {})
    source_time = instant(row["at"])
    return (gid not in evidence.get("conflicts", {}) and row.get("page") and source_time is not None
            and row["at"] == evidence.get("imported_at")
            and timedelta(0) <= at - source_time <= MAX_SOURCE_AGE)


def _saved_object(project, job, directory):
    receipt = job["receipt"]
    reader = Reader(project, calendar={}, index={}, store=directory)
    stamp = reader.card_signature(receipt["release_id"])
    if not stamp:
        info = reader.object_path(receipt["release_id"]).stat()
        stamp = [info.st_size, info.st_mtime_ns]
    if job.get("verified_object_stat") != stamp:
        reader.object(receipt)
        job["verified_object_stat"] = stamp


def _expired(entry, reason, at):
    for key in entry["target"].values():
        job = entry["jobs"][key]
        if job["status"] in {"published", "expired"}:
            continue
        job.update(status="expired", terminal_reason=reason, next_attempt_at=None, stopped_at=at.isoformat())


def _plan(index, calendar, history, prepared, project, at, clock, *, directory=None, policy=None, game_ids=None):
    directory = directory if directory is not None else project / STORE
    policy = policy if policy is not None else load_policy(project)
    ready = []
    for game_id, fixture in calendar["games"].items():
        if game_ids is not None and int(game_id) not in game_ids:
            continue
        game = fixture["game"]
        start = instant(game.get("start_time_utc"))
        actual = instant(game.get("actual_start_time_utc"))
        state = classify(game, at)
        if actual is not None and actual <= at and state == "ELIGIBLE":
            state = "STARTED"
        current = index["games"].get(game_id)
        since = instant(fixture.get("first_seen", fixture["at"]))
        if current is None and (not start or not since or (since >= start and state != "ELIGIBLE")):
            continue
        if current is None:
            current = index["games"].setdefault(game_id, {"jobs": {}, "target": {}, "published": [], "revisions": {}})
        rev = revision(game)
        current["state"] = state
        current["revisions"].setdefault(rev, {"first_seen": since.isoformat() if since else None,
                                             "identity": {key: game.get(key) for key in IDENTITY}})
        current["active_revision"] = rev
        if state != "ELIGIBLE":
            if not current["target"] and since and start and since < start and state in {"START_EXPIRED", "FINISHED", "STARTED"}:
                # Для прошедшего матча исключаем расчёт по сегодняшним данным
                for kind in BUDGET:
                    job = _job(current, game, kind, rev, "no-retained-pregame-input", since, clock)
                    if kind == "outcome" and (old := legacy(project, game, at=at)):
                        job.update(covered_by=old["release_id"], covered_at=old["issued_at"])
            if state in {"START_EXPIRED", "FINISHED", "STARTED"}:
                _expired(current, state, at)
                limit = min(start, actual) if actual and start else start
                for key in current["published"]:
                    job = current["jobs"][key]
                    if limit and instant(job["receipt"]["issued_at"]) >= limit:
                        job["ineligible_at"] = at.isoformat()
                        job["ineligible_reason"] = "AUTHORITATIVE_START_BEFORE_PUBLICATION"
            else:
                for key in current["target"].values():
                    job = current["jobs"][key]
                    if job["status"] != "published":
                        job.update(status="withdrawn", terminal_reason=state, next_attempt_at=None, stopped_at=at.isoformat())
                current["target"].clear()
            continue
        if since is None or start is None:
            continue
        input_slice = history.for_game(game)
        details = prepared.for_game(game)
        modern = details.package and details.package.get("mode") == "prospective"
        adjustment = elo_request(policy, game, details.package, history.for_release(game, details.package)) if modern else None
        for kind in BUDGET:
            old_key = current["target"].get(kind)
            prior = current["jobs"].get(old_key, {})
            inherited = prior.get("revision") == rev or any(
                job["kind"] == kind and job["revision"] == rev for job in current["jobs"].values())
            input_time = instant(input_slice.available_at if kind == "outcome" else details.available_at)
            continuation = (kind == "detail" and prior and prior["revision"] == rev and "receipt" not in prior
                            and not prior.get("continued_by"))
            found_at = instant(prior["first_seen"]) if continuation else max(since, input_time) if inherited else since
            input_id = input_slice.key
            method = None
            if kind == "detail":
                if modern:
                    if prior and prior["method_version"] != UNIFIED_METHOD:
                        current["legacy_detail_target"] = old_key
                    method = UNIFIED_METHOD
                    input_id = digest([details.fingerprint, policy.version, adjustment["alpha"],
                                       adjustment.get("elo_input_id"), adjustment.get("q_elo"), adjustment.get("reason")])
                else:
                    input_id = digest([details.fingerprint, details.status, details.resource,
                                       input_slice.key if details.package else None])
            job = _job(current, game, kind, rev, input_id, found_at, clock, method=method)
            if prior and old_key != job["key"] and prior["status"] not in {"published", "expired", "withdrawn"}:
                prior.update(status="superseded", next_attempt_at=None, superseded_at=at.isoformat())
                if continuation:
                    prior["continued_by"] = job["key"]
                    job.update(trigger=prior["trigger"], replaces=old_key)
            if kind == "detail":
                compact = {side: {"sha256": p["sha256"], "known_at": p["known_at"],
                                  "team_history_count": len(p["team_games"] or []),
                                  "candidate_count": len(p["candidates"] or [])} for side, p in details.context.items()}
                job.update(prepared_key=details.fingerprint, input_status=details.status,
                           input_checked_at=at.isoformat(), input_context=compact)
                if modern:
                    job["elo_request"] = adjustment
            old = legacy(project, game, at=at) if not inherited and kind == "outcome" else None
            if old:
                job.update(covered_by=old["release_id"], covered_at=old["issued_at"])
            if job["status"] == "published":
                try:
                    _saved_object(project, job, directory)
                    continue
                except ABSENT:
                    job.update(status="retry", error="RELEASE_UNREADABLE", next_attempt_at=at.isoformat())
            if job["status"] in {"withdrawn", "superseded", "expired"}:
                job.update(status="pending", error=None, next_attempt_at=at.isoformat())
            if job["status"] == "blocked" or (job["status"] == "retry" and (instant(job["next_attempt_at"]) or at) > at):
                continue
            if not _fresh(calendar, game_id, fixture, at):
                job.update(status="retry", error="SCHEDULE_REVISION_NOT_VERIFIED",
                           next_attempt_at=(at + timedelta(minutes=2)).isoformat())
                continue
            ready.append((game_id, game, job, input_slice if kind == "outcome" else details))
    return sorted(ready, key=lambda row: (row[2]["start_time_utc"], row[2]["due_at"], row[0]))


def _candidate(project, gid, game, job, input_slice, directory, clock):
    at = clock()
    job.update(attempts=job["attempts"]+1, last_attempt_at=at.isoformat(), input_sources=input_slice.sources)
    try:
        data = input_slice.prediction(game) | {key: game[key] for key in ("game_id", "date", "season", "home", "away")}
        if not valid_outcome(data):
            raise ValueError("INVALID_OUTCOME")
        return _write_object(directory, {
            "schema": 1, "game_id": int(gid), "kind": job["kind"], "input_id": job["input_id"],
            "job_key": job["key"], "revision": job["revision"], "method_version": job["method_version"],
            "identity": {key: game.get(key) for key in IDENTITY}, "forecast": data,
            "inputs_known_at": input_slice.available_at, "sources": input_slice.sources,
        })
    except ValueError as error:
        job.update(status="blocked", error=str(error), retry_on="approved input or schedule change", next_attempt_at=None)
    except ABSENT as error:
        _retry(job, error, at)
    return None


def _detail_work(project, directory, index, calendar, game, job, prepared, clock):
    at = clock()
    job.update(attempts=job["attempts"]+1, last_attempt_at=at.isoformat())
    if prepared.package is None:
        retry = {"prepared_fingerprint": prepared.fingerprint, "condition": "RELEVANT_INPUT_CHANGED",
                 "input_status": prepared.status}
        job.update(status="blocked", error=prepared.status, next_attempt_at=None, retry_on=retry,
                   missing_resource=prepared.resource, expected_players={"HOME": None, "AWAY": None})
        if prepared.retry:
            _retry(job, prepared.status, at)
        return None
    expected = prepared.package["expected_roster"]["players"]
    job.update(expected_players={side: len(players) for side, players in expected.items()},
               missing_resource=None, retry_on=None)
    entry = index["games"][str(game["game_id"])]
    try:
        guard = forecast_job.guard_files(project, game, prepared.package)
        reader = Reader(project, calendar=calendar, index=index, at=at, store=directory)
        adjustment = job.get("elo_request") if job["method_version"] == UNIFIED_METHOD else None
        if adjustment is None:
            base = entry["jobs"][entry["target"]["outcome"]]
            if base["status"] != "published":
                raise OSError("ELO_RELEASE_NOT_YET_PUBLISHED")
        can_reuse = not adjustment or not adjustment["alpha"] or adjustment["q_elo"] is None or adjustment.get("reason")
        value = forecast_job.available_result(reader, entry, job["revision"], prepared.fingerprint) if can_reuse else None
        if value is None:
            payload = prepared.package | {"unified_elo": adjustment} if adjustment and adjustment["alpha"] else prepared.package
            value, measurement = forecast_job.compute(project, directory, payload)
            job["resources"] = measurement
        job["calculated_at"] = clock().isoformat()
        if adjustment:
            linked = forecast_job.assemble_unified(directory, _write_object, game, job, prepared, value,
                                                      adjustment, job["calculated_at"])
        else:
            e = reader.object(base["receipt"])["forecast"]
            linked = forecast_job.assemble(directory, _write_object, game, job, base, e, prepared, value, at)
        return linked | {"guard": guard, "package": prepared.package}
    except (*ABSENT, ArithmeticError) as error:
        _retry(job, error, clock())
        return None


def write_with_retry(write, *args, permitted=None):
    # Ждём освобождения файла при кратковременном чтении в Windows
    for attempt in range(9):
        if permitted is not None and not permitted():
            raise TimeoutError("Срок публикации истёк во время записи")
        try:
            write(*args)
            return
        except PermissionError as exc:
            if attempt == 8 or getattr(exc, "winerror", None) not in (5, 32, 33):
                raise
            sleep(min(.025 * 2**attempt, .4))


def _checkpoint(project, directory, index, staged, previous_calendar, before_money, clock):
    ready = []
    with state_lock(_cache_path(project).parent):
        authority = load_calendar(project)
        same_sources = (authority.get("coverage", {}).get("snapshot_sha256")
                        == previous_calendar.get("coverage", {}).get("snapshot_sha256")
                        and before_money == _file_bytes(project / "data/moneypuck/current.json"))
        before = clock()
        for game_id, job, ident in staged:
            row = authority["games"].get(game_id, {})
            game = row.get("game", {})
            start = instant(game.get("start_time_utc"))
            actual = instant(game.get("actual_start_time_utc"))
            if actual and start:
                start = min(actual, start)
            linked = ident if isinstance(ident, dict) else None
            same_inputs = True
            if linked and start and before < start:
                try:
                    same_inputs = linked["guard"] == forecast_job.guard_files(project, game, linked["package"])
                except ABSENT:
                    same_inputs = False
            if not start or before >= start or classify(game, before) in {"STARTED", "START_EXPIRED", "FINISHED"}:
                job.update(status="expired", terminal_reason="START_BEFORE_COMMIT", next_attempt_at=None)
            elif (not same_sources or not same_inputs or not _fresh(authority, game_id, row, before) or classify(game, before) != "ELIGIBLE"
                  or revision(game) != job["revision"] or before + FINALIZE_MARGIN >= start):
                _retry(job, "PREGAME_REVISION_CHANGED_OR_TOO_CLOSE_TO_START", before)
            else:
                current = index["games"][game_id]
                if job.get("receipt") and job["key"] in current["published"]:
                    continue
                job.update(producer_build_id=BUILD, producer_source=build_sha(Path(__file__).resolve().parents[1]),
                           schedule_snapshot=authority.get("coverage", {}).get("snapshot_sha256"),
                           schedule_known_at=row.get("at"))
                job.update(status="published", receipt={"release_id": linked["detail"] if linked else ident,
                           "issued_at": before.isoformat(),
                           "calculated_at": job.get("calculated_at", job["last_attempt_at"])}, error=None, next_attempt_at=None)
                if job["key"] not in current["published"]:
                    current["published"].append(job["key"])
                ready.append((current, job, start))
                if linked and "public_policy_version" in linked:
                    job.update(public_policy_version=linked["public_policy_version"], effective_alpha=linked["effective_alpha"])
                    if rollback := linked.get("rollback"):
                        other = job | {"key": rollback["key"], "rollback_only": True, "effective_alpha": 0.,
                                       "receipt": job["receipt"] | {"release_id": rollback["detail"]}}
                        current["jobs"][other["key"]] = other
                        if other["key"] not in current["published"]:
                            current["published"].append(other["key"])
                        ready.append((current, other, start))
                if linked and "outcome" in linked:
                    job["outcome_release_id"] = linked["outcome"]
                    other = job | {"key": linked["outcome_key"], "kind": "outcome", "pair_only": True,
                                   "method_version": forecast_job.MIXED_METHOD,
                                   "base_outcome_key": linked["base_outcome_key"],
                                   "receipt": job["receipt"] | {"release_id": linked["outcome"]}}
                    current["jobs"][other["key"]] = other
                    if other["key"] not in current["published"]:
                        current["published"].append(other["key"])
                    ready.append((current, other, start))
        index["updated_at"] = before.isoformat()
        index["schedule_snapshot"] = authority.get("coverage", {}).get("snapshot_sha256")
        # При сбое записи не переводим указатель реестра на неполную карточку
        if ready and directory == (project / STORE).resolve():
            publish(Reader(project, calendar=authority, index=index), ready, goalie_records)
        # Повторная проверка времени начала после сохранения
        while True:
            with NamedTemporaryFile(dir=directory, delete=False) as handle:
                temporary = Path(handle.name)
                try:
                    handle.write(json_bytes(index))
                    handle.flush()
                    os.fsync(handle.fileno())
                except BaseException:
                    handle.close()
                    temporary.unlink(missing_ok=True)
                    raise
            try:
                after = clock()
                late = [(current, job, start) for current, job, start in ready if after + FINALIZE_MARGIN >= start]
                if not late:
                    deadline = min((start for _, _, start in ready), default=None)
                    write_with_retry(os.replace, temporary, directory / "current.json",
                                 permitted=lambda: deadline is None or clock() + FINALIZE_MARGIN < deadline)
                    if directory == (project / STORE).resolve():
                        for current_entry, published, _ in ready:
                            if published["kind"] == "detail" and not published.get("rollback_only"):
                                try:
                                    game_id = next(k for k,v in index["games"].items() if v is current_entry)
                                    enqueue(project,game_id,published["receipt"]["release_id"])
                                except Exception as exc:
                                    print(f"Goalie queue deferred to schedule scan: {exc}",flush=True)
                                try:
                                    publication = Reader(project, calendar=authority, index=index)
                                    _, meta, _ = validated(publication, published["receipt"], False)
                                    update_published(publication, published["receipt"].get("game_id") or
                                                     next(k for k,v in index["games"].items() if v is current_entry))
                                except Exception as exc:
                                    print(f"Summary deferred to first read: {exc}",flush=True)
                                else:
                                    try:
                                        if meta.get("calculation_recipe"):
                                            bind_league(project,meta)
                                    except Exception as exc:
                                        print(f"League comparison unavailable: {exc}",flush=True)
                    return len(ready)
                for current, job, start in late:
                    current["published"].remove(job["key"])
                    job.pop("receipt", None)
                    job.update(status="expired", terminal_reason="START_BEFORE_COMMIT", next_attempt_at=None)
                    ready.remove((current, job, start))
            finally:
                temporary.unlink(missing_ok=True)


def run_once(project, *, fetch_schedule=True, external_schedule=False, clock=now_utc, prepare_limit=96, game_ids=None, store=None):
    directory = (project / STORE if store is None else Path(store)).resolve()
    if not directory.is_relative_to(project.resolve()):
        raise ValueError("RELEASE_STORE_OUTSIDE_PROJECT")
    game_ids = frozenset(game_ids) if game_ids is not None else None
    started = monotonic()
    with state_lock(directory, wait=False):
        if fetch_schedule and not external_schedule:
            refresh(project, clock=clock)
        calendar = load_calendar(project)
        index = load_index(project, directory)
        policy = load_policy(project)
        input_error = None
        if fetch_schedule:
            try:
                players.refresh_rosters(project, calendar, clock=clock)
            except ABSENT as error:
                input_error = str(error)
        at = clock()
        money = _file_bytes(project / "data/moneypuck/current.json")
        history = History(project, calendar, at)
        try:
            profiles = players.build_profiles(project, calendar, at=at)
        except ABSENT as error:
            input_error = str(error)
            profiles = {}
        prepared = Inputs(project, at, profiles)
        planning = {"directory": directory, "policy": policy, "game_ids": game_ids}
        tasks = _plan(index, calendar, history, prepared, project, at, clock, **planning)
        staged = []
        written = 0
        for game_id, game, job, input_slice in (row for row in tasks if row[2]["kind"] == "outcome"):
            ident = _candidate(project, game_id, game, job, input_slice, directory, clock)
            if ident:
                staged.append((game_id, job, ident))
            if len(staged) >= BATCH or (staged and instant(game["start_time_utc"]) - clock() < BUFFER):
                written += _checkpoint(project, directory, index, staged, calendar, money, clock)
                staged.clear()
        written += _checkpoint(project, directory, index, staged, calendar, money, clock)
        preparation = None
        # Допускаем только утверждённые параметры модели
        if prepare_limit and (project / PARENT / "manifest.json").is_file():
            if fetch_schedule:
                try:
                    refresh_history(project, clock=clock)
                    season = season_for(clock().astimezone(LEAGUE_ZONE).date())
                    sync(project, season, min_age_hours=6)
                except (*ABSENT, csv.Error, HTTPException, BadZipFile, SyncError) as error:
                    input_error = str(error)
            at = clock()
            money = _file_bytes(project / "data/moneypuck/current.json")
            try:
                profiles = players.build_profiles(project, calendar, at=at)
                selected_calendar = calendar if game_ids is None else calendar | {
                    "games": {game_id: row for game_id, row in calendar["games"].items() if int(game_id) in game_ids}}
                preparation = prepare_live(project, selected_calendar, profiles, at=at, clock=clock, limit=prepare_limit)
                if preparation and preparation.get("game_ids"):
                    try:
                        prepare(project, preparation["game_ids"])
                    except Exception as exc:
                        # Сохраняем PERSONAL, даже если сравнение недоступно
                        preparation["activity_error"] = str(exc)
            except (*ABSENT, ArithmeticError) as error:
                input_error = f"{getattr(error, 'code', type(error).__name__)} {getattr(error, 'resource', str(error))}"
            prepared = Inputs(project, clock(), profiles)
            history = History(project, calendar, clock())
            tasks = _plan(index, calendar, history, prepared, project, clock(), clock, **planning)
        details = []
        detail_ready = 0
        for game_id, game, job, context in (row for row in tasks if row[2]["kind"] == "detail"):
            if context.package is not None:
                details.append((game_id, game, job, context))
            else:
                _detail_work(project, directory, index, calendar, game, job, context, clock)
        samples = [j["resources"] for g in index["games"].values() for j in g["jobs"].values()
                   if j.get("kind") == "detail" and j.get("status") == "published" and j.get("resources")]
        slots = forecast_job.parallelism(samples)
        detail_started = monotonic()
        with ThreadPoolExecutor(max_workers=slots) as pool:
            for offset in range(0, len(details), slots):
                if monotonic()-detail_started >= DETAIL_PASS_SECONDS:
                    break
                portion = details[offset:offset+slots]
                futures = [pool.submit(_detail_work, project, directory, index, calendar, game, job, context, clock)
                           for _, game, job, context in portion]
                pending = [(game_id, job, ident) for (game_id, _, job, _), future in zip(portion, futures, strict=True)
                           if (ident := future.result())]
                _checkpoint(project, directory, index, pending, calendar, money, clock)
                detail_ready += sum(job.get("receipt", {}).get("release_id") == ident["detail"] for _, job, ident in pending)
        _checkpoint(project, directory, index, (), calendar, money, clock)
        has_operational_source = (project / PARENT / "manifest.json").is_file()
    observations = None
    if fetch_schedule and not external_schedule:
        try:
            observations = supplement(project)
        except OSError as error:
            observations = {"error": str(error)}
    history_status = None
    if has_operational_source and game_ids is None and store is None and monotonic()-started < 11*60:
        try:
            history_status = inventory(project, calendar, at=clock())
            nearby = [g for g in calendar["games"].values()
                      if g["game"]["game_type"] == 2 and classify(g["game"], clock()) == "ELIGIBLE"
                      and instant(g["game"]["start_time_utc"]) <= clock()+timedelta(hours=48)]
            urgent = any(index["games"].get(str(g["game"]["game_id"]), {}).get("jobs", {}).get(
                index["games"].get(str(g["game"]["game_id"]), {}).get("target", {}).get("detail"), {}
            ).get("status") != "published" for g in nearby)
            if not urgent:
                history_status["inputs"] = prepare_current_history(project, clock=clock)
                history_status["backfill"] = backfill(project, limit=3, clock=clock)
        except (*ABSENT, ArithmeticError) as error:
            history_status = {"error": str(error)}
    peak = None
    try:
        if psutil is not None:
            info = psutil.Process().memory_info()
            peak = getattr(info, "peak_wset", info.rss)
    except OSError:
        pass
    return {"started_at": at.isoformat(), "finished_at": clock().isoformat(), "attempted": len(tasks),
            "published": written, "published_detail": detail_ready, "source_snapshot": index["schedule_snapshot"],
            "seconds": monotonic()-started,
            "observation_update": observations, "detail_source_error": input_error, "recipe_preparation": preparation,
            "parallel_calculations": slots,
            "history": history_status,
            "peak_working_set_bytes": peak}
