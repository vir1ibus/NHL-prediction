import argparse
import gzip
import hashlib
import json
import multiprocessing
import os
import sys
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from queue import Empty
from time import perf_counter
from types import SimpleNamespace

from config.paths import relocated

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))

if __name__ in ("__main__", "__mp_main__"):
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"

import numpy as np
import psutil
from threadpoolctl import threadpool_limits

from app.backend import database
from app.backend.database import retain_current
from engine.compat.roster import cpu_compatibility
from engine.goalies import base as gb, serving as gs, upcoming as gu
from engine.goalies.scenario_view import present
from engine.goalies.upcoming import ROOT as goalie_store
from ice_engine.core.files import (
    atomic_write,
    digest,
    file_hash,
    input_hash,
    input_path,
    json_bytes,
    read_json,
    state_lock,
)
from ice_engine.core.state import inside

from . import activity as activity_history
from . import forecast_job
from . import pregame
from . import worker
from .activity import validate
from .fixtures import IDENTITY
from .fixtures import LEAGUE_ZONE
from .fixtures import classify
from .fixtures import instant
from .fixtures import load
from .fixtures import load_calendar
from .fixtures import now_utc
from .fixtures import revision
from .fixtures import season_for
from .forecast_job import engine, project_approved
from .model_registry import current
from .moneypuck import VERSION as participation
from .moneypuck import confirmed_inputs
from .outcome_policy import METHOD, History, load_policy, request
from .players import _reference, build_profiles
from .pregame import APPROVED, REGISTER, Inputs, normalized_games
from .releases import STORE
from .releases import load_index
from .releases import published
from .releases import Reader
from .fixtures import eligible

MAX_WORKERS = 12
COMPUTE = Path("runtime/maintenance/compute")
STATE = COMPUTE / "forecast-inputs.json"


def arguments(argv):
    parser = argparse.ArgumentParser(description="Пересчёт предматчевых прогнозов ICE / EDGE")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Показать изменения без записи")
    mode.add_argument("--initialize", action="store_true", help="Зарегистрировать готовые прогнозы без пересчёта")
    mode.add_argument("--replay", action="store_true", help="Повторить расчёт по сохранённым входам без публикации")
    mode.add_argument("--force", action="store_true", help="Повторно выпустить прогнозы выбранных будущих матчей")
    parser.add_argument("--catch-up", action="store_true", help="Поставить просроченные входы в очередь без пересчёта")
    parser.add_argument("--new-only", action="store_true", help="Учитывать только изменения после регистрации")
    parser.add_argument("--game-id", type=int, action="append", default=[])
    parser.add_argument("--workers", type=int, choices=range(1, MAX_WORKERS + 1), default=MAX_WORKERS)
    args = parser.parse_args(argv)
    if (args.replay or args.force) and not args.game_id:
        parser.error("--force and --replay require at least one --game-id")
    if args.initialize and args.game_id:
        parser.error("--initialize takes the full existing snapshot")
    if args.catch_up and not args.initialize:
        parser.error("--catch-up requires --initialize")
    if args.new_only and (args.initialize or args.force or args.replay):
        parser.error("--new-only is available for automatic updates and planning")
    return args


def read_optional(path):
    return read_json(path) if path.exists() else {}


@contextmanager
def processes(n):
    headroom = min(12 * 1024**3 - psutil.Process().memory_info().rss,
                   psutil.virtual_memory().available - 2 * 1024**3)
    slots = min(n, headroom // (768 * 1024**2))
    if slots < 1:
        raise MemoryError("INSUFFICIENT_WORKER_MEMORY")
    context = multiprocessing.get_context("spawn")
    channel = context.Queue()
    try:
        with ProcessPoolExecutor(max_workers=slots, initializer=initialize,
                                 initargs=(channel,), mp_context=context) as pool:
            yield pool, slots, channel
    finally:
        channel.close()


def comparison(root, games, index, status, workers):
    results = {}
    with processes(min(len(games), workers)) as (pool, slots, channel):
        jobs = {}
        for game_id, game in games.items():
            receipt = published(index, game_id, game)
            if not receipt or status.get(game_id, {}).get("version") != receipt["release_id"]:
                results[game_id] = dict(ok=False, error="NO_MATCHING_PUBLISHED_PAIR")
                continue
            jobs[pool.submit(replay, root, game, receipt, status[game_id])] = game_id
        for future in completed(jobs, channel, set()):
            try:
                results[jobs[future]] = future.result()
            except Exception as exc:
                results[jobs[future]] = dict(ok=False, error=f"{type(exc).__name__}: {exc}")
    return dict(mode="replay", workers=slots, ok=all(row["ok"] for row in results.values()),
                published=0, results=results)


def import_pair(entry, game, profiles, desired, receipt):
    # Отделяем входы на момент выпуска от доступных в момент регистрации
    job = entry["jobs"][entry["target"]["detail"]]
    context = job.get("input_context", {})
    recorded = {game[k]: context.get(k.upper(), {}).get("sha256") for k in ("home", "away")}
    stale = [club for club, key in recorded.items() if key != profiles[club]["sha256"]]
    return desired | dict(release_id=receipt["release_id"], imported_profiles=recorded,
                          stale_on_import=stale)


def stale_reasons(old, new_only):
    # При ручном запуске учитываем задержку до первого наблюдения
    if not old or new_only:
        return []
    return ["STALE_PROFILE/" + club for club in old.get("stale_on_import", ())]


def update(root, args, calendar, games, index, status):
    path = root / STATE
    ledger = read_optional(path)
    before = (root / "data/moneypuck/current.json").read_bytes()
    at = now_utc()
    versions = {}
    profiles, keys, finals, year = team_inputs(root, calendar, at, versions=versions)
    model = model_version(root, year)
    reader = Reader(root, calendar=calendar, index=index)
    changes, different_profiles, details = {}, [], {}
    for game_id, game in games.items():
        if game["home"] not in keys or game["away"] not in keys:
            changes[game_id] = ["NO_TEAM_PROFILE"]
            if args.plan:
                details[game_id] = [dict(team=c, date=game["date"], source="profile", reason="NO_TEAM_PROFILE",
                                     before=(ledger.get(game_id) or {}).get("teams", {}).get(c), after=None)
                                for c in (game["home"], game["away"]) if c not in keys]
            continue
        desired = signature(game, keys, model)
        receipt = published(index, game_id, game)
        valid = pair_ok(root, game, receipt, status.get(game_id, {}), reader)
        if args.initialize and valid and game_id not in ledger:
            ledger[game_id] = import_pair(index["games"][game_id], game, profiles, desired, receipt)
        old = ledger.get(game_id)
        reasons = differences(old, desired)
        if old and old.get("stale_on_import"):
            different_profiles.append(game_id)
            if args.catch_up:
                old["catch_up"] = True
            if not args.initialize or old.get("catch_up"):
                reasons.extend(stale_reasons(old, args.new_only))
        if not valid:
            reasons.append("MISSING_PAIR")
        elif old and old["release_id"] != receipt["release_id"]:
            reasons.append("RELEASE_CHANGED")
        if args.force:
            reasons.append("EXPLICIT_RERUN")
        if args.initialize and valid and old and not differences(old, desired) and old.get("release_id") == receipt["release_id"]:
            old.setdefault("sources", source_versions(game, versions))
        if reasons:
            changes[game_id] = reasons
            if args.plan:
                details[game_id] = explain(game, reasons, old, desired, versions, receipt, status.get(game_id))
        elif args.plan and args.game_id:
            details[game_id] = []
    if (root / "data/moneypuck/current.json").read_bytes() != before:
        raise ValueError("MONEYPUCK_CHANGED_DURING_PLANNING")
    report = dict(eligible=len(games), pending=len(changes), model=model, changes=changes, published=0,
                  stale_profiles=len(different_profiles))
    if args.initialize:
        atomic_write(path, json_bytes(ledger))
        return report | dict(ok=True, mode="initialize", saved=len(ledger), different_profiles=different_profiles)
    if args.plan:
        return report | dict(ok=True, mode="plan", initialized=path.exists(), as_of=at.isoformat(),
                             details=details)
    if not path.exists() and not args.game_id:
        raise ValueError("INITIALIZE_REQUIRED: python -m services.refresh --initialize")
    if not changes:
        return report | dict(ok=True, mode="apply")
    return report | dict(mode="apply") | apply(
        root, args, path, ledger, calendar, games, index, status,
        profiles, keys, finals, year, changes, processes, versions=versions)


def execute(root, args):
    with ExitStack() as locks:
        if not args.plan:
            # На время обучения модели блокируем публикацию прогнозов
            for folder in (COMPUTE, STORE, goalie_store):
                locks.enter_context(state_lock(root / folder, wait=False))
        calendar = load_calendar(root)
        games = eligible(calendar, now_utc(), args.game_id)
        index = load_index(root)
        status = read_optional(root / goalie_store / "status.json")
        if args.replay:
            return comparison(root, games, index, status, args.workers)
        return update(root, args, calendar, games, index, status)


def main(argv=None):
    args = arguments(argv)
    start = perf_counter()
    try:
        result = execute(ROOT, args)
    except Exception as exc:
        result = {"ok": False, "mode": "replay" if args.replay else "plan" if args.plan else
                  "initialize" if args.initialize else "apply", "published": None,
                  "error": f"{type(exc).__name__}: {exc}"}
    result.update(worker_limit=args.workers, seconds=round(perf_counter()-start, 3))
    print(json.dumps(result, ensure_ascii=True, sort_keys=True))
    return 0 if result["ok"] else 1


def model_version(root, season):
    active = current(root, season)
    row = read_json(root / REGISTER)["admissions"][str(season)]
    return digest(dict(
        policy=load_policy(root).version, methods=APPROVED, participation=participation,
        direct=(active or row)["direct_fit"]["sha256"],
        monthly=([active["monthly"]["fit"]["sha256"]] if active else
                 [entry["sha256"] for entry in row["team_time_fits"]]),
        goalie=active["seal"] if active else gu.protocol(root)["seal"],
    ))


# Проверка изменений в результатах матчей до даты наблюдения
def final_games(calendar, cutoff):
    clubs = defaultdict(list)
    for game_id, row in calendar["games"].items():
        game = row["game"]
        if (game.get("state") not in {"OFF", "FINAL"} or game["date"] >= cutoff
                or game["game_type"] != 2):
            continue
        signature = digest([game_id, game["date"], game["home"], game["away"],
                            game.get("last_period_type"), game.get("final_score")])
        for club in (game["home"], game["away"]):
            clubs[club].append(signature)
    return {club: digest(sorted(entries)) for club, entries in clubs.items()}


# Рассчитываем контрольные суммы по игровым данным каждой команды
# При повторной выгрузке номера строк и имена файлов могут измениться
def season_stats(root, year, at, day, *, versions=None):
    official = load(root, year)
    if not official["games"]:
        raise ValueError("OFFICIAL_HISTORY_SNAPSHOT_UNAVAILABLE")
    games = {int(game_id): row for game_id, row in official["games"].items()
             if row["game"]["state"] in {"FINAL", "OFF"} and row["game"]["date"] < day
             and instant(row["known_at"]) <= at}
    money = read_json(root / "data/moneypuck/current.json")["seasons"][str(year)]
    if instant(money["checked_at"]) > at:
        raise ValueError("MONEYPUCK_SNAPSHOT_AFTER_CUTOFF")
    files = money["files"]
    verified = confirmed_inputs(root, year, at)
    values = {game_id: [row["signature"]] for game_id, row in games.items()}
    # Ключ сохранён для сравнения с уже опубликованными версиями
    parts = {game_id: {"nhl_schedule": row["signature"]} for game_id, row in games.items()}
    for game_id in set(values).intersection(verified):
        parts[game_id]["database"] = verified[game_id][2]
        values[game_id].append(["database",verified[game_id][2]])
    for row in read_json(_reference(root, files, "games.json"))["games"]:
        if row["game_id"] in values:
            values[row["game_id"]].append(digest(row))
            parts[row["game_id"]]["moneypuck_teams"] = values[row["game_id"]][-1]
    # Учитываем строки только с командной сводкой, как при подготовке признаков
    supported = {game_id for game_id, sources in parts.items() if "moneypuck_teams" in sources}
    for family, name in (("skaters", f"by_game/Skaters_{year}.csv"),
                         ("goalies", f"by_game/Goalies_{year}.csv"),
                         ("lines", f"by_game/Lines_{year}.csv"),
                         ("shots", f"shots/shots_{year}.csv")):
        batches = normalized_games(_reference(root, files, name), family, supported)
        for game_id, group in batches.items():
            values[game_id].append([family, digest([{k: v for k, v in one.items()
                                                 if k not in ("source", "row_no")} for one in group])])
            parts[game_id]["moneypuck_" + family] = values[game_id][-1][1]
    by_club = defaultdict(dict)
    for game_id, value in values.items():
        game = games[game_id]["game"]
        for club in (game["home"], game["away"]):
            by_club[club][game_id] = digest(value)
    if versions is not None:
        for club, records in by_club.items():
            groups = defaultdict(dict)
            for game_id in records:
                for source, key in parts[game_id].items():
                    groups[source][game_id] = key
            versions[club] = {source: digest(items) for source, items in groups.items()}
    return {club: digest(records) for club, records in by_club.items()}


def team_inputs(root, calendar, at, *, versions=None):
    today = at.astimezone(LEAGUE_ZONE).date()
    year = season_for(today)
    profiles = build_profiles(root, calendar, at=at)
    if not profiles or any(p["sources_with_errors"] for p in profiles.values()):
        raise ValueError("INCOMPLETE_TEAM_PROFILES")
    stats = season_stats(root, year, at, today.isoformat(), versions=versions)
    finals = final_games(calendar, today.isoformat())
    if versions is not None:
        for club, profile in profiles.items():
            versions.setdefault(club, {}).update(roster=digest(profile["candidates"]),
                                                  profile=profile["sha256"], nhl_finals=finals.get(club))
    keys = {club: digest([p["sha256"], stats.get(club), finals.get(club)])
            for club, p in profiles.items()}
    return profiles, keys, finals, year


def signature(game, keys, model):
    return dict(revision=revision(game), model=model,
                teams={club: keys[club] for club in (game["home"], game["away"])})


# Причины обновления храним отдельно, чтобы они не влияли на версию прогноза
def source_versions(game, versions):
    return {club: versions.get(club, {}) for club in (game["home"], game["away"])}


def explain(game, reasons, old, desired, versions, receipt, status):
    old = old or {}
    result = []
    for reason in reasons:
        code, _, club = reason.partition("/")
        row = dict(reason=reason, date=game["date"], team=club or None)
        if code == "TEAM":
            before = old.get("sources", {}).get(club)
            after = versions.get(club, {})
            if before is not None:
                changed = [key for key in sorted(before.keys() | after.keys()) if before.get(key) != after.get(key)]
                if changed:
                    result.extend(row | dict(source=k, before=before.get(k), after=after.get(k)) for k in changed)
                    continue
            values = ("team_inputs", old.get("teams", {}).get(club), desired["teams"][club])
        elif code == "STALE_PROFILE":
            values = ("profile", old.get("imported_profiles", {}).get(club), versions.get(club, {}).get("profile"))
        elif code in ("SCHEDULE", "MODEL"):
            key = "revision" if code == "SCHEDULE" else "model"
            values = (code.lower(), old.get(key), desired[key])
        elif code == "MISSING_PAIR":
            values = ("personal_r1", (status or {}).get("version"), (receipt or {}).get("release_id"))
            row["goalie_status"] = (status or {}).get("status")
        else:
            values = ("release", old.get("release_id"), (receipt or {}).get("release_id"))
        source, before, after = values
        result.append(row | dict(source=source, before=before, after=after))
    return result


def differences(before, after):
    # Проверка необходимости обновления прогноза
    if not before:
        return ["NEW"]
    reasons = []
    if before["revision"] != after["revision"]:
        reasons.append("SCHEDULE")
    if before["model"] != after["model"]:
        reasons.append("MODEL")
    reasons.extend(f"TEAM/{club}" for club, key in after["teams"].items()
                   if before["teams"].get(club) != key)
    return reasons


def pair_ok(root, game, receipt, status, reader):
    if not receipt or status.get("status") != "READY" or status.get("version") != receipt["release_id"]:
        return False
    game_id = game["game_id"]
    version = receipt["release_id"]
    folder = gu.address(root, game_id, version)
    try:
        raw = gu.card_bytes(root, game_id, version)
        if not raw or not reader.has_object(version) or sha256(raw).hexdigest() != status["sha256"]:
            return False
        data = json.loads(raw)
        parts = database.signatures(root, "live_r1", version, gid=game_id)
        if parts:
            complete = ("card" in parts and parts.get("sample") == data["inputs"]["sample_sha256"]
                        and all(parts.get(name) == name for name in data["objects"].values()))
        else:
            complete = (bool(data["inputs"].get("path")) and (root / relocated(data["inputs"]["path"])).is_file()
                        and all((folder / (name + ".gz")).is_file() for name in data["objects"].values()))
        return (data["gid"] == game_id and data["version"] == version
                and data["key"] == digest({k: v for k, v in data.items() if k != "key"})
                and gu.identity(data) == gu.identity(dict(identity=game))
                and data["last_day"] < data["cutoff"] <= game["date"]
                and instant(data["as_of"]) <= instant(receipt["issued_at"]) < instant(game["start_time_utc"])
                and complete)
    except (OSError, EOFError, KeyError, ValueError, TypeError):
        return False


def require(condition, code):
    if not condition:
        raise ValueError(code)


def initialize(channel):
    channel.put(os.getpid())
    engine.initialize_worker()


# Контроль памяти основного и рабочих процессов
# При превышении лимита останавливаем расчёт до обновления реестра
def completed(jobs, channel, workers):
    owner = psutil.Process()
    pending = set(jobs)
    while pending:
        done, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
        try:
            while True:
                workers.add(channel.get_nowait())
        except Empty:
            pass
        total = owner.memory_info().rss
        children = [p for p in owner.children() if p.pid in workers]
        for child in children:
            try:
                total += child.memory_info().rss
            except psutil.NoSuchProcess:
                continue
        if total > 12 * 1024**3 or psutil.virtual_memory().available < 2 * 1024**3:
            for future in pending:
                future.cancel()
            for child in children:
                try:
                    child.terminate()
                except psutil.NoSuchProcess:
                    continue
            raise MemoryError(f"REFRESH_MEMORY_LIMIT {total}")
        yield from done


def project(project_dir, doc):
    prediction = project_approved(project_dir, doc)
    evidence = prediction["calculation"]
    require(evidence["input_sha256"] == doc["task"]["proof"]
            and evidence["scenarios"] == 65536 and evidence["outcomes_opened"] is False,
            "INVALID_PERSONAL_CALCULATION")
    return prediction


# Публикуем оба прогноза после проверки
def calculate(root, game, job, prepared, calendar):
    # Расчёт основного прогноза и прогноза вратарей
    game_id = game["game_id"]
    require(classify(game, now_utc()) == "ELIGIBLE", "MATCH_STARTED")
    elo_request = job["elo_request"]
    require(elo_request["alpha"] == 0, "UNAPPROVED_ELO_WEIGHT")
    directory = root / STORE
    guard = forecast_job.guard_files(root, game, prepared.package)
    started = perf_counter()
    with threadpool_limits(limits=1):
        value = project(root, prepared.package)
        calculated_at = now_utc().isoformat()
        linked = forecast_job.assemble_unified(directory, worker._write_object, game, job,
                                                  prepared, value, elo_request, calculated_at)
        del value
        # Проверяем границы рецепта на момент окончания расчёта
        # Фиксируем время публикации при обновлении реестра
        reader = Reader(root, calendar=calendar, index={})
        candidate = reader.object({"release_id": linked["detail"], "issued_at": calculated_at})
        sidecar = gu.load(root, candidate)
        if sidecar is None:
            sidecar = gu.publish(reader, candidate)
        require(digest(gu.load(root, candidate)) == digest(sidecar), "GOALIE_ROUND_TRIP")
    return dict(linked=linked, guard=guard, calculated_at=calculated_at,
                goalie_sha256=gu.card_hash(root, game_id, linked["detail"]), seal=sidecar["seal"],
                elapsed=perf_counter() - started)


def _check_file(root, item):
    path = input_path(inside(root, item["file"]))
    require(input_hash(path) == item["sha256"], "SOURCE_HASH " + item["file"])
    return path


def _normalized_stats(law, metric):
    row = present(law, metric)
    if row is None:
        return None
    return {k: v for k, v in row.items() if k not in ("positive_weights", "n_eff")}


# Сверяем показатели вратарей без служебной диагностики весов выборки
def _stats_signature(stats):
    return digest({m: {k: _normalized_stats(v, m) for k, v in views.items()}
                   for m, views in stats.items()})


# Проверяем совпадение исходных сценариев и рассчитанных по ним распределений
def _replay_goalies(root, parent, doc, score, receipt):
    game_id, version = parent["game_id"], parent["release_id"]
    require(gu.card_hash(root, game_id, version) == receipt["sha256"], "R1_RELEASE_HASH")
    saved = gu.load(root, parent)
    require(saved is not None, "MISSING_GOALIE_PARENT")
    proof, folder, model, state, last = gu.bound_model(root, doc)
    require(last == saved["last_day"] < doc["information_cutoff"], "LATE_HISTORY")
    sides = gu.projected_starts(state, saved["schedule"], model, model["effect"]["prior"], gb.SEED)[game_id]
    require(digest(sides) == digest(saved["inputs"]["sides"]), "R1_STARTERS_CHANGED")
    task = doc["task"]
    # Побайтовое сравнение новой и сохранённой выборок
    _, forecast = gb.projection.bind(root, task, compatibility=cpu_compatibility())
    rate = gb.engine.addressed(inside(root, task["rates"]["file"]), "rates", game_id)
    require(max(rate["latest_fact"], rate["pregame_role_max_date"], forecast.law.issued["before"])
            < task["game"]["date"], "LATE_PERSONAL_HISTORY")
    card = SimpleNamespace(f=forecast, rate=rate, draw=gb.ConditionalDraw(forecast), keys=forecast.keys)
    new = gb.store_sample(None, card, np.asarray(score), gb.RULES["large_scenarios"], gb.SEED, version, version)
    info = saved["inputs"]
    target = BytesIO(gu.sample_bytes(root, saved))
    observed, law = gs.read_projection(root, folder, info | dict(
        sides=sides, sample_sha256=sha256(new).hexdigest()), sample=new)
    with np.load(target, allow_pickle=False) as archive:
        same = (set(observed) == set(archive.files) and all(
            observed[k].dtype == archive[k].dtype and observed[k].shape == archive[k].shape
            and observed[k].tobytes() == archive[k].tobytes() for k in archive.files))
    rows, differences = [], []
    for i, side in enumerate(sides):
        group = gs.display_roster(side)
        for j in range(len(group)):
            row = gs.goalie_row(group, law, i, j)
            rows.append(row)
            key = f"{gu.SIDES[i]}-{row['player_id'] or 0}"
            stats = {m: gs.goalie_row(group, law, i, j, m)[m] for m in gu.METRICS}
            signature = saved["objects"][key]
            packed = gu.metric_bytes(root, game_id, version, signature)
            if _stats_signature(json.loads(gzip.decompress(packed))) != _stats_signature(stats):
                differences.append(key)
    gu.validate_rows(rows)
    return dict(goalie_rows=digest(rows) == digest(saved["goalies"]), goalie_law_differences=differences,
                goalie_samples=same, goalie_scenarios=len(observed["sog"]), goalie_model=proof["seal"])


def replay(root, game, receipt, status):
    start = perf_counter()
    parent = Reader(root, calendar={}, index={}).object(receipt)
    require(parent["information_mode"] == "prospective" and parent["identity"]["game_id"] == game["game_id"]
            and gu.identity(parent) == gu.identity(dict(identity=game))
            and parent["elo_adjustment"]["effective_alpha"] == 0, "INVALID_REPLAY_CONTEXT")
    doc = read_json(_check_file(root, parent["calculation_recipe"]))
    validate(doc, parent)
    task = doc["task"]
    require(digest({k: v for k, v in task.items() if k != "proof"}) == task["proof"], "INVALID_TASK_PROOF")
    for item in task["allow"].values():
        _check_file(root, item)
    with threadpool_limits(limits=1):
        value = project(root, doc)
        for field in ("model_seconds", "total_seconds"):
            del value["calculation"][field]
        changed = [key for key, data in value.items() if digest(data) != digest(parent[key])]
        comparisons = _replay_goalies(root, parent, doc, value["forecast"]["score_pair"]["probabilities"], status)
    ok = not changed and comparisons["goalie_samples"] and comparisons["goalie_rows"] and not comparisons["goalie_law_differences"]
    return dict(ok=ok, game_id=game["game_id"], release_id=receipt["release_id"],
                cutoff=doc["information_cutoff"], as_of=doc["as_of"], seed=task["seed"],
                scenarios=value["calculation"]["scenarios"], personal_sha256=digest(value),
                direct=doc["direct_fit_sha256"], input_sha256=task["proof"],
                personal_differences=changed, seconds=perf_counter() - start, **comparisons)


# Проверка исходных данных и времени начала матча перед публикацией
def new_job(index, row, detail, policy, history, target):
    game = row["game"]
    game_id = str(game["game_id"])
    at = now_utc()
    require(detail.package is not None, f"{detail.status} {detail.resource}")
    require(detail.package["mode"] == "prospective", "NOT_PROSPECTIVE")
    adjustment = request(policy, game, detail.package, history.for_release(game, detail.package))
    require(adjustment["alpha"] == 0, "UNAPPROVED_ELO_WEIGHT")
    entry = deepcopy(index["games"].get(game_id, dict(jobs={}, published=[], revisions={}, target={})))
    rev = revision(game)
    entry.update(state="ELIGIBLE", active_revision=rev)
    first = row.get("first_seen") or row["at"]
    entry["revisions"].setdefault(rev, dict(first_seen=first, identity={k: game.get(k) for k in IDENTITY}))
    # Каждой попытке даём свой ключ, чтобы связать прогнозы
    # вратарей с нужным выпуском
    key = digest([target, detail.fingerprint, adjustment, at.isoformat()])
    job = worker._job(entry, game, "detail", rev, key, max(instant(first), instant(detail.available_at)),
                      now_utc, method=METHOD)
    compact = {side: dict(sha256=p["sha256"], known_at=p["known_at"],
                          team_history_count=len(p["team_games"]), candidate_count=len(p["candidates"]))
               for side, p in detail.context.items()}
    job.update(attempts=1, last_attempt_at=at.isoformat(), prepared_key=detail.fingerprint,
               input_status=detail.status, input_checked_at=at.isoformat(), input_context=compact,
               elo_request=adjustment, refresh_signature=target,
               expected_players={side: len(players) for side, players in
                                 detail.package["expected_roster"]["players"].items()})
    return entry, job


def _stage(pool, root, subset, index, calendar, inputs, history, policy, desired, errors, channel, workers):
    staged, evidence, work = [], {}, {}
    for game_id in subset:
        row = calendar["games"][game_id]
        game = row["game"]
        try:
            require(classify(game, now_utc()) == "ELIGIBLE", "MATCH_STARTED")
            detail = inputs.for_game(game)
            entry, job = new_job(index, row, detail, policy, history, desired[game_id])
            # Для расчёта вратарей берём только расписание участвующих команд
            teams = {game["home"], game["away"]}
            fixtures = {"games": {key: item for key, item in calendar["games"].items()
                                    if teams.intersection((item["game"]["home"], item["game"]["away"]))}}
            future = pool.submit(calculate, root, game, job, detail, fixtures)
            work[future] = game_id, entry, job, detail.package
        except Exception as exc:
            errors[game_id] = str(exc)
    for future in completed(work, channel, workers):
        game_id, entry, job, package = work[future]
        try:
            data = future.result()
            job.update(calculated_at=data["calculated_at"], goalie_seal=data["seal"],
                       goalie_sha256=data["goalie_sha256"],
                       resources=dict(worker_seconds=data["elapsed"], numerical_threads=1))
            linked = data["linked"] | dict(guard=data["guard"], package=package)
            staged.append((game_id, job, linked))
            evidence[game_id] = (entry, data["goalie_sha256"])
        except Exception as exc:
            errors[game_id] = f"{type(exc).__name__}: {exc}"
    return staged, evidence


def selected_entry(entry, job):
    # Оставляем один активный выпуск с проверенным прогнозом вратарей
    key = job["key"]
    rev = job["revision"]
    return dict(state=entry["state"], active_revision=rev, revisions={rev: entry["revisions"][rev]},
                jobs={key: job}, target={"detail": key}, published=[key])


def _commit(root, state_path, ledger, index, status, staged, evidence, money, policy,
            desired, finals, errors, *, versions=None):
    authority = load_calendar(root)
    now = now_utc()
    frame = final_games(authority, now.astimezone(LEAGUE_ZONE).date().isoformat())
    pending = []
    previous = {}
    for game_id, job, linked in staged:
        teams = desired[game_id]["teams"]
        if any(finals.get(t) != frame.get(t) for t in teams):
            errors[game_id] = "MODEL_OR_TEAM_RESULTS_CHANGED_DURING_CALCULATION"
            continue
        # Запоминаем текущий указатель до подтверждения замены
        previous[game_id] = index["games"].get(game_id)
        index["games"][game_id] = evidence[game_id][0]
        pending.append((game_id, job, linked))
    if not pending:
        return {}
    # Под блокировкой сверяем расписание, время начала и исходные файлы.
    # Если данные изменились или матч начался, пропускаем публикацию
    worker._checkpoint(root, root / STORE, index, pending, authority, money, now_utc)
    accepted = {}
    for game_id, job, linked in pending:
        version = linked["detail"]
        if job.get("receipt", {}).get("release_id") != version:
            errors[game_id] = job.get("error") or job.get("terminal_reason") or job["status"]
            if previous[game_id] is None:
                index["games"].pop(game_id, None)
            else:
                index["games"][game_id] = previous[game_id]
            continue
        game = authority["games"][game_id]["game"]
        row, sidecar = evidence[game_id]
        row = index["games"][game_id] = selected_entry(row, job)
        key = digest([row["published"], row["target"], policy.version, gu.identity(dict(identity=game))])
        status[game_id] = dict(signature=key, version=version, status="READY",
                           at=now_utc().isoformat(), legacy=False, sha256=sidecar)
        ledger[game_id] = desired[game_id] | {"release_id": version}
        if versions is not None:
            ledger[game_id]["sources"] = source_versions(game, versions)
        accepted[game_id] = version
    # Старые записи убираем из индекса после фиксации новых
    worker.write_with_retry(atomic_write,root / STORE / "current.json", json_bytes(index))
    if accepted:
        atomic_write(root / gu.ROOT / "status.json", json_bytes(status))
        atomic_write(state_path, json_bytes(ledger))
        # Снимаем выпуск с очереди после сохранения прогноза вратарей
        for game_id, key in accepted.items():
            (root / gu.ROOT / "queue" / f"{game_id}-{key}.json").unlink(missing_ok=True)
        retain_current(root, accepted)
    return accepted


def apply(root, args, state_path, ledger, calendar, games, index, status,
          profiles, keys, finals, year, changes, pool_factory, *, versions=None):
    errors, warnings, output = {}, {}, {}
    clock = now_utc()
    selected = {}
    for game_id in changes:
        fixture = calendar["games"][game_id]
        if not worker._fresh(calendar, game_id, fixture, clock):
            errors[game_id] = "SCHEDULE_REVISION_NOT_VERIFIED"
        elif fixture["game"]["season"] != year:
            errors[game_id] = "NO_ADMITTED_SEASON"
        elif "NO_TEAM_PROFILE" in changes[game_id]:
            errors[game_id] = "NO_TEAM_PROFILE"
        else:
            selected[game_id] = fixture
    if not selected:
        return dict(ok=not errors, published=0, errors=errors)
    money = (root / "data/moneypuck/current.json").read_bytes()
    start = perf_counter()
    prepared = pregame.prepare_live(root, calendar | {"games": selected}, profiles,
                                         at=clock, installed_only=True)
    errors.update({str(game_id): entry for game_id, entry in prepared["blocked"].items()})
    valid = [game_id for game_id in selected if game_id not in errors]
    if not valid:
        return dict(ok=False, published=0, errors=errors)
    try:
        activity_history.prepare(root, list(map(int, valid)))
    except Exception as exc:
        warnings["activity"] = str(exc)
    model = model_version(root, year)
    desired = {game_id: signature(games[game_id], keys, model) for game_id in valid}
    policy = load_policy(root)
    inputs = Inputs(root, now_utc(), profiles)
    history = History(root, calendar, now_utc())
    preparation = perf_counter() - start
    width = min(args.workers, len(valid))
    workers = set()
    with pool_factory(width) as (pool, width, channel):
        for first in range(0, len(valid), 4 * width):
            batch = valid[first:first + 4 * width]
            staged, evidence = _stage(pool, root, batch, index, calendar, inputs, history, policy,
                                      desired, errors, channel, workers)
            if model_version(root, year) != model or (root / "data/moneypuck/current.json").read_bytes() != money:
                errors.update({game_id: "INPUT_REVISION_CHANGED" for game_id in valid[first:]})
                break
            output.update(_commit(root, state_path, ledger, index, status, staged, evidence,
                                  money, policy, desired, finals, errors, versions=versions))
    binding = inputs.registry["admissions"][str(year)]
    return dict(ok=not errors and len(output) == len(changes), published=len(output), releases=output,
                training_run=os.environ.get("ICE_EDGE_REPLAY_RUN") if prepared.get("game_ids") else None,
                direct_fit_sha256=binding["direct_fit"]["sha256"],
                monthly_fit_sha256=binding["team_time_fits"][0]["sha256"], monthly_cutoff=binding["month_cutoff"],
                errors=errors, warnings=warnings, workers=width, preparation_seconds=round(preparation, 3))


if __name__ == "__main__":
    raise SystemExit(main())
