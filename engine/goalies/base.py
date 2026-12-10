import sqlite3
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from app.backend import database
from engine.compat.archive import archive_index, archived_card, save_npz
from engine.compat.roster import cpu_compatibility
from ice_engine.core.files import atomic_write, digest, json_bytes, read_json, state_lock
from ice_engine.core.state import inside
from ice_engine.forecast.runtime import engine, projection, registry
from ice_engine.forecast.score.draw import ConditionalDraw
from services import capacity
from services.releases import Scenarios
from services.releases import Reader

from . import WORK
from .samples import score_bytes

RULES = read_json(Path(__file__).with_name("protocol.json"))
SEED = RULES["seed"]
_worker = None


def initialize(project):
    global _worker
    engine.initialize_worker()
    index, reference = archive_index(project)
    _worker = project, index, reference["sha256"], registry.Sources(project)


def sample_path(project, gid, repeat=0):
    return project / WORK / "samples" / f"{gid}-{repeat}.npz"


def store_sample(path, card, matrix, size, stream, version, source):
    sample = Scenarios.draw(card, size, stream)
    arrays = dict(score=matrix, stream=stream, version=version, source=source,
                  sog=sample.team_sog.astype("int16"), goals=sample.team_goals.astype("int16"))
    for i, (keys, side) in enumerate(zip(sample.keys, sample.sides, strict=True)):
        arrays[f"ids{i}"] = np.array(keys[:-4], dtype=np.int64)
        for field in ("shots", "goals", "time", "anonymous", "budget"):
            values = side[field]
            if values.max(initial=0) > 32767 or values.min(initial=0) < 0:
                raise ValueError("Unexpected scenario support")
            arrays[field + str(i)] = values.astype("int16")
    if path is None:
        target = BytesIO()
        np.savez_compressed(target, **arrays)
        return target.getvalue()
    save_npz(path, **arrays)


def sample_archive(job):
    game_id, repeat = job
    project, index, source, sources = _worker
    size = RULES["large_scenarios"] if game_id in RULES["larger_sample_games"] else RULES["scenarios"]
    path = sample_path(project, game_id, repeat)
    with threadpool_limits(limits=1), archived_card(project, index, sources, game_id) as (card, _, _):
        store_sample(path, card, card.team[1], size, SEED + repeat, card.meta["forecast_version"], source)
    return game_id


def extra_path(project, gid):
    return project / WORK / "samples" / "event_r1" / f"{gid}.npz"


def sample_event_extension(gid):
    project, index, source, sources = _worker
    settings = RULES["event_sensitivity"]
    with threadpool_limits(limits=1), archived_card(project, index, sources, gid) as (card, _, _):
        store_sample(extra_path(project, gid), card, card.team[1], settings["scenarios"]-settings["paired_prefix"],
                     SEED+settings["extra_stream_offset"], card.meta["forecast_version"], source)
    return gid


def prepare_event_samples(project):
    index, reference = archive_index(project)
    directory = project / WORK / "samples" / "event_r1"
    with state_lock(directory, wait=False), capacity.track(project, "goalie-event-samples"):
        manifest = directory / "source.json"
        identity = dict(index=reference["sha256"], seed=SEED, rule=RULES["event_sensitivity"])
        if manifest.exists() and read_json(manifest) != identity:
            raise ValueError("Changed event sensitivity sampling plan")
        atomic_write(manifest, json_bytes(identity))
        games = sorted(g["game_id"] for g in index["calendar"].values()
                       if g["season"] in RULES["test_seasons"] and g["personal_partition"] and g["prepared_personal"])
        jobs = [game_id for game_id in games if game_id not in RULES["larger_sample_games"] and not extra_path(project, game_id).exists()]
        stats = capacity.sample(project)
        headroom = min(capacity.MEMORY_LIMIT-stats["rss_bytes"], stats["system_available_bytes"]-capacity.SYSTEM_RESERVE)
        width = min(10, capacity.MAX_PROCESSES-stats["processes"]-stats["reserved_process_slots"], headroom//(1250*2**20))
        print(f"Event sensitivity: {len(jobs)} of {len(games)} pending, {width} slots", flush=True)
        if not jobs:
            return
        if width < 1:
            raise RuntimeError("Insufficient capacity for event sensitivity")
        with ProcessPoolExecutor(max_workers=width, initializer=initialize, initargs=(project,)) as pool:
            for i, _ in enumerate(pool.map(sample_event_extension, jobs, chunksize=2), 1):
                if i % 50 == 0 or i == len(jobs):
                    now = capacity.sample(project)
                    print(f"Event sensitivity {i}/{len(jobs)}, RSS {now['rss_bytes']//2**20} MiB", flush=True)
                    if now["rss_bytes"] >= capacity.MEMORY_LIMIT or now["processes"] > capacity.MAX_PROCESSES:
                        pool.shutdown(wait=False, cancel_futures=True)
                        raise MemoryError("Goalie sampling resource budget")


def sample_live(project, release):
    game_id = release["game_id"]
    source = release["release_id"]
    saved = database.fetch(project, "live_r1", source, gid=game_id, part="sample")
    if saved is not None:
        return saved
    reference = release["calculation_recipe"]
    recipe, _ = registry.Sources(project).address(reference)
    task = read_json(recipe)["task"]
    if (task["game"]["game_id"] != game_id or task["proof"] != release["calculation"]["input_sha256"]
            or digest({k: v for k, v in task.items() if k != "proof"}) != task["proof"]):
        raise ValueError("Invalid prospective recipe")
    with threadpool_limits(limits=1):
        _, forecast = projection.bind(project, task, compatibility=cpu_compatibility())
        rate = engine.addressed(inside(project, task["rates"]["file"]), "rates", game_id)
        if max(rate["latest_fact"], rate["pregame_role_max_date"], forecast.law.issued["before"]) >= task["game"]["date"]:
            raise ValueError("Non-pregame PERSONAL input")
        card = SimpleNamespace(f=forecast, rate=rate, draw=ConditionalDraw(forecast), keys=forecast.keys)
        matrix = np.asarray(release["forecast"]["score_pair"]["probabilities"])
        size = RULES["large_scenarios"] if release["information_mode"] == "prospective" else RULES["scenarios"]
        return store_sample(None, card, matrix, size, SEED, source, source)


@lru_cache(maxsize=1)
def current_reader(project):
    engine.initialize_worker()
    return Reader(project)


def current_game(job):
    project, game_id = job
    reader = current_reader(project)
    detail = reader.full(game_id).get("detail")
    if detail is None:
        return {"gid": game_id, "status": "NO_PERSONAL"}
    version = detail["release_id"]
    if database.signature(project, "live_r1", version, gid=game_id, part="sample") is None:
        sample = sample_live(project, detail)
        database.save(project, [("live_r1", game_id, version, "sample", sample),
                                ("live_r1", game_id, version, "score", score_bytes(sample, version))])
    fixture = detail["identity"]
    return dict(gid=game_id, day=fixture["date"], season=fixture["season"], clubs=[fixture["home"], fixture["away"]],
                version=detail["release_id"], mode=detail["information_mode"], start=fixture["start_time_utc"],
                published=detail.get("issued_at"), cutoff=detail["information_cutoff"],
                elo=(detail.get("elo_adjustment") or {}).get("q_elo"), status="READY")


def prepare_current(project):
    directory = project / WORK / "current"
    with state_lock(directory, wait=False), capacity.track(project, "goalie-current"):
        reader = Reader(project)
        source = project / "data/database/calendar.sqlite"
        with closing(sqlite3.connect(source.as_uri()+"?mode=ro", uri=True)) as db:
            gids = {game_id for game_id, in db.execute("SELECT gid FROM games WHERE game_type=2 AND season=2026 AND phase='finished'")}
        for game_id, row in reader.index["games"].items():
            target = row.get("target", {}).get("detail")
            if game_id.startswith("202602") and row.get("jobs", {}).get(target, {}).get("status") == "published":
                gids.add(int(game_id))
        stats = capacity.sample(project)
        width = min(7, capacity.MAX_PROCESSES-stats["processes"]-stats["reserved_process_slots"],
                    (capacity.MEMORY_LIMIT-stats["rss_bytes"]) // (1200*2**20),
                    (stats["system_available_bytes"]-capacity.SYSTEM_RESERVE) // (1200*2**20))
        if width < 1:
            raise RuntimeError("Insufficient capacity for current games")
        records = []
        print(f"Current PERSONAL: {len(gids)} games, {width} slots", flush=True)
        with ProcessPoolExecutor(max_workers=width) as pool:
            jobs = [(project, game_id) for game_id in sorted(gids, reverse=True)]
            for row in pool.map(current_game, jobs):
                records.append(row)
                if len(records) % 50 == 0:
                    print(f"Current PERSONAL {len(records)}/{len(gids)}", flush=True)
        atomic_write(directory / "index.json", json_bytes(records))


def prepare_samples(project):
    directory = project / WORK / "samples"
    with state_lock(directory, wait=False), capacity.track(project, "goalie-research"):
        index, source = archive_index(project)
        registry_file = directory / "source.json"
        identity = {"index": source["sha256"], "seed": SEED, "size": RULES["scenarios"],
                    "large": RULES["large_scenarios"], "games": RULES["larger_sample_games"]}
        if registry_file.exists() and read_json(registry_file) != identity:
            raise ValueError("Pregame archive or sampling plan changed")
        atomic_write(registry_file, json_bytes(identity))
        games = sorted(g["game_id"] for g in index["calendar"].values()
                       if g["season"] in (2023, *RULES["test_seasons"]) and g["personal_partition"] and g["prepared_personal"])
        tasks = [(game_id, r) for game_id in RULES["larger_sample_games"] for r in (0, 1)]
        tasks.extend((game_id, 0) for game_id in games if game_id not in RULES["larger_sample_games"])
        jobs = [job for job in tasks if not sample_path(project, *job).is_file()]
        stats = capacity.sample(project)
        headroom = min(capacity.MEMORY_LIMIT - stats["rss_bytes"], stats["system_available_bytes"] - capacity.SYSTEM_RESERVE)
        width = min(10, capacity.MAX_PROCESSES - stats["processes"] - stats["reserved_process_slots"],
                    headroom // (1100 * 2**20))
        print(f"PERSONAL: {len(games)} games, {len(jobs)} pending, {width} slots", flush=True)
        if not jobs:
            return
        if width < 1:
            raise RuntimeError("Insufficient capacity for PERSONAL samples")
        with ProcessPoolExecutor(max_workers=width, initializer=initialize, initargs=(project,)) as pool:
            for i, game_id in enumerate(pool.map(sample_archive, jobs), 1):
                if i % 100 == 0 or i == len(jobs):
                    memory = capacity.sample(project)
                    print(f"PERSONAL {i}/{len(jobs)}, {game_id}, RSS {memory['rss_bytes']//2**20} MiB", flush=True)
                    if memory["rss_bytes"] >= capacity.MEMORY_LIMIT:
                        pool.shutdown(wait=False, cancel_futures=True)
                        raise MemoryError("Goalie research memory budget")
