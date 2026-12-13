import argparse
import gzip
import json
import sqlite3
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing
from hashlib import sha256
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "engine")]

from app.backend import database
from app.backend.database import connect, store
from app.backend.assembly import archive_rows
from engine.goalies import upcoming as gu
from services.releases import records
from services.refresh import COMPUTE
from services.releases import STORE, Reader
from ice_engine.core.files import read_json, state_lock


BASE = ROOT / "data/forecasts"


def sources(kind):
    if kind == "history":
        path = ROOT / "data/database/calendar.sqlite"
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            for (record,) in db.execute("SELECT receipt FROM releases ORDER BY gid"):
                reference = json.loads(record)
                yield kind, reference["game_id"], reference["release_id"], ROOT / reference["file"], reference["sha256"]
    else:
        entries = json.loads((BASE / kind / "index.json").read_bytes())
        for game_id, (version, checksum) in entries.items():
            yield kind, int(game_id), version, BASE / kind / f"{game_id}-{version}.json.gz", checksum


def unpack(item):
    kind, game_id, version, path, checksum = item
    if not path.resolve().is_relative_to(BASE):
        raise ValueError(f"Недопустимый путь {game_id}")
    content = path.read_bytes()
    if sha256(content).hexdigest() != checksum:
        raise ValueError(f"Повреждён исходный прогноз {game_id}")
    raw = gzip.decompress(content)
    try:
        return archive_rows(kind, game_id, version, raw, content)
    except Exception as exc:
        raise ValueError(f"Не удалось сохранить {game_id} ({path})") from exc


def run(args):
    with closing(connect(ROOT, write=True)) as db:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for kind in args.kind:
                start = time.monotonic()
                # По завершённым транзакциям находим первый пропуск,
                # с которого продолжим работу после сбоя
                known = set(db.execute("SELECT game_id,version FROM forecasts WHERE kind=? AND part='receipt'", (kind,)))
                tasks = [r for r in sources(kind) if (r[1], r[2]) not in known][:args.limit]
                width = args.workers * 6
                print(kind, len(tasks), "готово ранее", len(known), flush=True)
                for pos in range(0, len(tasks), width):
                    batch = list(pool.map(unpack, tasks[pos:pos+width]))
                    store(db, (r for rows in batch for r in rows))
                    if pos % (width*8) == 0 or pos + width >= len(tasks):
                        print(kind, min(pos+width,len(tasks)), round(time.monotonic()-start,1), flush=True)


# Переносим только выпуски текущего календаря из действующего реестра
def selected(entry):
    for key in entry.get("published", []):
        job = entry["jobs"][key]
        if (job["status"] == "published" and not job.get("rollback_only")
                and entry["target"].get(job["kind"]) == key):
            yield job


def load(root):
    totals = Counter()
    with ExitStack() as locks:
        # Берём блокировки в том же порядке, что и при пересчёте
        for folder in (COMPUTE, STORE, gu.ROOT):
            locks.enter_context(state_lock(root / folder, wait=False))
        reader = Reader(root, calendar={})
        path = root / gu.ROOT / "status.json"
        status = read_json(path) if path.is_file() else {}
        batch = []
        for game_id, entry in reader.index["games"].items():
            for job in selected(entry):
                info = status.get(game_id, {})
                expected = None
                if job["kind"] == "detail" and info.get("version") == job["receipt"]["release_id"]:
                    expected = info.get("sha256")
                rows = records(reader, int(game_id), job, expected, goalie_records=gu.records)
                batch.extend(rows)
                totals[job["kind"]] += 1
                for kind, _, _, part, _ in rows:
                    if kind == "live_r1":
                        totals[{"card": "goalies", "sample": "samples", "score": "scores"}.get(part, "metrics")] += 1
                    elif part == "summary":
                        totals["summaries"] += 1
            # Не храним в памяти все распакованные карточки одновременно
            if len(batch) >= 96:
                database.save(root, batch)
                batch.clear()
                print(game_id, dict(totals), file=sys.stderr, flush=True)
        if batch:
            database.save(root, batch)
    return dict(totals)


def arguments(argv=None):
    parser = argparse.ArgumentParser()
    modes = parser.add_subparsers(dest="source", required=True)
    modes.add_parser("live", help="Загружаем опубликованные прогнозы текущего календаря")
    sections = ["history", "personal", "goalies"]
    for mode in ("archive", "history"):
        command = modes.add_parser(mode, help="Загружаем готовые прогнозы из архива")
        command.add_argument("kind", nargs="*" if mode == "archive" else "+", metavar="раздел")
        command.add_argument("--workers", type=int, default=12, choices=range(1, 13))
        command.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    if args.source != "live":
        if any(k not in sections for k in args.kind):
            parser.error("Допустимые разделы архива — " + ", ".join(sections))
        args.kind = list(dict.fromkeys(args.kind or sections))
    return args


if __name__ == "__main__":
    args = arguments()
    if args.source in ("archive", "history"):
        run(args)
    else:
        started = perf_counter()
        result = load(ROOT)
        print(json.dumps(dict(ok=True, seconds=perf_counter() - started, **result)))
