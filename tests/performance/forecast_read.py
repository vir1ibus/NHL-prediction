import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import zstandard as zstd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "engine")]

from app.backend import database
from services.refresh import eligible, load_calendar, load_index, now_utc, published


def sample(limit):
    index = load_index(ROOT)
    games = eligible(load_calendar(ROOT), now_utc(), [])
    ordered = sorted(games)
    if not ordered:
        raise ValueError("Нет предстоящих матчей")
    result = []
    with database.read_session(ROOT):
        for game_id in ordered[::max(1, len(ordered) // limit)][:limit]:
            receipt = published(index, game_id, games[game_id])
            if not receipt:
                raise ValueError(f"Нет прогноза для {game_id}")
            version = receipt["release_id"]
            parts = database.signatures(ROOT, "live", version, gid=game_id)
            player = min(k for k in parts if k.startswith("player/"))
            result.append((int(game_id), version, player))
    return result


def read(rows, player):
    digest = sha256()
    start = perf_counter_ns()
    durations = []
    with database.read_session(ROOT):
        for game_id, version, name in rows:
            tick = perf_counter_ns()
            for part in (("meta", name) if player else ("summary",)):
                data = database.fetch(ROOT, "live", version, gid=game_id, part=part)
                digest.update(data)
                json.loads(zstd.ZstdDecompressor().decompress(data) if player else data)
            durations.append((perf_counter_ns() - tick) / 1e6)
    return (perf_counter_ns() - start) / 1e6, digest.hexdigest(), durations


def profile(rows, player, repeats):
    _, reference, _ = read(rows, player)
    trials = [read(rows, player) for _ in range(repeats)]
    if any(key != reference for _, key, _ in trials):
        raise ValueError("При повторном чтении изменились данные")
    times = sorted(x for _, _, values in trials for x in values)
    return dict(median_ms=round(median(t for t, _, _ in trials), 2),
                p95_ms=round(times[max(0, int(len(times) * .95) - 1)], 4), sha256=reference)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=120)
    parser.add_argument("--repeats", type=int, default=5)
    options = parser.parse_args()
    if min(options.games, options.repeats) <= 0:
        parser.error("Нужно положительное число игр и повторов")
    rows = sample(options.games)
    print(json.dumps(dict(games=len(rows), repeats=options.repeats,
                          summary=profile(rows, False, options.repeats),
                          player=profile(rows, True, options.repeats))))


if __name__ == "__main__":
    main()
