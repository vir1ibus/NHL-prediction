import argparse
import csv
import gzip
import io
import json
import sqlite3
import sys
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from functools import lru_cache, partial
from hashlib import sha256
from itertools import groupby
from math import fsum, isclose, log
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import zstandard as zstd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "engine")]

from ice_engine.forecast.runtime.service import ObservationStore, engine

SCORES = ROOT / "app/interface/ice_edge/about_scores.json"
SHOTS = "PLAYER_SOG"
TIME = "PLAYER_POSITIVE_REG_SECONDS"
RESULT = "REGULATION_WDL"
SIDES = ("HOME", "AWAY")
MODEL = "DRAW_GOAL_PERSONAL"
SEASONS = (2024, 2025)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def recent_time(history):
    return average(history[-5:]) if history else 1000


def average(values):
    return fsum(values) / len(values)


# Берём карточки из SQLite, проверяем версию
# и целостность разделов
@lru_cache(maxsize=1)
def archive():
    path = ROOT / "data/database/forecasts.sqlite"
    return sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)


def cards(gid):
    decompress = zstd.ZstdDecompressor().decompress
    for part, version, checksum, payload in archive().execute(
            "SELECT part, version, sha256, payload FROM forecasts "
            "WHERE game_id=? AND kind='personal' AND (part='meta' OR part LIKE 'player/%')", (gid,)):
        require(sha256(payload).hexdigest() == checksum, (gid, part, "checksum"))
        yield part, version, json.loads(decompress(payload))


# Сохраняем ошибку на уровне одного наблюдения,
# чтобы вес матча не зависел от числа игроков
def point_errors(dist, observed):
    f = np.asarray(dist["cdf"])
    require(dist["displayed_support"] == [0, len(f) - 1] and observed >= 0, "support")
    loss = np.square(f[:observed]).sum() + np.square(1 - f[observed:]).sum() + max(0, observed - len(f))
    return [float(loss), abs(dist["median"] - observed), abs(dist["mean"] - observed)]


def score_game(item):
    game_id, labels = item
    by_player = {f"player/{SIDES[side]}/{player_id}": (player_id, {}) for task in ("shots", "time")
                 for side, player_id, _ in labels.get(task, [])}
    for task in ("shots", "time"):
        for side, player_id, value in labels.get(task, []):
            by_player[f"player/{SIDES[side]}/{player_id}"][1][task] = value
    meta, versions = None, set()
    points = {"shots": [], "time": []}
    for part, version, row in cards(game_id):
        versions.add(version)
        if part == "meta":
            meta = row
        elif part in by_player:
            player_id, targets = by_player[part]
            require(player_id == row["player_id"] and part == f"player/{row['side']}/{player_id}", (game_id, player_id))
            for key, observed in targets.items():
                dist = row["shots"] if key == "shots" else row["time"]["conditional"]
                if dist and dist.get("cdf"):
                    points[key].append([player_id, observed, *point_errors(dist, observed)])
    require(meta and versions == {meta["release_id"]} and meta["model"] == MODEL and
            meta["game_id"] == game_id and meta["identity"]["date"] == labels["date"] and
            (meta["identity"]["home"], meta["identity"]["away"]) == tuple(labels["clubs"]), (game_id, "meta"))
    return game_id, dict(points=points, chances=meta["probabilities"], law=meta["context"]["law_id"])


# Берём маски и результаты из тех же источников,
# что и при первой проверке
def panel():
    store = ObservationStore(ROOT, ROOT / "models/training/serving/observations.json")
    index = store.data()
    snapshots = {}
    with closing(sqlite3.connect((ROOT / "data/database/calendar.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
        teams = {g: (h, a) for g, h, a in db.execute("SELECT gid, home, away FROM games WHERE season BETWEEN 2023 AND 2025")}
    for entry, info in index["games"].items():
        game_id = int(entry)
        if game_id // 1000000 not in (2023, *SEASONS):
            continue
        label = index["banks"][info["label_partition"]]
        path, _ = store.sources.address(label)
        stock = engine.addressed(path, "labels", game_id)
        require(stock["game_id"] == game_id and len(set(teams[game_id])) == 2, game_id)
        groups = stock["groups"]
        goals = groups["TEAM_GOAL_PAIR"]["VALID_V2"]
        snapshots[game_id] = dict(date=stock["date"], clubs=teams[game_id],
                              goals=[r[2] for r in goals], time=groups[TIME]["VALID_V2"],
                              shots=groups[SHOTS]["VALID_V2"], masks={
                                  "shots": stock["hashes"][SHOTS]["VALID_V2"],
                                  "result": stock["hashes"]["TEAM_GOAL_PAIR"]["VALID_V2"]})
    return snapshots


def losses():
    groups = {("shots", "value"): (SHOTS, MODEL, "VALID_V2", "CRPS"),
              ("shots", "point"): (SHOTS, "B0_PLAYER", "VALID_V2", "MAE_MEDIAN"),
              ("shots", "median"): (SHOTS, MODEL, "VALID_V2", "MAE_MEDIAN"),
              ("time", "value"): (TIME, MODEL, "COMMON_UNCHANGED", "CRPS"),
              ("result", "value"): (RESULT, MODEL, "VALID_V2", "NLL")}
    lookup = {spec: key for key, spec in groups.items()}
    result = {key: {} for key in groups}
    with ZipFile(ROOT / "tests/evidence/personal.zip") as source:
        payload = source.read("match_losses.csv.gz")
        checks = json.loads(source.read("manifest.json"))["output_sha256"]
        require(sha256(payload).hexdigest() == checks["evidence/match_losses.csv.gz"], "match_losses")
    for row in csv.DictReader(io.TextIOWrapper(gzip.GzipFile(fileobj=io.BytesIO(payload)), encoding="utf-8-sig")):
        key = lookup.get((row["target"], row["method"], row["old_cohort"], row["metric"]))
        if key and int(row["season"]) in SEASONS:
            game_id = int(row["game_id"])
            require(row["status"] == "OK" and game_id not in result[key], (key, game_id))
            result[key][game_id] = row
    return result


def winner(clubs, goals):
    return clubs[0] if goals[0] > goals[1] else clubs[1] if goals[1] > goals[0] else "draw"


# Учитываем нулевые броски только при подтверждённом участии игрока
def player_shots():
    path = ROOT / "data/database/moneypuck.sqlite"
    games = {}
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        for game_id, player_id in db.execute("""SELECT game_id, player_id FROM skaters
                WHERE season BETWEEN 2023 AND 2025 AND situation='all' AND toi_seconds>0"""):
            games.setdefault(game_id, {})[player_id] = 0
        observed = set()
        for game_id, player_id, n in db.execute("""SELECT game_id, player_id, sum(sog) FROM shots
                WHERE season BETWEEN 2023 AND 2025 AND period BETWEEN 1 AND 3 GROUP BY game_id, player_id"""):
            observed.add(game_id)
            if player_id in games.get(game_id, {}):
                games[game_id][player_id] = n
    require(set(games) <= observed, "missing shot data")
    return games


def form(club, outcome):
    return "draw" if outcome == "draw" else "win" if outcome == club else "loss"


def _outcome_chance(outcome, club, history):
    recent = (history or [])[-5:]
    return (1 + recent.count(form(club, outcome))) / (3 + len(recent))


def result_loss(clubs, outcome, chances, home, away):
    selected = dict(zip((*clubs, "draw"), ("home_win", "away_win", "draw")))[outcome]

    # Для победы хозяев учитываем их победы и поражения гостей

    probability = (_outcome_chance(outcome, clubs[0], home) + _outcome_chance(outcome, clubs[1], away)) / 2
    return -log(chances[selected]), -log(probability)


def validate(row, estimate, date, count):
    require(row["date"] == date and int(row["n"]) == count and
            isclose(float(row["loss"]), estimate, rel_tol=0, abs_tol=1e-8),
            (row["game_id"], row["target"], row["loss"], estimate, count))


# Начинаем историю на сезон раньше. Сначала оцениваем все матчи
# одного дня, затем добавляем их в историю
def summarize(snapshots, scored, checks):
    forms, ice, shots = {}, {}, {}
    played = player_shots()
    total, count = 0, 0
    samples = {k: [] for k in ("shots", "time", "result")}
    missing = {k: 0 for k in ("shots", "time", "result")}
    ordered = sorted(snapshots, key=lambda g: (snapshots[g]["date"], g))
    for day, same_day in groupby(ordered, key=lambda g: snapshots[g]["date"]):
        games = list(same_day)
        for game_id in games:
            if game_id // 1000000 not in SEASONS:
                continue
            data, actual = scored[game_id], snapshots[game_id]
            clubs = actual["clubs"]
            for key, sample in samples.items():
                reference = checks[key, "value"].get(game_id)
                if reference is None:
                    continue
                require(data["law"] == reference["forecast_version"], (game_id, "law"))
                if key != "time":
                    require(actual["masks"][key] == reference["mask"], (game_id, key, "mask"))
                if key == "result":
                    home, away = (forms.get(c) for c in clubs)
                    missing[key] += int(not home or not away)
                    score, base = result_loss(clubs, winner(clubs, actual["goals"]), data["chances"], home, away)
                    validate(reference, score, day, 1)
                    sample.append((1, score, base))
                    continue
                points = data["points"][key]
                score, median, mean = (average([p[i] for p in points]) for i in (2, 3, 4))
                validate(reference, score, day, len(points))
                if key == "shots":
                    point, middle = (checks[key, k][game_id] for k in ("point", "median"))
                    require(point["mask"] == middle["mask"] == reference["mask"] and
                            point["date"] == day and int(point["n"]) == len(points), (game_id, "shots"))
                    validate(middle, median, day, len(points))
                    missing[key] += sum(player_id not in shots for player_id, *_ in points)
                    base = average([abs(observed - (average(shots[player_id]) if player_id in shots else total / count))
                                    for player_id, observed, *_ in points])
                else:
                    # Если истории нет, делим 60 минут пяти полевых позиций
                    # между 18 игроками
                    missing[key] += sum(player_id not in ice for player_id, *_ in points)
                    base = average([abs(observed - recent_time(ice.get(player_id))) for player_id, observed, *_ in points])
                sample.append((len(points), score, base, median, mean))
        for game_id in games:
            actual = snapshots[game_id]
            clubs = actual["clubs"]
            if actual["goals"]:
                outcome = winner(clubs, actual["goals"])
                for club in clubs:
                    forms[club] = [*forms.get(club, [])[-4:], form(club, outcome)]
            for player_id, attempts in played[game_id].items():
                shots[player_id] = [*shots.get(player_id, [])[-4:], attempts]
                total += attempts
                count += 1
            for _, player_id, seconds in actual["time"]:
                require(0 < seconds <= 3600, (game_id, player_id))
                ice[player_id] = [*ice.get(player_id, [])[-4:], seconds]

    scores = {}
    for key, sample in samples.items():
        require(len(sample) == len(checks[key, "value"]) > 0, (key, "games"))
        scores[key] = dict(games=len(sample), observations=sum(r[0] for r in sample))
        for name, column in zip(("value", "base", "median", "mean"), list(zip(*sample))[1:]):
            scores[key][name] = round(average(column), 10)
        if key in missing:
            scores[key]["fallback"] = missing[key]
    published = json.loads((ROOT / "models/training/serving/evaluation.json").read_bytes())["published"]
    return dict(seasons=list(SEASONS), evaluation=published["evaluation_identity.json"]["evaluation"], metrics=scores)


def _baseline_score(hist, tot, cnt, k, p):
    h = hist[k, p]
    return (average(h) if h else tot[k] / cnt[k]), len(h)


def _add_score(baseline, out, k, g, values, loss):
    errs = []
    sizes = []
    for p, y in values:
        v, n = baseline(k, p)
        errs.append(abs(v - y))
        sizes.append(n)
    out[k].append((g, len(values), float(loss), average(errs), sizes.count(0)))


def additional_scores(records):
    keys = ["PLAYER_GOALS", "TEAM_SOG", "TEAM_GOALS"]

    with ZipFile(ROOT / "tests/evidence/personal.zip") as archive:
        rows = csv.DictReader(io.TextIOWrapper(gzip.GzipFile(fileobj=archive.open("match_losses.csv.gz"))))
        reference = {
            (int(score_record["game_id"]), score_record["target"]): score_record
            for score_record in rows
            if score_record["method"] == MODEL
            and score_record["metric"] == "CRPS"
            and int(score_record["season"]) in SEASONS
            and score_record["target"] in keys
            and score_record["old_cohort"] == "VALID_V2"
            and score_record["status"] == "OK"
        }
    with ZipFile(ROOT / "tests/evidence/goalies.zip") as archive:
        gs = {score_record["gid"]: score_record for score_record in map(json.loads, gzip.GzipFile(fileobj=archive.open("scores.jsonl.gz")))}
    with gzip.open(ROOT / "models/goalies/baseline/facts.jsonl.gz") as f:
        facts = {score_record["gid"]: score_record for score_record in map(json.loads, f) if score_record["season"] >= 2023}
    with closing(
        sqlite3.connect((ROOT / "data/database/moneypuck.sqlite").as_uri() + "?mode=ro", uri=True)
    ) as connection:
        played = defaultdict(dict)
        for game_id, skater_id in connection.execute(
            "select game_id,player_id from skaters where situation='all' and season between 2023 and 2025 and toi_seconds>0"
        ):
            played[game_id][skater_id] = 0
        for game_id, skater_id, n in connection.execute(
            "select game_id,player_id,sum(goals) from shots where season between 2023 and 2025 and period between 1 and 3 group by game_id,player_id"
        ):
            if skater_id in played.get(game_id, {}):
                played[game_id][skater_id] = n
    store = ObservationStore(ROOT, ROOT / "models/training/serving/observations.json")
    idx = store.data()
    hist = defaultdict(lambda: deque(maxlen=5))
    tot = defaultdict(float)
    cnt = defaultdict(int)
    out = defaultdict(list)

    baseline = partial(_baseline_score, hist, tot, cnt)

    for day, it in groupby(
        sorted(records, key=lambda g: records[g]["date"]), key=lambda g: records[g]["date"]
    ):
        updates = []
        for game_id in it:
            label = idx["banks"][idx["games"][str(game_id)]["label_partition"]]
            stock = engine.addressed(store.sources.address(label)[0], "labels", game_id)
            require(stock["date"] == day, game_id)
            for metric_key in keys:
                vals = stock["groups"][metric_key]["VALID_V2"]
                data = [
                    (player_id if metric_key == "PLAYER_GOALS" else records[game_id]["clubs"][side], y) for side, player_id, y in vals
                ]
                if (game_id, metric_key) in reference:
                    score_record = reference[game_id, metric_key]
                    require(
                        int(score_record["n"]) == len(data)
                        and score_record["mask"] == stock["hashes"][metric_key]["VALID_V2"]
                        and score_record["date"] == day,
                        (game_id, metric_key),
                    )
                    _add_score(baseline, out, metric_key, game_id, data, score_record["loss"])
                updates.extend((metric_key, entity_id, y) for entity_id, y in (played[game_id].items() if metric_key == "PLAYER_GOALS" else data))
            if game_id not in facts:
                require(game_id not in gs, game_id)
                continue
            game = facts[game_id]
            require(game["day"] == day, game_id)
            saves = {
                (side, player_data["id"]): player_data["saves"]
                for side, side_data in enumerate(game["sides"])
                for player_data in side_data["players"]
                if player_data["played"] == 1 and player_data["saves"] is not None
            }
            if game_id in gs:
                score_record = gs[game_id]
                data = [
                    (player_id, saves[i, player_id])
                    for i, player_id, metric, active, _ in score_record["masks"]
                    if metric == "saves" and active == 1
                ]
                field = "played.saves.crps"
                require(len(data) == score_record["n"].get(field, 0), game_id)
                if data:
                    _add_score(baseline, out, "saves", game_id, data, score_record["losses"][field])
            updates.extend(("saves", player_id, y) for (_, player_id), y in saves.items())
        # Обновляем историю после обработки всех матчей дня
        for metric_key, entity_id, y in updates:
            hist[metric_key, entity_id].append(y)
            tot[metric_key] += y
            cnt[metric_key] += 1
    require(sum(len(out[metric_key]) for metric_key in keys) == len(reference), "INCOMPLETE_LABELS")
    scores = {}
    for metric_key, name in zip([*keys, "saves"], ["player_goals", "team_shots", "team_goals", "saves"]):
        rows = out[metric_key]
        scores[name] = dict(
            games=len(rows),
            observations=sum(score_record[1] for score_record in rows),
            value=round(average([score_record[2] for score_record in rows]), 10),
            base=round(average([score_record[3] for score_record in rows]), 10),
            fallback=sum(score_record[4] for score_record in rows),
        )
    scores["saves"]["sample"] = "played"
    return scores


def calculate():
    snapshots = panel()
    tasks = [(g, r) for g, r in sorted(snapshots.items()) if g // 1000000 in SEASONS]
    with ProcessPoolExecutor(max_workers=4) as pool:
        scored = dict(pool.map(score_game, tasks, chunksize=8))
    result = summarize(snapshots, scored, losses())
    result["metrics"].update(additional_scores(snapshots))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="Сохранить проверенные значения для интерфейса")
    args = parser.parse_args()
    result = calculate()
    if args.write:
        SCORES.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    else:
        require(json.loads(SCORES.read_bytes()) == result, "INTERFACE_METRICS_CHANGED")
    print(json.dumps(result, indent=2))
