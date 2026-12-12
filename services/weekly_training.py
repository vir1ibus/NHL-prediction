import argparse
import gzip
import json
import os
import sys
from collections import Counter
from contextlib import contextmanager
from datetime import date
from hashlib import sha256
from math import log
from pathlib import Path
from time import perf_counter
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))
if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                "NUMBA_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
        os.environ[key] = "1"


import numpy as np
from ice_engine.baselines.storage import packed
from ice_engine.core.files import (
    atomic_write,
    digest,
    file_hash,
    input_hash,
    input_path,
    json_bytes,
    read_json,
    state_lock,
    utc_now,
)
from ice_engine.core.state import inside
from ice_engine.forecast.direct import inputs
from ice_engine.forecast.direct import model as direct
from ice_engine.forecast.history import timeline
from ice_engine.recovery.store import Writer, descriptor
from ice_engine.team.partitions import PACK, documents
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from app.backend.database import read_session
from engine.goalies import OUTPUT, effect, law
from engine.goalies import learning as gl
from engine.goalies import upcoming as gu
from engine.goalies.facts import SIDES, compressed, read_rows
from engine.goalies.samples import score

from . import direct_training as seasonal
from . import fixtures as calendar
from . import pregame as live
from . import results as local
from .fixtures import LEAGUE_ZONE, instant, load_calendar, now_utc
from .model_registry import METRICS as METRICS
from .model_registry import (
    REGISTER,
    WORK,
    admitted,
    checked,
    current,
    eligible,
    reference,
    report_path,
    require,
)
from .model_registry import reproduced as reproduced
from .moneypuck import training_fact
from .pregame import load_closed


@contextmanager
def stage(report, name):
    start = perf_counter()
    try:
        yield
    finally:
        report["seconds"][name] = round(perf_counter() - start, 4)


def save_bank(root, folder, kind, day, value):
    path = folder / (kind + ".sqlite")
    spec = descriptor("weekly_" + kind, cutoff=day, inputs=digest(value))
    with Writer(path, spec, {kind: PACK}) as writer:
        packed(writer, kind, (day, 0), value)
        writer.finish(dict(cutoff=day, records=1))
    saved, = documents(path, kind)
    require(digest(value) == digest(saved), "WEEKLY_STORAGE_ROUNDTRIP")
    return reference(root, path)


# Повторное обучение действующей модели для сравнения с новой
def reproduce(root, folder, previous, fresh, report):
    ref = report["baseline"]["direct_fit"]
    original, = documents(checked(root, ref), "fit")
    ids = {x[0] for x in original["rows"]}
    train_rows = [r for r in previous + fresh if r["gid"] in ids]
    require(len(train_rows) == len(ids), "MISSING_PRODUCTION_TRAINING_ROWS")
    day = original.get("cutoff") or f"{report['season']}-08-01"
    trained = direct_fit(train_rows, report["season"], day)
    model = {k: trained[k] for k in ("tree", "q")}
    require(digest(model) == digest({k: original[k] for k in model}), "PRODUCTION_REPLAY_DIFFERENCE")
    path = folder / "predictor.json.gz"
    atomic_write(path, gzip.compress(json_bytes(model), mtime=0))
    return dict(predictor=reference(root, path), weights_sha256=digest(model),
                direct_fit_sha256=ref["sha256"], games=trained["game_count"], last=trained["max_day"],
                coordinates=trained["coordinate_count"])


def baseline(root, year, register):
    version = current(root, year)
    if version:
        return version
    row = register["admissions"][str(year)]
    require(not row.get("weekly_run"), "MISSING_ACTIVE_VERSION")
    return dict(season=year, run=None, direct_fit=row["direct_fit"], seal=gu.protocol(root)["seal"],
                monthly=dict(fit=row["team_time_fits"][0], cutoff=row["month_cutoff"],
                             max_fact_by_component=row["component_max_facts"]))


# В контрольном запуске ограничиваем число игр
# и блоков регрессии игрового времени
def team_fit(root, folder, past, at, report, fresh):
    day, year = report["cutoff"], report["season"]
    with stage(report, "history_and_features"):
        if report["smoke"]:
            runtime = root / live.WORK / "runtime"
            meta = read_json(runtime / "current.json")
            state, data = load_closed(runtime / "history.json.gz", runtime / "history.npz")
            require(meta["key"] == data["key"], "WEEKLY_CHECKPOINT_MISMATCH")
            proof = meta["proof"]
        else:
            with state_lock(root / live.WORK, wait=False):
                state, _, _, proof = live.operational_state(root, past, year, at, live._numerical_template(root), None)
        require(proof["latest_fact_day"] < day and all(row["frame"]["day"] < day for row in state.team),
                "TEAM_TRAINING_AFTER_CUTOFF")
        if report["smoke"]:
            state.team = state.team[-600:]
            state.time.blocks = state.time.blocks[-2:]
    with stage(report, "team_and_clock_comparison"):
        previous, = documents(checked(root, report["baseline"]["monthly"]["fit"]), "monthly")
        report["comparison"]["team"] = team_comparison(state.team, previous, day)
        report["comparison"]["time"] = clock_comparison(
            state.time.blocks, fresh, previous["time"], report["test_from"], day)
        # В закрытых блоках храним полные месяцы. Текущий месяц
        # восстанавливаем по датам признаков и проверенным наблюдениям
        latest = clock_block([g for g in fresh if g["day"] >= day[:7] + "-01"])
        if len(latest[1]):
            state.time.blocks.append(latest)
            state.time.latest = max(state.time.latest, max(g["day"] for g in fresh if g["clock"]))
            state.time.training = digest([state.time.training, report["current"]["sources"]])
        report["team_history"] = dict(latest_fact=proof["latest_fact_day"], matches=len(state.team),
                                      blocks=len(state.time.blocks), moneypuck=proof["moneypuck"],
                                      checkpoint=digest(proof["ready_state"]))
    with stage(report, "team_shots_goals_tempo_time"):
        fitted = live.timeline.monthly_params(state, day)
        bounds = live.dates_of_fit(fitted)
        require(all(value and value < day for value in bounds.values()) and fitted["time"]["model"] and
                fitted["team_factor"]["matches"] > 0, "INVALID_TEAM_OR_TIME_FIT")
        return dict(fit=save_bank(root, folder, "monthly", day, fitted), cutoff=day, max_fact_by_component=bounds)


def direct_models(root, folder, previous, fresh, test_day, report):
    before = previous + [x for x in fresh if x["day"] < test_day]
    after = [x for x in fresh if x["day"] >= test_day]
    year, day = report["season"], report["cutoff"]
    with stage(report, "direct_comparison"):
        original, = documents(checked(root, report["baseline"]["direct_fit"]), "fit")
        require(original["max_day"] < test_day and original["season"] == year, "OVERLAPPING_DIRECT_TRAINING")
        tested = direct_fit(before, year, test_day)
        report["comparison"]["direct"] = comparison(direct_score(after, original),
                                                       direct_score(after, tested))
        report["direct"] = dict(test_ids=[x["gid"] for x in after], trained_until=tested["max_day"],
                                test_coordinates=sum(len(x["y"]) for x in after), trial_sha256=digest(tested))
    with stage(report, "direct_refit"):
        final = direct_fit(previous + fresh, year, day)
        report["direct"].update(games=final["game_count"], coordinates=final["coordinate_count"],
                                first=final["min_day"], last=final["max_day"], export_error=final["probe_error"])
        return save_bank(root, folder, "fit", day, final)


def goalies(root, folder, fresh, test_day, report):
    day, smoke, baseline_ = report["cutoff"], report["smoke"], report["baseline"]
    with stage(report, "goalie_history"):
        games, roster, proof = goalie_history(root, day, fresh, smoke)
        slates, _ = gl.replay(games, roster)
        before = [g for g in games if g["day"] < test_day]
        after = [g for g in games if g["day"] >= test_day]
        require(before and after, "EMPTY_GOALIE_VALIDATION")
        # Выбираем матрицы по времени выпуска без отбора по результату встречи
        begin = before[-min(len(before), 380 if smoke else 1500)]["day"]
        scores = score_inputs(root, [r for r in games if r["day"] >= begin])
        report["goalies"] = dict(scores={str(k): v[2] for k, v in scores.items()},
                                 test_ids=[r["gid"] for r in after], trained_until=before[-1]["day"],
                                 source_seal=proof["seal"], last=games[-1]["day"], history_games=len(games),
                                 score_test_games=sum(r["gid"] in scores for r in after))
    with stage(report, "goalie_comparison"):
        current_model = read_json(checked(root, baseline_["files"]["model"]) if baseline_.get("run")
                            else root / OUTPUT / "model.json")
        require(current_model["seal"] == baseline_["seal"], "UNPAIRED_GOALIE_BASELINE")
        trial = goalie_fit(before, slates, scores, test_day, smoke)
        report["comparison"]["goalies"] = comparison(
            goalie_score(after, slates, scores, current_model), goalie_score(after, slates, scores, trial))
    with stage(report, "goalie_refit"):
        final = goalie_fit(games, slates, scores, day, smoke)
        workload = law.workload(games, through=report["season"])
        folder.mkdir()
        compressed(folder / "facts.jsonl.gz", games)
        compressed(folder / "roster_timeline.jsonl.gz", roster)
        atomic_write(folder / "workload.json.gz", gzip.compress(json_bytes(workload), mtime=0))
        refs = {k: reference(root, folder / f) for k, f in
                (("facts", "facts.jsonl.gz"), ("roster", "roster_timeline.jsonl.gz"), ("workload", "workload.json.gz"))}
        seal = digest([final, day, [ref["sha256"] for ref in refs.values()]])
        atomic_write(folder / "model.json", json_bytes(final | dict(seal=seal)))
        refs["model"] = reference(root, folder / "model.json")
        return dict(seal=seal, frozen=utc_now(), files=refs, observations=refs["facts"]["sha256"],
                    roster_evidence=refs["roster"]["sha256"])


def train(root, folder, at, report):
    year, day = report["season"], report["cutoff"]
    with stage(report, "pregame_features_and_observations"):
        past = calendar.load(root, year)
        register = live.read_register(root)
        report["baseline"] = baseline(root, year, register)
        fresh, games, report["current"] = current_examples(root, year, day, at, register, past)
        previous, report["previous"] = previous_examples(root, year, False)
        active_day = report["baseline"]["monthly"]["cutoff"]
        test_day = split(fresh, after=active_day if report["baseline"].get("run") else None)
        report["test_from"] = test_day
    if report["smoke"]:
        with stage(report, "production_direct_replay"):
            report["production_replay"] = reproduce(root, folder, previous, fresh, report)
        previous = [r for r in previous if r["day"][:7] == previous[-1]["day"][:7]]
    direct_models_result = direct_models(root, folder, previous, fresh, test_day, report)
    monthly = team_fit(root, folder, past, at, report, fresh)
    goalie = goalies(root, folder / "goalies", games, test_day, report)
    report["candidate"] = dict(run=report["run"], season=year, direct_fit=direct_models_result, monthly=monthly, **goalie)
    report["state"] = "SMOKE" if report["smoke"] else "REVIEW"
    if not report["smoke"] and not eligible(report):
        report["state"] = "REJECTED"


def run(root, smoke=False, as_of=None, force=False):
    start, at = perf_counter(), now_utc()
    day = at.astimezone(LEAGUE_ZONE).date()
    require(not as_of or date.fromisoformat(as_of) == day, "CURRENT_LEAGUE_DATE_REQUIRED")
    run_id = uuid4().hex
    report = dict(run=run_id, started=at.isoformat(), season=calendar.season_for(day),
                  cutoff=day.isoformat(), smoke=smoke, seconds={}, comparison={}, state="RUNNING")
    target = root / WORK / ("smoke.json" if smoke else "latest.json")
    if target.exists() and not (smoke or force):
        prior = read_json(target)
        if prior["cutoff"] == day.isoformat() and prior["state"] in {"REVIEW", "REJECTED"}:
            require(file_hash(report_path(root, prior["run"])) == prior["sha256"], "CORRUPT_REPORT")
            return prior
    path = report_path(root, run_id)
    path.parent.mkdir(parents=True)
    try:
        with threadpool_limits(limits=1):
            train(root, path.parent, at, report)
    except Exception as error:
        report.update(state="FAILED", reason=f"{type(error).__name__}: {error}")
    report.update(finished=utc_now(), elapsed_seconds=round(perf_counter() - start, 4))
    atomic_write(path, json_bytes(report, pretty=True))
    result = {k: report[k] for k in ("run", "state", "cutoff", "elapsed_seconds", "reason") if k in report}
    result.update(report=path.relative_to(root).as_posix(), sha256=file_hash(path))
    atomic_write(target, json_bytes(result))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Сравнение и допуск недельной версии ICE / EDGE")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Ограниченное обучение без допуска")
    mode.add_argument("--promote", metavar="ID", help="Допустить последнюю проверенную версию")
    mode.add_argument("--rollback", action="store_true", help="Вернуть предыдущую версию")
    parser.add_argument("--as-of", help="Проверить текущую календарную дату лиги")
    parser.add_argument("--force", action="store_true", help="Повторить обучение за эту дату в новой папке")
    args = parser.parse_args(argv)
    try:
        # Исключаем пересечение обучения и допуска с расчётом новых прогнозов
        with state_lock(ROOT / "runtime/maintenance/compute", wait=False):
            if args.promote:
                result = activate(ROOT, args.promote) | {"state": "PROMOTED"}
            elif args.rollback:
                result = rollback(ROOT) | {"state": "ROLLED_BACK"}
            else:
                result = run(ROOT, args.smoke, args.as_of, args.force)
    except Exception as error:
        result = dict(state="FAILED", reason=f"{type(error).__name__}: {error}")
    print(json.dumps(result, ensure_ascii=True))
    return int(result["state"] == "FAILED")


# Отделяем предматчевые признаки от результатов встречи
def verified(root, ref):
    path = input_path(inside(root, ref["file"]))
    require(input_hash(path) == ref["sha256"], f"CHANGED_WEEKLY_INPUT/{ref['file']}")
    return path


def example(gid, day, features, labels, source):
    data = {(side, player_id): values for side, player_id, values in features}
    require(len(data) == len(features) and len({(i, k) for i, k, _ in labels}) == len(labels),
            f"DUPLICATE_COORDINATE/{gid}")
    require(all(i in (0, 1) and type(y) is int and y >= 0 and
                len(data[i, k]) == len(direct.c.FEATURES) for i, k, y in labels), f"BAD_LABEL/{gid}")
    return dict(gid=gid, day=day, source=source,
                x=np.asarray([data[i, k] for i, k, _ in labels], dtype=float),
                y=np.asarray([y for _, _, y in labels], dtype=int), labels=digest(labels))


def previous_examples(root, year, smoke):
    parts = seasonal.training_parts(root, year, seasonal.accepted_sources(root))
    examples = []
    for month in sorted(parts)[-1 if smoke else 0:]:
        x, y = parts[month]
        for a, b in zip(documents(inside(root, x["file"]), "features"), documents(inside(root, y["file"]), "labels"), strict=True):
            game_id, day = a["game_id"], a["date"]
            require((game_id, day, a["coordinate"]) == (b["game_id"], b["date"], b["coordinate"])
                    and game_id // 1000000 == year - 1 and day < f"{year}-08-01", "WRONG_SEASON_OR_AXIS")
            labels = b["groups"][direct.SOG][direct.c.V2]
            if labels:
                examples.append(example(game_id, day, a["features"], labels, a["feature_sha256"]))
    return examples, {month: [r["sha256"] for r in pair] for month, pair in parts.items()}


# Восстанавливаем признаки из предматчевой записи,
# чтобы протокол матча не повлиял на прогноз
def named_example(root, game, ref, fact, opening, people):
    doc = read_json(verified(root, ref))
    game_id, day = game["game_id"], game["date"]
    require(doc["mode"] == "prospective" and doc["information_cutoff"] <= day and
            instant(doc["as_of"]) < instant(game["start_time_utc"]) and
            all(doc["fixture"][k] == game[k] for k in ("game_id", "date", "home", "away", "season")),
            f"BAD_WEEKLY_PREGAME/{game_id}")
    recipe = doc["task"]["recipe"]
    pre, = documents(verified(root, recipe["days"][day]), "pregame")
    require((pre["game_id"], pre["date"]) == (game_id, day), f"BAD_WEEKLY_BANK/{game_id}")
    rows, _ = inputs.feature_rows(pre["t1"], pre["docs"], pre["team_reg"], pre["coordinates"],
                                 live.fixture_of(game), opening)
    named = fact.get("named") or {}
    if not (named.get("status") == "MONEYPUCK"
            and named.get("teams") == [game["home"], game["away"]]
            and named.get("complete_shot_and_goal_authors") is True):
        return None
    axis = {(i, k) for i, k, _ in rows}
    labels = [[SIDES.index(r["side"]), r["player_id"], r["shots"]] for r in named["players"]
              if r["role"] == "SKATER" and (SIDES.index(r["side"]), r["player_id"]) in axis and r["shots"] is not None]
    if not labels:
        return None
    # Оцениваем игровое время только для подтверждённого выхода на лёд
    clock = []
    for side, roster in zip(SIDES, pre["t1"]["sides"], strict=True):
        # Двум дополнительным векторам анонимных ролей
        # не назначаем индивидуальное время
        named_features = roster["features"][:len(roster["keys"])]
        for player_id, row in zip(roster["keys"], named_features, strict=True):
            seconds = people.get((side, player_id), {}).get("time")
            if type(seconds) is int and 0 < seconds <= 3600:
                clock.append((row, seconds))
    return example(game_id, day, rows, labels, ref["sha256"]) | {"clock": clock}


# Берём сохранённые показатели вратарей за основное время
def goalie_game(root, game, fact, people):
    keepers = fact.get("keepers", [])
    if not keepers or any(r.get("played") and (r.get("time") is None or r.get("saves") is None) for r in keepers):
        return None
    sides = []
    for i, name in enumerate(SIDES):
        rows = [r | {"id": r["player_id"]} for r in keepers if r["side"] == name]
        starters = [r["id"] for r in rows if r["start"] == 1]
        if len(starters) != 1:
            return None
        # По сводке неизвестны точные интервалы игры без вратаря.
        # Состав и показатели вратарей учитываем,
        # а матч исключаем из оценки нагрузки
        sides.append(dict(players=rows, starter=starters[0], complete=False, empty_goals=None,
                          empty_clock="MASKED", empty_seconds=None))
    return dict(gid=game["game_id"], season=game["season"], day=game["date"],
                clubs=[game["home"], game["away"]], sides=sides, shots=fact["shots"],
                goals=fact["goals"], source=digest(fact))


def current_examples(root, year, cutoff, at, register, history):
    opening = min(r["game"]["date"] for r in history["games"].values())
    current_calendar = load_calendar(root)
    examples, games, origins, skipped = [], [], {}, Counter()
    for key, row in (history["games"] | current_calendar["games"]).items():
        game = row["game"]
        if (game["season"] != year or game["date"] >= cutoff or game["game_type"] != 2 or
                game["state"] not in calendar.FINAL or key not in register["inputs"]):
            continue
        fact = training_fact(root, game, at)
        if not fact:
            skipped["no_verified_fact"] += 1
            continue
        require(fact["game_id"] == game["game_id"] and fact["date"] == game["date"] and
                instant(fact["verified_at"]) <= at, "INVALID_FACT_DATE")
        input_reference = register["inputs"][key]
        people = {(p["side"], p["player_id"]):p for p in fact["named"]["players"]}
        item = named_example(root, game, input_reference, fact, opening, people)
        goalie = goalie_game(root, game, fact, people)
        if item:
            examples.append(item)
        else:
            skipped["no_named_sog"] += 1
        if goalie:
            games.append(goalie)
        else:
            skipped["no_verified_starters"] += 1
        origins[key] = dict(input=input_reference["sha256"], fact=digest(fact))
    return examples, games, dict(sources=origins, skipped=dict(skipped))


def goalie_history(root, cutoff, additions, smoke):
    evidence = gu.protocol(root)
    folder = root / OUTPUT
    history = folder / "facts.jsonl.gz"
    roster = folder / "roster_timeline.jsonl.gz"
    require(file_hash(history) == evidence["observations"] and file_hash(roster) == evidence["roster_evidence"],
            "INVALID_GOALIE_HISTORY")
    by_id = {r["gid"]: r for r in read_rows(history) if r["day"] < cutoff}
    for new in additions:
        old = by_id.get(new["gid"])
        if old is not None:
            require((old["day"], old["clubs"]) == (new["day"], new["clubs"]), "CHANGED_GOALIE_IDENTITY")
            if old["goals"] == new["goals"] and old["shots"] == new["shots"] and all(
                a["starter"] == b["starter"] for a, b in zip(old["sides"], new["sides"], strict=True)
            ):
                continue
        by_id[new["gid"]] = new
    games = sorted(by_id.values(), key=lambda r: (r["day"], r["gid"]))
    if smoke:
        # В оценку нагрузки включаем подтверждённые отрезки игры
        # без вратаря
        clocks = [g for g in games[:-1300] if any(s.get("skater_clock") for s in g["sides"])]
        games = clocks[-240:] + games[-1300:]
    dated = [r for r in read_rows(roster) if r["date"] < cutoff]
    return games, dated, evidence


# Привязываем распределение счёта к конкретному матчу и версии прогноза
def score_inputs(root, games):
    with read_session(root):
        return _score_inputs(root, games)


def _score_inputs(root, games):
    by_id = {g["gid"]: g for g in games}
    cards = {r["gid"]: r for r in read_rows(root / OUTPUT / "pregame.jsonl.gz")
             if r["gid"] in by_id and r["elo"] is not None}
    folder = root / gu.ROOT
    status = read_json(folder / "status.json")
    for game_id, game in by_id.items():
        old = status.get(str(game_id), {})
        if old.get("status") != "READY" or old.get("legacy"):
            continue
        raw = gu.card_bytes(root, game_id, old["version"])
        require(raw is not None and sha256(raw).hexdigest() == old["sha256"], "CHANGED_GOALIE_CARD")
        card = json.loads(raw)
        require(card["gid"] == game_id and card["version"] == old["version"] and
                card["cutoff"] <= game["day"] and instant(card["as_of"]) <
                instant(card["identity"]["start_time_utc"]), "INVALID_GOALIE_PARENT")
        if card["inputs"]["elo"] is not None:
            cards[game_id] = card["inputs"] | dict(day=card["identity"]["date"],
                                              clubs=[card["identity"][s] for s in ("home", "away")])
    out = {}
    for game_id, card in cards.items():
        require((card["day"], card["clubs"]) == (by_id[game_id]["day"], by_id[game_id]["clubs"]), "WRONG_SCORE_PARENT")
        source = "archive_r1" if "mode" in card else "live_r1"
        out[game_id] = (score(root, card, source), card["elo"], card["sample_sha256"])
    return out


# Сравнение моделей на одних и тех же матчах
def split(rows, after=None):
    days = sorted({r["day"] for r in rows if not after or r["day"] > after})
    require(len(days) >= 2, "NEED_TWO_NEW_DATES")
    return days[-min(14, max(1, len(days) // 4))]


def direct_fit(rows, season, cutoff):
    rows = sorted(rows, key=lambda x: (x["day"], x["gid"]))
    require(rows and all(x["day"] < cutoff for x in rows) and
            len(rows) == len({x["gid"] for x in rows}), "DIRECT_CUTOFF_OR_DUPLICATE")
    x = np.concatenate([r["x"] for r in rows])
    y = np.concatenate([r["y"] for r in rows])
    require(np.all(y >= 0) and set(np.minimum(y, 3)) == {0, 1, 2, 3}, "DIRECT_MISSING_CLASS")
    sizes = np.asarray([len(r["y"]) for r in rows])
    weight = sizes.mean() / sizes
    w = np.repeat(weight, sizes)
    excess = y >= 3
    mean_excess = np.average(y[excess] - 3, weights=w[excess])
    q = float(1 / (1 + mean_excess)) if mean_excess else .5
    # Сохраняем веса матчей, четыре класса и геометрический хвост DIRECT_V2
    model = direct.HistGradientBoostingClassifier(**direct.c.TRAINER).fit(x, np.minimum(y, 3), sample_weight=w)
    tree = direct.serialize(model)
    p = direct.Predictor(tree).predict(x[:48])
    error = float(np.max(np.abs(p - model.predict_proba(x[:48]))))
    require(error <= 1e-13, "DIRECT_EXPORT_MISMATCH")
    direct.Geometric(p, q)
    keys = [[r["gid"], r["day"], len(r["y"]), r["labels"], r["source"], float(v)]
            for r, v in zip(rows, weight, strict=True)]
    return dict(season=season, training_season=season, variant="DIRECT_V2", cohort=direct.c.V2,
                window="rolling-v1", cutoff=cutoff, tree=tree, q=q, rows=keys,
                rows_sha256=digest(keys), coordinate_count=len(y), game_count=len(keys),
                min_day=keys[0][1], max_day=keys[-1][1], probe_error=error)


def direct_score(rows, model):
    x, y = [np.concatenate([r[k] for r in rows]) for k in ("x", "y")]
    law_ = direct.Geometric(direct.Predictor(model["tree"]).predict(x), model["q"])
    values, _ = law_.scores(y)
    offsets = np.cumsum([len(r["y"]) for r in rows])[:-1]
    return {key: float(np.mean([v.mean() for v in np.split(values[key], offsets)]))
            for key in ("CRPS", "PERSONAL_NLL", "MAE_MEDIAN")}


# Сравниваем ошибки среднего числа бросков и голов на одних и тех же играх
def team_score(rows, models):
    shots, goals = [], []
    for row in rows:
        forecast = timeline.team_fit.predict(row["frame"], models["team_s"], models["team_g"], None)
        for (s, g), mu, pi in zip(row["values"], forecast["mu"], forecast["pi"], strict=True):
            if s is not None:
                shots.append(abs(mu - s))
            if g is not None:
                goals.append(abs(mu * pi - g))
    return dict(shots_mae=float(np.mean(shots)) if shots else None,
                goals_mae=float(np.mean(goals)) if goals else None)


def team_comparison(team, previous, day):
    candidates = [{"day": r["frame"]["day"]} for r in team if r["frame"]["day"] >= previous["date"]]
    if len({r["day"] for r in candidates}) < 2:
        return comparison(dict(shots_mae=None, goals_mae=None), dict(shots_mae=None, goals_mae=None))
    cutoff = split(candidates)
    test = [r for r in team if cutoff <= r["frame"]["day"] < day]
    params = {}
    for key, target in (("team_s", timeline.tc.SOG), ("team_g", timeline.tc.GOALS)):
        rows = list(timeline.team_fit.eligible(team, cutoff, target, timeline.ALLOWED_HISTORY))
        params[key] = timeline.team_fit.regression(rows, cutoff, target, allowed_roles=timeline.ALLOWED_HISTORY)
    if any(v["status"] == timeline.tc.BASE for v in params.values()):
        return comparison(team_score(test, previous), dict(shots_mae=None, goals_mae=None))
    return comparison(team_score(test, previous), team_score(test, params)) | dict(
        test_from=cutoff, games=len(test), test_ids=[r["frame"]["id"] for r in test])


def clock_block(games):
    x, y, weights = [], [], []
    for g in games:
        for features, seconds in g["clock"]:
            x.append(features)
            y.append(np.log1p(seconds))
            weights.append(1. / len(g["clock"]))
    return np.asarray(x, dtype=float), np.array(y), np.array(weights)


def _clock_score(x, y, weights, model):
    prediction = np.expm1(timeline.clock_history.predict(model, x))
    return dict(seconds_mae=float(np.average(abs(np.expm1(y) - prediction), weights=weights)))


# Настраиваем регрессию на завершённых месяцах и первых матчах текущего месяца
def clock_comparison(blocks, games, previous, test_day, day):
    month = day[:7] + "-01"
    train = clock_block([g for g in games if month <= g["day"] < test_day])
    test = [g for g in games if max(month, test_day, previous["cutoff"]) <= g["day"] < day]
    x, y, weights = clock_block(test)
    if not len(y) or not len(train[1]):
        return comparison(dict(seconds_mae=None), dict(seconds_mae=None))
    trial = timeline.clock_history.regression([*blocks, train])

    return comparison(_clock_score(x, y, weights, previous["model"]), _clock_score(x, y, weights, trial)) | dict(test_from=test_day,
        coordinates=len(y), test_ids=[g["gid"] for g in test])


def choice_nll(rows, model):
    losses = [-log(softmax(np.asarray(x) @ model["parameters"] / model.get("temperature", 1.))[j])
              for x, j in rows]
    return float(np.mean(losses)) if losses else None


def goalie_fit(games, slates, scores, cutoff, smoke):
    require(games and games[-1]["day"] < cutoff, "GOALIE_FIT_AFTER_CUTOFF")
    # Разделение периодов калибровки и проверки
    support = [g for g in games if g["gid"] in scores]
    require(len(support) >= 40, "INSUFFICIENT_R1_SCORE_INPUTS")
    tune_date = support[int(.72 * len(support))]["day"]
    before = [g for g in games if g["day"] < support[0]["day"]]
    require(len(before) >= 40, "INSUFFICIENT_R1_STARTER_HISTORY")
    fit, tuning = [], []
    for game in support:
        game_id = game["gid"]
        score_data, elo, _ = scores[game_id]
        (fit if game["day"] < tune_date else tuning).append((game, slates[game_id], score_data, elo))
    require(fit and tuning, "INSUFFICIENT_R1_SELECTION_DATES")
    result = dict(features=list(gl.FEATURES), cutoff=cutoff, last_day=games[-1]["day"],
                  rank_through=before[-1]["day"], effect_from=support[0]["day"], tune_from=tune_date)
    for key, relief in (("start", False), ("relief", True)):
        rank = list(gl.rank_examples(before, slates, relief))
        val = list(gl.rank_examples([r[0] for r in tuning], slates, relief))
        require(rank, "INSUFFICIENT_R1_CHOICE_HISTORY")
        models = [gl.fit_choice(rank, l2) for l2 in (1., 20.)]
        for m in models:
            m["tune_logloss"] = choice_nll(val, m)
        result[key + "_grid"] = models
        result[key] = min(models, key=lambda m: m["tune_logloss"]) if val else models[-1]
    temp_data = list(gl.rank_examples([r[0] for r in fit], slates, False))
    require(temp_data, "NO_R1_CALIBRATION")
    curve = {str(t): choice_nll(temp_data, result["start"] | {"temperature": t})
             for t in gl.RULES["starter_temperature"]}
    temperature = float(min(curve, key=curve.get))
    result["start"] = result["start"] | dict(temperature=temperature)
    result["effect"] = effect.select_effect(fit, tuning, result)
    # Заново оцениваем коэффициенты выбора с учётом свежих матчей
    for key, relief in (("start", False), ("relief", True)):
        result[key] = gl.fit_choice(gl.rank_examples(games, slates, relief), result[key]["penalty"])
    result["start"].update(temperature=temperature, temperature_nll=curve)
    result["sizes"] = dict(training=len(fit), tuning=len(tuning), games=len(games))
    return result


def goalie_score(games, slates, scores, model):
    result = {}
    for key, relief in (("start", False), ("relief", True)):
        val = list(gl.rank_examples(games, slates, relief))
        result[key + "_nll"] = choice_nll(val, model[key])
    score_losses = []
    for g in games:
        game_id = g["gid"]
        if game_id in scores:
            score_data, elo, _ = scores[game_id]
            e = model["effect"]
            sides = gl.starter_forecast(slates[game_id], model, e["prior"])
            estimated = law.mixture(score_data, sides, e["beta"], e["alpha"], elo, shift=e["shift"])
            score_losses.append(-log(estimated[tuple(g["goals"])]))
    result["score_nll"] = float(np.mean(score_losses)) if score_losses else None
    return result


def comparison(baseline_metrics, candidate):
    require(baseline_metrics.keys() == candidate.keys() and baseline_metrics, "DIFFERENT_COMPARISON_METRICS")
    delta = {k: candidate[k] - baseline_metrics[k] if None not in (candidate[k], baseline_metrics[k]) else None
             for k in baseline_metrics}
    complete = all(v is not None and np.isfinite(v) for v in delta.values())
    is_eligible = complete and all(v <= 0 for v in delta.values()) and any(v < 0 for v in delta.values())
    return dict(reference=baseline_metrics, candidate=candidate, delta=delta, complete=complete, passed=is_eligible)


def activate(root, run):
    path = report_path(root, run)
    latest = read_json(root / WORK / "latest.json")
    require(latest["run"] == run and latest["sha256"] == file_hash(path), "STALE_WEEKLY_RUN")
    report = read_json(path)
    require(report["run"] == run and eligible(report), "WEEKLY_COMPARISON_REJECTED")
    previous = current(root, report["season"])
    if previous:
        require(previous == report["baseline"], "WEEKLY_BASELINE_CHANGED")
    else:
        row = read_json(root / REGISTER)["admissions"][str(report["season"])]
        require(not report["baseline"].get("run") and row["direct_fit"] == report["baseline"]["direct_fit"]
                and row["team_time_fits"] == [report["baseline"]["monthly"]["fit"]], "WEEKLY_BASELINE_CHANGED")
    item = report["candidate"]
    for model_file in (item["direct_fit"], item["monthly"]["fit"], *item["files"].values()):
        checked(root, model_file)
    require(report["cutoff"] == item["monthly"]["cutoff"] and item["season"] == report["season"]
            and item["run"] == run, "INVALID_WEEKLY_BINDING")
    ticket = dict(run=run, report=file_hash(path), approved_at=utc_now())
    (root / WORK / "approved").mkdir(parents=True, exist_ok=True)
    atomic_write(root / WORK / "approved" / (run + ".json"), json_bytes(ticket))
    pointer = dict(run=run, season=report["season"], sha256=digest(item))
    atomic_write(root / WORK / "active.json", json_bytes(pointer))
    return pointer


def rollback(root):
    path = root / WORK / "active.json"
    state = read_json(path)
    require(state.get("run"), "NO_ACTIVE_CHALLENGER")
    admitted(root, state["run"])
    previous = read_json(report_path(root, state["run"]))["baseline"]
    pointer = dict(run=previous.get("run"), season=state["season"], sha256=digest(previous))
    if previous.get("run"):
        require(admitted(root, previous["run"], verify_files=True) == previous, "CHANGED_PREDECESSOR")
    else:
        checked(root, previous["direct_fit"])
        checked(root, previous["monthly"]["fit"])
        pointer["baseline"] = previous
    atomic_write(path, json_bytes(pointer))
    return pointer


if __name__ == "__main__":
    raise SystemExit(main())
