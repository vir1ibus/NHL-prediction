import csv
import gzip
import json
import math
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "engine"), str(ROOT / "app/interface")]
from engine.goalies.scoring import aggregate
from ice_edge.about import REFERENCES, SAMPLES, comparisons
from ice_engine.core.files import digest, file_hash, read_json

EVIDENCE = ROOT / "tests/evidence"
R1 = ROOT / "models/goalies/baseline"
METHODS = ("A11_RATE_TIME", "DIRECT_V2", "DRAW_GOAL_PERSONAL")
MANIFEST_SHA = "1651e22e53de1d43e15902dbeb144e2a0c693d1480f715582dd98791322ad825"
R1_SHA = "98e81a01443f19eaf36d47b44b5a9fb9766b952477e63ba199b9e4a46243f0b3"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def equal(actual, expected, label):
    require(math.isfinite(actual) and math.isclose(actual, float(expected), rel_tol=0, abs_tol=1e-12),
            f"{label} {actual} != {expected}")


def verified(path, expected):
    require(file_hash(path) == expected, f"SHA256 {path.name}")


def files():
    verified(PERSONAL / "manifest.json", MANIFEST_SHA)
    verified(GOALIES / "SHA256.json", R1_SHA)
    main = read_json(PERSONAL / "manifest.json")
    require(main["run_id"] == "2026-12-02_f0208e129b9c44a3b2a43e1a5dbfe363", "WRONG_RUN")
    for name in ("match_losses.csv.gz", "final_scores.csv", "shot_attribution.csv"):
        verified(PERSONAL / name, main["output_sha256"]["evidence/" + name])
    hashes = read_json(GOALIES / "SHA256.json")
    for name in ("scores.jsonl.gz", "paired.csv", "calibration.csv"):
        verified(GOALIES / name, hashes["evidence/" + name])
    for name in ("metrics.csv", "checks.json", "protocol.json", "model.json",
                 "facts.jsonl.gz", "roster_timeline.jsonl.gz"):
        expected = hashes["evidence/" + name]
        if name == "protocol.json":
            with gzip.open(R1 / "protocol.json.gz", "rb") as stream:
                require(sha256(stream.read()).hexdigest() == expected, "R1_PROTOCOL_HASH")
        else:
            verified(R1 / name, expected)


def records(path):
    reader = gzip.open if path.suffix == ".gz" else open
    with reader(path, "rt", encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def eligible(row):
    return (row["target"] == "PLAYER_SOG" and row["metric"] == "CRPS"
            and row["method"] in METHODS)


# Сопоставляем три метода по одним и тем же матчам и маскам наблюдений
def shots():
    accepted = {r["method"]: r for r in records(PERSONAL / "final_scores.csv")
                if eligible(r) and r["scope"] == "RETROSPECTIVE_OUTER" and r["cohort"] == "VALID_V2"
                and r["panel"] == "FROZEN_FORECASTS_BY_TARGET"}
    require(set(accepted) == set(METHODS), "MISSING_SOG_METHOD")
    panel = defaultdict(dict)
    for row in records(PERSONAL / "match_losses.csv.gz"):
        if not eligible(row) or row["season"] not in ("2024", "2025") or row["old_cohort"] != "VALID_V2":
            continue
        method, game_id = row["method"], row["game_id"]
        require(method not in panel[game_id] and row["status"] == "OK"
                and row["forecast_version"] == accepted[method]["law_version"], f"SOG_IDENTITY {game_id}")
        panel[game_id][method] = row
    n = 0
    seasons = Counter()
    for game_id, group in panel.items():
        require(set(group) == set(METHODS), f"MISSING_SOG_PAIR {game_id}")
        mask = {(r["season"], r["date"], r["mask"], int(r["n"])) for r in group.values()}
        require(len(mask) == 1, f"UNEQUAL_SOG_MASK {game_id}")
        season, _, _, count = next(iter(mask))
        require(game_id.startswith(season + "02") and count > 0, f"SOG_POPULATION {game_id}")
        seasons[season] += 1
        n += count
    require(seasons == {"2024": 1311, "2025": 1311} and n == 116459, "SOG_DENOMINATOR")
    # Даём каждому матчу одинаковый вес независимо от числа игроков
    losses = {}
    for method, reference in accepted.items():
        require((int(reference["games"]), int(reference["coordinates"])) == (len(panel), n), "SOG_SCOPE")
        losses[method] = math.fsum(float(g[method]["loss"]) for g in panel.values()) / len(panel)
        equal(losses[method], reference["loss"], method)
    steps = {row["step"]: row for row in records(PERSONAL / "shot_attribution.csv")}
    gains = {}
    for stage, left, right in (("DIRECT_SOURCE", 0, 1), ("CONDITIONAL_RECONCILIATION", 1, 2),
                               ("COMPLETE_AGAINST_A11", 0, 2)):
        base, candidate = losses[METHODS[left]], losses[METHODS[right]]
        gain = base - candidate
        gains[stage] = gain / base
        equal(gain, steps[stage]["gain"], stage)
        equal(gain / base, steps[stage]["relative_gain"], stage)
        equal(gain / (losses[METHODS[0]] - losses[METHODS[2]]), steps[stage]["share_of_a11_to_final"], stage)
    return dict(games=len(panel), coordinates=n, crps=losses, relative_gain=gains)


def compare_table(path, observed):
    rows = list(records(path))
    require(len(rows) == len(observed), f"ROW_COUNT {path.name}")
    for saved, current in zip(rows, observed, strict=True):
        require(saved.keys() == current.keys(), f"FIELDS {path.name}")
        for key, value in current.items():
            if isinstance(value, float):
                equal(value, saved[key], f"{path.name} {key}")
            else:
                require(saved[key] == ("" if value is None else str(value)), f"{path.name} {key}")


def goalies():
    with gzip.open(R1 / "protocol.json.gz", "rb") as stream:
        proof = json.load(stream)
    checks = read_json(R1 / "checks.json")
    seal = digest({k: v for k, v in proof.items() if k not in ("seal", "frozen")})
    require(seal == proof["seal"] == checks["freeze"] == read_json(R1 / "model.json")["seal"], "R1_SEAL")
    verified(R1 / "facts.jsonl.gz", proof["observations"])
    verified(R1 / "roster_timeline.jsonl.gz", proof["roster_evidence"])
    # Проверка ошибки Брайера по вероятностям исходов
    selected = []
    with gzip.open(GOALIES / "scores.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            home, away = row["observed_score"]
            outcome = 0 if home > away else 1 if home == away else 2
            for label in ("base", "joint"):
                p = row["predictions"][label]["hda"]
                require(len(p) == 3 and all(0 <= v <= 1 for v in p), "R1_WDL")
                equal(math.fsum(p), 1.0, "R1_NORMALIZATION")
                brier = math.fsum((v - int(i == outcome)) ** 2 for i, v in enumerate(p))
                equal(brier, row["losses"][label + ".wdl_brier"], f"Brier {row['gid']}")
            selected.append({k: row[k] for k in ("gid", "day", "season", "calibration", "losses")})
    expected = {game_id for game_id in proof["fixtures"] if game_id // 1000000 in proof["rules"]["test_seasons"]}
    require({row["gid"] for row in selected} == expected and len(selected) == len(expected)
            == checks["test"] == 2624, "R1_COHORT")
    # Повторяем калибровку и парные интервалы по блокам из 14 и 28 дней
    metrics, calibration, intervals, decision = aggregate(selected)
    compare_table(R1 / "metrics.csv", metrics)
    compare_table(GOALIES / "calibration.csv", calibration)
    compare_table(GOALIES / "paired.csv", intervals)
    require(checks["status"] == "RESEARCH_ONLY" and decision["passed"] is False
            and decision["weaker_or_missing"] == checks["gate"]["weaker_or_missing"]
            and not checks["gate"]["passed"], "R1_DECISION")
    for row, saved in zip(decision["primary"], checks["gate"]["primary"], strict=True):
        for field in ("gain", "low", "high"):
            equal(row[field], saved[field], field)
    values = {row["metric"]: row["value"] for row in metrics if row["season"] == "all"}
    return dict(games=len(selected), metrics=len(metrics), intervals=len(intervals), calibration=len(calibration),
                decision=decision, base_brier=values["base.wdl_brier"], joint_brier=values["joint.wdl_brier"],
                starter_accuracy=values["start.top1"], starter_nll=values["start.nll"])


# Сверяем наборы игр, маски игроков и ошибки всех ориентиров из окна модели
def interface_scores():
    report = read_json(ROOT / "models/training/serving/evaluation.json")
    scores = comparisons(report["published"]["paired_differences.csv"])
    require(set(scores) == {"team_goals", "player_goals", "team_shots", "shots", "result", "time", "saves"}
            == set(SAMPLES) | {"saves"}, "INCOMPLETE_COMPARISONS")
    # Ориентиры из контрольных таблиц проверяем отдельно
    # от новых простых правил
    paired = {r["comparison_id"]: r for r in report["published"]["paired_differences.csv"]}
    controls = {
        "shots": {"point": ("B0_PLAYER", "MAE_MEDIAN"), "regular": ("B0_PLAYER", "CRPS"),
                  "median": ("DRAW_GOAL_PERSONAL", "MAE_MEDIAN")},
        "result": {"regular": ("DIRECT_SG_ANCHOR", "NLL"), "league": ("WDL_CLIMATE", "NLL")},
        "time": {"rate": ("A11_RATE_TIME", "CRPS"), "shape": ("SHAPE_MIX", "CRPS")}
    }
    reference = {("shots", "point"): "SOG_MAE_MEDIAN_B0_PLAYER", ("shots", "regular"): "SOG_CRPS_B0_PLAYER", ("result", "regular"): "WDL_NLL_DIRECT_SG_ANCHOR",
                 ("result", "league"): "WDL_NLL_WDL_CLIMATE", ("time", "rate"): "TIME_CRPS_A11_RATE_TIME",
                 ("time", "shape"): "TIME_CRPS_SHAPE_MIX"}
    groups = defaultdict(dict)
    for task, (target, cohort, metric) in SAMPLES.items():
        if task not in controls:
            code, method = REFERENCES[task]
            controls[task] = {}
            if task == "team_shots":
                # В архиве нет бросков ориентира по матчам,
                # поэтому сверяем общий итог со сводкой
                equal(paired[code]["reference_loss"], paired[code]["method_loss"], "TEAM_SOG_VOLUME")
            else:
                controls[task]["reference"] = (method, metric)
                reference[task, "reference"] = code
        controls[task]["value"] = ("DRAW_GOAL_PERSONAL", metric)
    for row in records(PERSONAL / "match_losses.csv.gz"):
        if row["season"] not in ("2024", "2025"):
            continue
        for task, (target, cohort, _) in SAMPLES.items():
            if row["target"] != target or row["old_cohort"] != cohort:
                continue
            for key, pair in controls[task].items():
                if pair != (row["method"], row["metric"]):
                    continue
                group = groups[task, key]
                game_id = row["game_id"]
                require(game_id not in group and row["status"] == "OK", f"DUPLICATE_OR_MISSING {task} {game_id}")
                group[game_id] = (row["date"], row["mask"], int(row["n"]), float(row["loss"]))
    for task, checks in controls.items():
        base = groups[task, "value"]
        require(len(base) == scores[task]["games"] and sum(v[2] for v in base.values()) == scores[task]["observations"],
                f"GAME_COUNT {task}")
        for key in checks:
            rows = groups[task, key]
            require(rows.keys() == base.keys() and all(rows[game_id][:3] == base[game_id][:3] for game_id in base),
                    f"DIFFERENT_OBSERVATIONS {task} {key}")
            loss = math.fsum(r[3] for r in rows.values()) / len(rows)
            if (task, key) in reference:
                equal(loss, paired[reference[task, key]]["reference_loss"], task + "/" + key)
            else:
                equal(round(loss, 10), scores[task][key], task + "/" + key)
    # Проверяем сейвы по каждому выходу на лёд, включая замены вратарей
    saved = scores["saves"]
    field = "played.saves.crps"
    played = {}
    with gzip.open(GOALIES / "scores.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            count = sum(metric == "saves" and active == 1 for _, _, metric, active, _ in row["masks"])
            require(count == row["n"].get(field, 0), f"SAVES_MASK {row['gid']}")
            if count:
                require(row["gid"] not in played, "DUPLICATE_SAVES_GAME")
                played[row["gid"]] = (count, row["losses"][field])
    require(saved["sample"] == "played" and len(played) == saved["games"] and
            sum(n for n, _ in played.values()) == saved["observations"], "SAVES_COHORT")
    equal(round(math.fsum(loss for _, loss in played.values()) / len(played), 10), saved["value"], "saves/value")
    return scores


# Распаковка проверяемых таблиц во временный каталог
def unpack(folder, group, names):
    target = folder / group
    target.mkdir()
    with ZipFile(EVIDENCE / (group + ".zip")) as source:
        for name in names:
            (target / name).write_bytes(source.read(name))
    return target


if __name__ == "__main__":
    with TemporaryDirectory(dir=ROOT) as folder:
        PERSONAL = unpack(Path(folder), "personal", (
            "manifest.json", "match_losses.csv.gz", "final_scores.csv", "shot_attribution.csv"))
        GOALIES = unpack(Path(folder), "goalies", (
            "SHA256.json", "scores.jsonl.gz", "paired.csv", "calibration.csv"))
        files()
        print(json.dumps(dict(status="PASS", player_shots=shots(), interface=interface_scores(), goalie_r1=goalies()), indent=2))
