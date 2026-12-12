import gzip
import json
import re
from functools import lru_cache
from math import isfinite
from pathlib import Path

from ice_engine.core.files import digest, file_hash, input_hash, input_path, read_json
from ice_engine.core.state import inside
from ice_engine.forecast.direct import contract as direct_spec
from ice_engine.forecast.runtime import contract
from ice_engine.forecast.score import goals as anchor
from ice_engine.team.partitions import documents

REGISTER = "data/forecasts/upcoming/detail_inputs/current.json"


FROZEN_MONTHS = f"{direct_spec.PARENT_ROOT}/evidence/forecast_manifest.json"


FEATURE_VERSION = digest(list(direct_spec.FEATURES))


APPROVED = {"scope": contract.SCOPE, "parameter_version": contract.PARAMETER,
            "law_version": contract.LAWS["PERSONAL"], "implementation_version": contract.r11.OPTIMIZED,
            "numerical_version": contract.r11.NUMERICAL, "feature_version": FEATURE_VERSION}


class InputError(ValueError):
    def __init__(self, code, resource, *, retry=False):
        super().__init__(code)
        self.code, self.resource, self.retry = code, resource, retry


@lru_cache(maxsize=16)
def inspect_direct(path, sha256):
    if file_hash(path) != sha256:
        raise InputError("DIRECT_FIT_HASH_MISMATCH", str(path.name))
    data, = documents(path, "fit")
    tree = data["tree"]
    return {k: data[k] for k in ("season", "training_season", "variant", "cohort", "min_day", "max_day",
                               "game_count", "coordinate_count", "q")} | {
        "schema": tree["schema"], "features": tree["features"], "sklearn": tree["sklearn"]}


def matches_direct(fit, season):
    return (fit["season"] == season and fit["training_season"] == season - 1
            and fit["variant"] == anchor.DIRECT and fit["schema"] == "hgb_numeric_tree_1"
            and fit["cohort"] == "VALID_V2" and fit["features"] == list(direct_spec.FEATURES)
            and fit["max_day"] < f"{season}-08-01" and 0 < fit["q"] < 1)


# Проверяем условия допуска и сохраняем возможность отката
WORK = Path("runtime/training")
METRICS = {"direct": {"CRPS", "PERSONAL_NLL", "MAE_MEDIAN"},
           "team": {"shots_mae", "goals_mae"}, "time": {"seconds_mae"},
           "goalies": {"start_nll", "relief_nll", "score_nll"}}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def reference(root, path):
    return dict(file=path.relative_to(root).as_posix(), sha256=file_hash(path))


def checked(root, ref):
    path = inside(root, ref["file"])
    require(file_hash(path) == ref["sha256"], "CHANGED_WEEKLY_ARTIFACT")
    return path


def report_path(root, run):
    require(isinstance(run, str) and re.fullmatch(r"[a-f0-9]{32}", run), "INVALID_WEEKLY_ID")
    return root / WORK / "runs" / run / "report.json"


# Для приёмки параметры должны точно совпасть
# при повторном расчёте
def reproduced(root, run, original, direct_ref):
    path = report_path(root, run)
    ticket = read_json(root / WORK / "smoke.json")
    require(ticket["run"] == run and ticket["sha256"] == file_hash(path), "BAD_REPLAY_RUN")
    record = read_json(path)
    require(record["smoke"] and record["state"] == "SMOKE", "NOT_A_SMOKE_RUN")
    proof = record["production_replay"]
    require(proof["direct_fit_sha256"] == direct_ref["sha256"], "DIFFERENT_DIRECT_BANK")
    model = json.loads(gzip.decompress(checked(root, proof["predictor"]).read_bytes()))
    require(digest(model) == digest({k: original[k] for k in ("tree", "q")}) == proof["weights_sha256"],
            "DIFFERENT_DIRECT_WEIGHTS")
    return model


# У каждой модели должна улучшиться хотя бы одна метрика.
# Остальные не должны ухудшиться
def eligible(report):
    if report.get("smoke") is not False or report.get("state") != "REVIEW":
        return False
    checks = report["comparison"]
    if set(checks) != set(METRICS):
        return False
    for name, row in checks.items():
        if not row["complete"] or not row["passed"] or not row["reference"]:
            return False
        if set(row["reference"]) != METRICS[name] or set(row["candidate"]) != METRICS[name]:
            return False
        if not all(type(v) in (float, int) and isfinite(v) and v >= 0
                   for group in ("reference", "candidate") for v in row[group].values()):
            return False
        diffs = [row["candidate"][k] - v for k, v in row["reference"].items()]
        if not all(d <= 0 for d in diffs) or not any(d < 0 for d in diffs):
            return False
    return True


# Сохраняем подтверждение допуска модели для чтения прогнозов после отката
def admitted(root, run, *, verify_files=False):
    path = report_path(root, run)
    ticket = read_json(root / WORK / "approved" / (run + ".json"))
    require(ticket["run"] == run and ticket["report"] == file_hash(path), "WEEKLY_RECEIPT_MISMATCH")
    data = read_json(path)
    require(data["run"] == run and eligible(data), "NOT_APPROVED_FOR_SERVING")
    value = data["candidate"]
    if verify_files:
        for reference in (value["direct_fit"], value["monthly"]["fit"], *value["files"].values()):
            checked(root, reference)
    return value


def current(root, season):
    pointer = root / WORK / "active.json"
    if not pointer.is_file():
        return None
    state = read_json(pointer)
    if state["season"] != season:
        return None
    if not state["run"]:
        require(digest(state["baseline"]) == state["sha256"], "BAD_ROLLBACK_POINTER")
        return state["baseline"]
    active = admitted(root, state["run"], verify_files=True)
    require(active["season"] == season and digest(active) == state["sha256"], "BAD_WEEKLY_POINTER")
    return active



def checked_input(project, ref):
    p = input_path(inside(project, ref["file"]))
    if not p.is_file() or input_hash(p) != ref["sha256"]:
        raise InputError("DATED_ARCHIVE_OBJECT_UNAVAILABLE", ref["file"])
    return p
