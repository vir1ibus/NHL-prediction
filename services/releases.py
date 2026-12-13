import gzip
import json
import sqlite3
from bisect import bisect_left
from collections import OrderedDict
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
from itertools import accumulate
from math import exp, expm1, isclose, isfinite, log, log1p
from pathlib import Path
from threading import RLock

import numpy as np
from ice_engine.core.files import atomic_write, digest, input_hash, input_path, json_bytes, read_json
from ice_engine.forecast.counts.scenarios import Side
from ice_engine.forecast.runtime import contract, registry
from ice_engine.forecast.runtime.contract import EVENTS, RESIDUALS
from ice_engine.forecast.runtime.projection import bind, bounded
from ice_engine.ratings import _latest_receipt, _read_receipt, _receipt_path, _receipt_paths
from ice_engine.review_models.sampling import sample_personal
from ice_engine.source_archive.api import counts
from threadpoolctl import threadpool_limits

from app.backend import database
from app.backend.assembly import restored
from app.backend.database import read_part

from . import ABSENT as MISSING_ERRORS
from .fixtures import BLOCKED, instant, load_calendar, now_utc, revision
from .model_registry import APPROVED
from .model_registry import checked_input as checked
from .outcome_policy import ABSENT, DETAIL_VERSION, METHOD, PROTOCOL, load_policy
from .score_tilt import MASS_TOL as MASS_TOL
from .score_tilt import MAX_FACTOR as MAX_FACTOR
from .score_tilt import ROUNDING as ROUNDING
from .score_tilt import RULE as RULE
from .score_tilt import ScoreTilt as ScoreTilt
from .score_tilt import conditional_elo as conditional_elo
from .score_tilt import region_mass as region_mass
from .score_tilt import regions
from .score_tilt import score_regions as score_regions
from .score_tilt import tilt_score as tilt_score
from .summary import LATE, published_summary

STORE = "data/forecasts/upcoming"


def load_index(project, store=None):
    try:
        return read_json((store if store is not None else project / STORE) / "current.json")
    except FileNotFoundError:
        return {"schema": 1, "games": {}, "updated_at": None}


def published(index, gid, game):
    row = index["games"].get(gid, {})
    job = row.get("jobs", {}).get(row.get("target", {}).get("detail"), {})
    if (job.get("status") == "published" and job.get("kind") == "detail"
            and job.get("revision") == revision(game)
            and job.get("key") in row.get("published", ()) and not job.get("ineligible_at")):
        return job.get("receipt")


SIDES = ("HOME", "AWAY")
OUTCOMES = ("home_win", "draw", "away_win")
SCOPE = "REGULATION_P1_P3"
TOL = 1e-6


def _prob(value):
    return type(value) in (float, int) and isfinite(value) and 0 <= value <= 1


def _close(a, b, tol=TOL):
    return isclose(a, b, rel_tol=0, abs_tol=tol)


def probabilities(value):
    return (isinstance(value, dict) and set(value) == set(OUTCOMES)
            and all(_prob(p) for p in value.values()) and _close(sum(value.values()), 1))


def _pmf(law, *, intervals=False):
    probabilities, cdf = law["probabilities"], law["cdf"]
    if not probabilities or len(cdf) != len(probabilities) or not all(_prob(v) for v in probabilities):
        raise ValueError("INVALID_DISCRETE_LAW")
    if law["displayed_support"] != [0, len(probabilities)-1] or any(a > b for a, b in zip(cdf, cdf[1:])) or not all(
        type(v) in (int, float) and isfinite(v) and _close(v, acc)
        for v, acc in zip(cdf, accumulate(probabilities), strict=True)
    ):
        raise ValueError("INVALID_DISCRETE_LAW")
    mass, tail = sum(probabilities), law.get("tail_mass_upper")
    if tail is None and type(law.get("scenarios")) is int and law["scenarios"] > 0:
        tail = 0
    if not _prob(tail) or mass > 1+TOL or mass + tail < 1-TOL or not _close(law["displayed_mass"], mass):
        raise ValueError("INVALID_DISCRETE_MASS")
    if intervals:
        for level in (50, 80, 95):
            expected = []
            for q in ((100-level)/200, 1-(100-level)/200):
                position = bisect_left(cdf, q)
                expected.append(position if position < len(probabilities) else None)
            if law["central_intervals"][str(level)] != expected:
                raise ValueError("INVALID_PREDICTIVE_INTERVAL")
    return probabilities


def _matrix(pair, targets, unit):
    rows = pair["probabilities"]
    if (pair["axes"] != list(SIDES) or pair["units"] != unit or not rows or not rows[0]
            or pair["displayed_shape"] != [len(rows), len(rows[0])]
            or any(len(row) != len(rows[0]) or not all(_prob(v) for v in row) for row in rows)):
        raise ValueError("INVALID_JOINT_MATRIX")
    total = sum(map(sum, rows))
    omitted, tail = pair["omitted_known_grid_mass"], pair["tail_mass_upper"]
    if not _prob(omitted) or not _prob(tail) or omitted > tail or not _close(total + omitted, 1):
        raise ValueError("INVALID_JOINT_MASS")
    if not _close(total, pair["displayed_mass"]) or len(targets) != 2:
        raise ValueError("INVALID_JOINT_MASS")
    for array, law in zip((rows, list(zip(*rows))), targets, strict=True):
        marginal = _pmf(law)
        projected = [sum(row) for row in array]
        if (len(marginal) < len(projected)
                or any(shown > actual + TOL for shown, actual in zip(projected, marginal))
                or sum(marginal) - sum(projected) > omitted + TOL):
            raise ValueError("MATRIX_MARGINAL_MISMATCH")
    return rows, omitted


def _integer_array(values):
    return all(type(x) is int and x >= 0 for x in values)


def _validate_scenarios(sample, roster):
    names = [roster[s] + list(RESIDUALS) for s in SIDES]
    n = sample["scenarios"]
    if sample["coordinate_keys"] != names or sample["scope"] != SCOPE or type(n) is not int or n < 1:
        raise ValueError("DETAIL_SCENARIO_COORDINATES")
    if len(sample["sides"]) != 2 or len(sample["team_sog"]) != n or len(sample["team_goals"]) != n:
        raise ValueError("DETAIL_SCENARIO_COUNT")
    for i, side in enumerate(sample["sides"]):
        length = len(names[i]) - len(RESIDUALS)
        if any(len(side[key]) != n for key in ("shots", "goals", "time", "anonymous", "budget", "state")):
            raise ValueError("DETAIL_SCENARIO_COUNT")
        for j, (s, g, t, a, b) in enumerate(zip(*(side[k] for k in (
            "shots", "goals", "time", "anonymous", "budget")), strict=True)):
            team_counts = sample["team_sog"][j], sample["team_goals"][j]
            if (len(s) != length + 4 or len(g) != len(s) or len(t) != length or len(a) != 18
                or not _integer_array((*s, *g, *t, *a, b, *team_counts[0], *team_counts[1]))
                or any(y > x for x, y in zip(s, g, strict=True))
                or max((*t, *a)) > 3600 or sum(t)+sum(a) != b
                or sum(x > 0 for x in (*t, *a)) > 18 or sum(s) != team_counts[0][i] or sum(g) != team_counts[1][i]
                or any(seconds == 0 and x for seconds, x in zip(t, s[:length], strict=True))
                or (sum(a) == 0 and s[-4] > 0)):
                raise ValueError("DETAIL_SCENARIO_NOT_PHYSICAL")


def _validate_point(point, *, structural=False):
    point_probability = point["probability"]
    if structural:
        if point["status"] != "STRUCTURAL_ZERO" or point_probability != 0. or point.get("upper") != 0.:
            raise ValueError("DETAIL_INVALID_STRUCTURAL_ZERO")
    elif point["status"] == "OK_LOG_ONLY":
        if point_probability is not None or not isfinite(point["log_probability"]) or point["log_probability"] >= -700:
            raise ValueError("DETAIL_INVALID_RARE_PROBABILITY")
    elif point["status"] == "NUMERICALLY_UNCERTAIN":
        if point_probability is not None or not _prob(point["upper"]) or not _prob(point["lower"]) or point["lower"] > point["upper"]:
            raise ValueError("DETAIL_INVALID_UNCERTAIN_PROBABILITY")
    elif (point["status"] != "OK" or not _prob(point_probability) or point_probability <= 0
          or not _prob(point["lower"]) or not _prob(point["upper"]) or not point["lower"] <= point_probability <= point["upper"]
          or not _close(log(point_probability), point["log_probability"], 1e-8)):
        raise ValueError("DETAIL_INVALID_POINT_PROBABILITY")


def _validate_r2(detail, score, shots):
    data = detail["forecast"]
    calculation = detail["calculation"]
    roster = detail["expected_roster"]["players"]
    if (calculation["versions"] != APPROVED or calculation["kernel_implementation"] != APPROVED["implementation_version"]
        or calculation["seed"] != 20261207 or calculation["budget"] != 32768 or calculation["scenarios"] != 65536
        or calculation["outcomes_opened"] is not False or len(set(calculation["blocks"])) != 16
        or not calculation["sources_read"] or calculation["roster_sha256"] != digest(roster)
        or len(calculation["input_sha256"]) != 64 or len(calculation["normalizer_sha256"]) != 64
        or calculation["latest_fact_date"] >= detail["information_cutoff"]
        or not detail["calculation_recipe"].get("sha256")):
        raise ValueError("DETAIL_CALCULATION_RECEIPT_MISMATCH")
    point = data["exact_score"]
    h, a = point["home"], point["away"]
    _validate_point(point)
    if (not _integer_array([h, a]) or h >= len(score) or a >= len(score[0])
        or not _close(point.get("point_estimate", point["probability"]), score[h][a], 1e-12)):
        raise ValueError("DETAIL_EXACT_SCORE_MISMATCH")
    full = data["team_joint_sog_goals"]
    joint = full["probabilities"]
    if (full["axes"] != ["HOME_SOG", "AWAY_SOG", "HOME_GOALS", "AWAY_GOALS"]
        or full["query"] != "POINTWISE_ON_IMMUTABLE_RECIPE" or full["retained_points"] != len(joint)
        or len(joint) != 3 or digest(joint) != calculation["joint_points_sha256"]):
        raise ValueError("DETAIL_JOINT_POINT_RECEIPT_MISMATCH")
    for p in joint:
        n, g = p["shots"], p["goals"]
        if len(n) != 2 or len(g) != 2 or not _integer_array(n + g):
            raise ValueError("DETAIL_INVALID_POINT_AXES")
        _validate_point(p, structural=any(y > x for x, y in zip(n, g, strict=True)))
        if p["probability"] is not None and n[0] < len(shots) and n[1] < len(shots[0]):
            if p["probability"] > shots[n[0]][n[1]] + 1e-12:
                raise ValueError("DETAIL_JOINT_POINT_EXCEEDS_MARGINAL")
    events = data["joint_events"]
    if [r["event_id"] for r in events] != list(EVENTS) or digest(events) != calculation["joint_events_sha256"]:
        raise ValueError("DETAIL_EVENT_RECEIPT_MISMATCH")
    for event in events:
        if event["definition_sha256"] != digest(event["definition_key"]) or event["definition_key"][0] != detail["game_id"]:
            raise ValueError("DETAIL_EVENT_WRONG_GAME")
        for cond in event["conditions"]:
            side = cond["side"]
            if (cond["team"] != detail["identity"][side.lower()] or
                cond["participant"] == "PLAYER" and cond["player_id"] not in roster[side]):
                raise ValueError("DETAIL_EVENT_WRONG_SIDE")
    sample = detail["scenario_check"]
    if digest(sample) != calculation["scenario_sha256"]:
        raise ValueError("DETAIL_SCENARIO_RECEIPT_MISMATCH")
    _validate_scenarios(sample, roster)


# Проверяем распределения и набор игроков, заданный до вычисления прогноза
def validate_detail(detail, outcome=None):
    data = detail["forecast"]
    shots, _ = _matrix(data["shots_pair"], data["team_sog"], "TEAM_SOG")
    score, omitted = _matrix(data["score_pair"], data["team_goals"], "TEAM_GOALS")
    if not shots or (outcome and outcome["scope"] != detail["scope"]) or detail["scope"] != SCOPE:
        raise ValueError("DETAIL_SCOPE_MISMATCH")
    wdl = data["regulation_outcomes"]["probabilities"]
    if isinstance(wdl, list) and len(wdl) == len(OUTCOMES):
        wdl = dict(zip(OUTCOMES, wdl, strict=True))
    values = {key: 0. for key in OUTCOMES}
    for home, row in enumerate(score):
        for away, value in enumerate(row):
            values["home_win" if home > away else "away_win" if home < away else "draw"] += value
    if not probabilities(wdl) or any(
        not values[key] - TOL <= wdl[key] <= values[key] + omitted + TOL for key in OUTCOMES
    ):
        raise ValueError("DETAIL_REGULATION_OUTCOMES_MISMATCH")
    if outcome and outcome["method"] == "PERSONAL_ELO" and (
        outcome["personal_game_id"] != detail["game_id"]
        or outcome["personal_forecast_version"] != detail["forecast_version"]
        or not valid_outcome(outcome)
        or any(not _close(outcome["personal_probabilities"][key], wdl[key]) for key in OUTCOMES)
    ):
        raise ValueError("DETAIL_RELEASE_MISMATCH")
    roster = detail["expected_roster"]
    if (not roster["sources"] or not roster["version"] or not instant(roster["as_of"])
            or instant(roster["as_of"]) > instant(detail["calculated_at"])):
        raise ValueError("DETAIL_ROSTER_NOT_DATED")
    expected = set()
    for side in SIDES:
        ids = roster["players"][side]
        if len(ids) < 2 or len(ids) != len(set(ids)) or any(type(player_id) is not int or player_id <= 0 for player_id in ids):
            raise ValueError("DETAIL_EXPECTED_ROSTER_INCOMPLETE")
        expected.update((side, player_id) for player_id in ids)
    named, residual = {}, set()
    for row in detail["players"]:
        side, player_id = row["side"], row["player_id"]
        if row["club"] != detail["identity"][side.lower()]:
            raise ValueError("DETAIL_SIDE_MISMATCH")
        _pmf(row["shots"], intervals=True)
        _pmf(row["goals"], intervals=True)
        if player_id is None:
            category = side, row["residual_category"]
            if category in residual:
                raise ValueError("DETAIL_DUPLICATE_RESIDUAL")
            residual.add(category)
            continue
        key = side, player_id
        if type(player_id) is not int or key in named:
            raise ValueError("DETAIL_DUPLICATE_PLAYER")
        named[key] = row
        participation = row["participation"]["probability"]
        time = row["time"]
        if not _prob(participation) or not _close(time["participation"], participation):
            raise ValueError("DETAIL_INVALID_PARTICIPATION")
        unconditional = _pmf(time["unconditional"], intervals=True)
        if not _close(unconditional[0], 1-participation):
            raise ValueError("DETAIL_INVALID_PARTICIPATION")
        if participation:
            conditional = _pmf(time["conditional"], intervals=True)
            if (not _close(conditional[0], 0) or len(conditional) != len(unconditional)
                    or any(not _close(p*participation, q) for p, q in zip(conditional[1:], unconditional[1:]))):
                raise ValueError("DETAIL_INVALID_CONDITIONAL_TIME")
        elif time["conditional"] is not None:
            raise ValueError("DETAIL_INVALID_CONDITIONAL_TIME")
    if set(named) != expected or residual != {(side, name) for side in SIDES for name in RESIDUALS}:
        raise ValueError("DETAIL_ROSTER_MISMATCH")
    publication = detail.get("publication_protocol")
    adjusted = publication == PROTOCOL and bool(detail["elo_adjustment"]["effective_alpha"])
    if detail.get("calculation"):
        closures = detail["reconciliation"]
        if [row["side"] for row in closures] != list(SIDES):
            raise ValueError("DETAIL_RECONCILIATION_SIDES")
        for i, row in enumerate(closures):
            shots_mean = sum(k*p for k, p in enumerate(data["team_sog"][i]["probabilities"]))
            goals_mean = sum(k*p for k, p in enumerate(data["team_goals"][i]["probabilities"]))
            shot_rows = sum(sum(k*p for k, p in enumerate(z["shots"]["probabilities"]))
                            for z in detail["players"] if z["side"] == SIDES[i])
            goal_rows = sum(sum(k*p for k, p in enumerate(z["goals"]["probabilities"]))
                            for z in detail["players"] if z["side"] == SIDES[i])
            shots_close = (_close(shot_rows, row["common_sample_team_sog"]) and _close(shot_rows, row["named_and_residual_sog"])
                           and row["analytic_sog_mean_error"] >= 0
                           and _close(shots_mean, shot_rows, row["analytic_sog_mean_error"] + 1e-7)) if adjusted else _close(shots_mean, shot_rows)
            if not (_close(shots_mean, row["team_sog"]) and shots_close
                    and _close(goals_mean, row["analytical_team_goals"]) and _close(goal_rows, row["named_and_residual_goals"])
                    and _close(goal_rows, row["common_sample_team_goals"]) and row["empirical_six_block_se"] >= 0
                    and _close(goals_mean, goal_rows, row["empirical_six_block_se"] + 1e-7)):
                raise ValueError("DETAIL_NAMED_RESIDUAL_CLOSURE")
    if detail.get("release_protocol") == "R2.1":
        _validate_r2(detail, score, shots)
    if publication == PROTOCOL:
        validate_unified(detail, score, omitted)


def validate_unified(detail, score, omitted):
    meta = detail["elo_adjustment"]
    matrix = np.asarray(score)
    target = np.asarray(meta["target_hda"], dtype=float)
    initial = np.asarray(meta["base_hda"], dtype=float)
    factors = np.asarray(meta["factors_hda"], dtype=float)
    alpha = meta["effective_alpha"]
    if (omitted != 0. or detail["release_protocol"] != "R2.1" or detail["information_mode"] != "prospective"
            or meta["rule"] != RULE or not _prob(alpha) or not _prob(meta["requested_alpha"])
            or alpha not in (0., meta["requested_alpha"]) or not meta["reason"]
            or not isinstance(detail.get("model_version"), str) or len(detail["model_version"]) != 64
            or meta["information_cutoff"] != detail["information_cutoff"]
            or not all(v.shape == (3,) and np.all(np.isfinite(v)) and np.all(v >= 0.) for v in (target, initial, factors))
            or factors[1] != 1. or (not alpha and not np.array_equal(factors, np.ones(3)))
            or not np.allclose(target, region_mass(matrix), rtol=0, atol=MASS_TOL)
            or not np.allclose(initial*factors, target, rtol=0, atol=MASS_TOL)):
        raise ValueError("UNIFIED_RELEASE_COHERENCE")
    if not alpha:
        return
    q = meta["q_elo"]
    known, as_of, start = map(instant, (meta.get("elo_known_at"), detail["as_of"], detail["identity"]["start_time_utc"]))
    if (not _prob(q) or not 0 < q < 1 or min(initial[0], initial[2]) <= 0
            or meta["elo_cutoff"] != detail["information_cutoff"] or not (known and as_of and start and known <= as_of < start)
            or meta.get("sample_size") != detail["calculation"]["scenarios"]
            or len(meta["stratum_counts"]) != 3 or min(meta["stratum_counts"]) <= 0
            or sum(meta["stratum_counts"]) != meta["sample_size"]):
        raise ValueError("UNIFIED_ELO_INPUT_OR_SCENARIOS_NOT_BOUND")
    expected = (1-alpha)*initial[0]/(initial[0]+initial[2]) + alpha*q
    if not _close(target[0], (1-initial[1])*expected, MASS_TOL):
        raise ValueError("UNIFIED_ELO_CONDITIONAL_MISMATCH")


def valid_outcome(result):
    accepted = (result.get("scope") == SCOPE and result.get("information_mode") == "prospective"
            and result.get("method") in {"ELO", "PERSONAL_ELO"} and result.get("model_version")
            and probabilities(result.get("probabilities")))
    if not accepted or result["method"] == "ELO":
        return bool(accepted)
    personal, elo = result.get("personal_probabilities"), result.get("elo_probabilities")
    return (result.get("elo_weight") == .5 and type(result.get("personal_game_id")) is int
            and bool(result.get("personal_forecast_version")) and probabilities(personal) and probabilities(elo)
            and all(_close(result["probabilities"][k], (personal[k]+elo[k])*.5) for k in OUTCOMES))


def legacy(project, game, version=None, *, at=None):
    try:
        root = _receipt_path(project, game)
        if root is None:
            return None
        candidates = _receipt_paths(root) if version or at else [_latest_receipt(root)]
        valid = []
        for path in candidates:
            saved = _read_receipt(path, game)
            if saved and valid_outcome(saved):
                key = digest(saved)
                if (version is None or version == key) and (at is None or instant(saved["issued_at"]) <= at):
                    valid.append(saved | {"release_id": key})
        return max(valid, key=lambda row: row["issued_at"], default=None)
    except ABSENT:
        return None


def _database(project, *, writable=False):
    p = project / "data/database/calendar.sqlite"
    if writable:
        p.parent.mkdir(parents=True, exist_ok=True)
        uri = p.resolve().as_uri() + "?mode=rwc"
    elif p.is_file():
        uri = p.resolve().as_uri() + "?mode=ro"
    else:
        return None
    db = sqlite3.connect(uri, uri=True, timeout=15)
    db.row_factory = sqlite3.Row
    if writable:
        db.execute("""CREATE TABLE IF NOT EXISTS games (
             gid INTEGER PRIMARY KEY, season INTEGER NOT NULL, game_type INTEGER, day TEXT, phase TEXT NOT NULL,
             home TEXT, away TEXT, identity TEXT NOT NULL, source_status TEXT NOT NULL,
             archived_part TEXT, archived_sha TEXT, partial_models TEXT NOT NULL, real_detail INTEGER NOT NULL,
             obligation TEXT NOT NULL, input_file TEXT, input_sha TEXT, state TEXT NOT NULL, reason TEXT,
             attempts INTEGER NOT NULL, next_attempt TEXT, last_attempt TEXT, latest_release TEXT)""")
        db.execute("""CREATE TABLE IF NOT EXISTS releases (
             release_id TEXT PRIMARY KEY, gid INTEGER NOT NULL, task_proof TEXT NOT NULL,
             computed TEXT NOT NULL, issued TEXT NOT NULL, receipt TEXT NOT NULL, UNIQUE(gid, task_proof))""")
        db.execute("CREATE INDEX IF NOT EXISTS queue_by_state ON games(state, season DESC, day, gid)")
        db.execute("CREATE INDEX IF NOT EXISTS releases_by_gid ON releases(gid, issued)")
    return db


def reconstructed_receipt(project, gid, version=None):
    db = _database(project)
    if db is None:
        return None
    with closing(db):
        if version:
            rows = db.execute("SELECT receipt FROM releases WHERE gid=? ORDER BY issued DESC", (int(gid),))
        else:
            rows = db.execute("""SELECT r.receipt FROM games g JOIN releases r ON r.release_id=g.latest_release
                              WHERE g.gid=?""", (int(gid),))
        return next((r for (body,) in rows if (r := json.loads(body))
                     and (not version or version in (r["release_id"], r["forecast_version"]))), None)


def reconstructed(project, gid, version=None):
    reference = reconstructed_receipt(project, gid, version)
    if reference is None:
        return None
    raw = restored(project, "history", gid, reference["release_id"], expected=reference["sha256"])
    if raw is None:
        raw = gzip.decompress(checked(project, reference).read_bytes())
    item = json.loads(raw)
    if digest(item) != reference["release_id"]:
        raise ValueError("HISTORICAL_RELEASE_HASH_MISMATCH")
    validate_detail(item)
    return item | {k: reference[k] for k in ("release_id", "issued_at", "calculated_at")}


POLICY = "personal-published-v1"
LIVE, HIST, OLD = (
    "LIVE_PREMATCH",
    "HISTORICAL_RECONSTRUCTION",
    "UNVERIFIED_LEGACY",
)
PRIORITY = (LIVE, HIST, OLD)
METHODS = (DETAIL_VERSION, METHOD)


def classify_issue(published, scheduled, actual, proven):
    if not published or not scheduled:
        return OLD, "UNKNOWN_BOUNDARY"
    if actual and actual <= published < scheduled:
        return OLD, "ACTUAL_START_CONFLICT"
    if not proven:
        return OLD, "INPUT_OR_REGISTRATION_UNVERIFIED"
    return (
        (LIVE, "REGISTERED_INPUT_VERIFIED")
        if published < scheduled
        else (LATE, "AT_OR_AFTER_START")
    )


def context(
    gid,
    key,
    origin,
    model,
    alpha,
    issued,
    *,
    reason=None,
    players=True,
    delivery="LOCAL",
    obj=None,
):
    return dict(
        game_id=int(gid),
        release_id=key,
        object_sha256=obj or key,
        scope=contract.SCOPE,
        law_id=APPROVED["law_version"],
        law_fingerprint=digest([key, model, alpha, contract.SCOPE]),
        model_policy_id=model,
        elo_alpha=alpha,
        mode="MAIN",
        parent_release_id=None,
        selection_policy_version=POLICY,
        origin=origin,
        evidence=reason,
        published_at=issued,
        delivery_mode=delivery,
        team=True,
        players=players,
    )


def ensure_main(doc):
    if (
        doc.get("research_id")
        or doc.get("mode") in ("GOALIE_RESEARCH", "RESEARCH_ONLY")
        or doc.get("status") == "RESEARCH_ONLY"
        or (doc.get("gate") or {}).get("passed") is False
        or doc.get("model", contract.MODELS["PERSONAL"])
        not in ("PERSONAL", contract.MODELS["PERSONAL"])
        or doc.get("calculation", {}).get("versions") != APPROVED
        or doc.get("scope") != contract.SCOPE
    ):
        raise ValueError("INCOMPATIBLE_MAIN_LAW")


def evidence(meta, job, game):
    stamp = instant(job["receipt"]["issued_at"])
    known = instant(meta.get("inputs_known_at"))
    generated = instant(job["receipt"].get("calculated_at"))
    identity = meta["identity"]
    start = instant(identity["start_time_utc"])
    if (
        any(
            identity[k] != game[k]
            for k in ("game_id", "season", "home", "away", "game_type")
        )
        or meta["game_id"] != game["game_id"]
        or identity["game_type"] != 2
        or meta["revision"] != job["revision"]
        or meta["job_key"] != job["key"]
        or meta["method_version"] != job["method_version"]
        or meta["input_id"] != job["input_id"]
        or meta["information_mode"] != contract.FUTURE
        or meta["scope"] != contract.SCOPE
        or meta["versions"] != APPROVED
        or not meta["team"]
        or meta["kind"] != "detail"
        or meta.get("model_version") != job.get("public_policy_version")
        or meta["alpha"] != job.get("effective_alpha", 0)
    ):
        raise ValueError("RELEASE_JOB_MISMATCH")
    verified = (
        meta["input_verified"]
        and known
        and generated
        and stamp
        and known <= generated <= stamp
        and job.get("status") == "published"
        and start == instant(job.get("start_time_utc"))
        and meta.get("latest")
        and meta["latest"] < meta["information_cutoff"]
    )
    return classify_issue(
        stamp, start, instant(game.get("actual_start_time_utc")), verified
    )


def stat(path):
    s = path.stat()
    return s.st_size, s.st_mtime_ns


@lru_cache(maxsize=2)
def verified_index(path, signature):
    pointer = json.loads(path.read_bytes())
    key = pointer["sha256"]
    if len(key) != 64 or not all(c in "0123456789abcdef" for c in key):
        raise ValueError("BAD_POINTER")
    raw = gzip.decompress(
        (path.parent / "registries" / (key + ".json.gz")).read_bytes()
    )
    if sha256(raw).hexdigest() != key:
        raise ValueError("INDEX_HASH")
    data = json.loads(raw)
    if data["policy"] != POLICY:
        raise ValueError("POLICY_CHANGED")
    return data


def cached_metadata(reader, key):
    try:
        pointer = reader.store / "personal_index.json"
        row = verified_index(pointer, stat(pointer))["cache"][key]
        meta = row["meta"]
        if (
            list(stat(reader.object_path(key))) == row["signature"]
            and list(stat(reader.project / meta["calculation_recipe"]["file"]))
            == row["packet"]
        ):
            return meta
    except (*MISSING_ERRORS, EOFError):
        pass
    return None


@lru_cache(maxsize=2048)
def packet(path, signature, expected, proof, gid):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        return False
    data = json.loads(raw)
    return (
        data["fixture"]["game_id"] == gid
        and data["task"]["proof"] == proof
        and data["mode"] == contract.FUTURE
    )


def metadata(project, forecast_document):
    ensure_main(forecast_document)
    release_metadata = {
        k: v
        for k, v in forecast_document.items()
        if k
        not in (
            "calculation",
            "forecast",
            "players",
            "expected_roster",
            "scenario_check",
            "sources",
        )
    }
    calculation = forecast_document["calculation"]
    reference = forecast_document.get("calculation_recipe") or {}
    ok = False
    try:
        path = (project / reference["file"]).resolve()
        if path.is_relative_to(project.resolve()):
            ok = packet(
                path, stat(path), reference["sha256"], calculation["input_sha256"], forecast_document["game_id"]
            )
    except MISSING_ERRORS:
        pass
    return release_metadata | dict(
        versions=calculation["versions"],
        latest=calculation.get("latest_fact_date"),
        input_verified=ok,
        alpha=forecast_document.get("elo_adjustment", {}).get("effective_alpha", 0),
        players=bool(forecast_document.get("players")),
        team="score_pair" in forecast_document["forecast"],
    )


def order(rows):
    return sorted(
        rows, key=lambda x: (instant(x["issued_at"]), x["release_id"]), reverse=True
    )


def resolve(
    reader,
    gid,
    *,
    purpose="main_display",
    selection_policy_id=POLICY,
    requested_release_id=None,
    as_of=None,
    read_detail=True,
    model_policy_id=None,
):

    if (
        purpose not in ("main_display", "evaluation", "historical_evaluation")
        or selection_policy_id != POLICY
    ):
        raise ValueError("UNSUPPORTED_SELECTION_POLICY")
    if purpose != "main_display" and as_of is None:
        raise ValueError("EVALUATION_HORIZON_REQUIRED")
    at = reader.at if as_of is None else as_of
    if not isinstance(at, datetime):
        at = instant(at)
    if not at or at.utcoffset() is None:
        raise ValueError("AWARE_AS_OF_REQUIRED")
    gid = str(gid)
    version = requested_release_id
    exclusions = {}
    empty = dict(
        game_id=int(gid),
        detail=None,
        outcome=None,
        detail_current=False,
        outcome_current=False,
        reason="FULL_RELEASE_UNAVAILABLE",
        excluded=exclusions,
        as_of=at.astimezone(timezone.utc).isoformat(),
    )
    game = reader.calendar["games"].get(gid, {}).get("game", {})
    if game.get("schedule_state") in BLOCKED and (
        not version or purpose != "main_display"
    ):
        return empty | dict(reason=game["schedule_state"])
    entry = reader.index["games"].get(gid, {})
    jobs = entry.get("jobs", {})
    candidates = []
    for k in entry.get("published", []):
        forecast_job = jobs.get(k, {})
        if forecast_job.get("kind") != "detail" or not forecast_job.get("receipt"):
            continue
        release_receipt = forecast_job["receipt"]
        key = release_receipt["release_id"]
        if (
            forecast_job.get("method_version") not in METHODS
            or forecast_job.get("rollback_only")
            and not version
            and reader.policy.active != "baseline"
        ):
            exclusions[key] = "NOT_ADMITTED"
        elif (
            reader.policy.active == "baseline"
            and not version
            and forecast_job.get("public_policy_version")
            and not forecast_job.get("rollback_only")
        ):
            exclusions[key] = "ROLLBACK_POLICY"
        elif not instant(release_receipt.get("issued_at")) or instant(release_receipt["issued_at"]) > at:
            exclusions[key] = "AFTER_AS_OF_OR_UNDATED"
        elif model_policy_id and model_policy_id != (
            forecast_job.get("public_policy_version") or forecast_job["method_version"]
        ):
            exclusions[key] = "OTHER_POLICY"
        elif purpose == "evaluation" and version and version == key and not game:
            exclusions[key] = "NO_SCHEDULE"
        elif purpose != "historical_evaluation":
            candidates.append(release_receipt | {"job": forecast_job})
    if version and any(release_receipt["release_id"] == version for release_receipt in candidates):
        candidates = [release_receipt for release_receipt in candidates if release_receipt["release_id"] == version]
    fallback = None
    for release_receipt in order(candidates):
        forecast_job = release_receipt["job"]
        key = release_receipt["release_id"]
        try:
            forecast_document, release_metadata, validation_result = validated(reader, forecast_job["receipt"], read_detail)
            if version and version not in (key, forecast_document["forecast_version"]):
                exclusions[key] = "NOT_REQUESTED"
                continue
            origin, reason = evidence(release_metadata, forecast_job, game)
            if not version and forecast_job.get("status") != "published":
                exclusions[key] = "WITHDRAWN"
                continue
            if origin != LIVE and (
                purpose == "evaluation"
                or origin == LATE
                and not version
                or reason == "ACTUAL_START_CONFLICT"
            ):
                exclusions[key] = reason
                continue
            if validation_result:
                pass
            elif forecast_document.get("players"):
                validate_detail(forecast_document)
            else:
                forecast = forecast_document["forecast"]
                matrix, tail = _matrix(forecast["score_pair"], forecast["team_goals"], "TEAM_GOALS")
                _matrix(forecast["shots_pair"], forecast["team_sog"], "TEAM_SOG")
                for i, label in enumerate(OUTCOMES):
                    v = sum(
                        x
                        for h, row in enumerate(matrix)
                        for a, x in enumerate(row)
                        if (0 if h > a else 1 if h == a else 2) == i
                    )
                    if not _close(
                        v, forecast["regulation_outcomes"]["probabilities"][label], tail + 1e-6
                    ):
                        raise ValueError("OUTCOME_MISMATCH")
            ctx = context(
                gid,
                key,
                origin,
                forecast_document.get("model_version") or forecast_document["method_version"],
                release_metadata["alpha"],
                release_receipt["issued_at"],
                reason=reason,
                players=release_metadata["players"],
            )
            current = forecast_job["revision"] == revision(game)
            result = empty | dict(
                detail=(forecast_document if read_detail else forecast_job["receipt"]) | {"context": ctx},
                context=ctx,
                detail_current=current,
                outcome_current=current,
                reason=None if release_metadata["players"] else "NO_PLAYER_DETAIL",
                outcome=dict(
                    method="PERSONAL",
                    model_version=ctx["model_policy_id"],
                    scope=contract.SCOPE,
                    release_id=key,
                    issued_at=release_receipt["issued_at"],
                    start_time_utc=forecast_document["identity"]["start_time_utc"],
                    information_mode=contract.FUTURE,
                    probabilities=forecast_document["forecast"]["regulation_outcomes"]["probabilities"],
                ),
            )
            if not read_detail and purpose == "main_display":
                result["projection"] = published_summary(forecast_document | {"context": ctx})
                result["parent_meta"] = release_metadata | {"context":ctx}
            if origin == LIVE or version:
                for other in candidates:
                    if other["release_id"] != key:
                        exclusions.setdefault(other["release_id"], "LOWER_PRIORITY")
                return result
            if fallback is None:
                fallback = result
        except (*MISSING_ERRORS, ArithmeticError, IndexError) as e:
            exclusions[key] = str(e) if isinstance(e, ValueError) else "INVALID_OBJECT"
            empty["reason"] = "FULL_RELEASE_UNREADABLE"
    if purpose != "evaluation" and (
        not game or (instant(game.get("start_time_utc")) or at) <= at
    ):
        db = _database(reader.project)
        if db is not None:
            with closing(db):
                rows = [
                    json.loads(x[0])
                    for x in db.execute(
                        "select receipt from releases where gid=?", (int(gid),)
                    )
                ]
            for reference in order(rows):
                key = reference["release_id"]
                if version and version not in (key, reference["forecast_version"]):
                    continue
                if instant(reference["issued_at"]) > at:
                    exclusions[key] = "AFTER_AS_OF_OR_UNDATED"
                    continue
                try:
                    if not read_detail and not model_policy_id and purpose == "main_display":
                        release_metadata = read_part(reader.project, "history", gid, key, "meta")
                        if release_metadata is not None:
                            ensure_main(release_metadata)
                            if (release_metadata["game_id"] != int(gid) or release_metadata["information_mode"] != contract.HISTORY
                                    or game and any(release_metadata["identity"][k] != game[k]
                                                    for k in ("home", "away", "season", "date"))):
                                raise ValueError("HISTORICAL_IDENTITY")
                            ctx = context(gid, key, HIST, contract.PROTOCOL, 0., reference["issued_at"],
                                          reason="DATED_RECIPE")
                            receipt = reference | {"context": ctx}
                            return empty | dict(detail=receipt, context=ctx, detail_current=True, reason=None,
                                                projection=published_summary(release_metadata | receipt))
                    if (
                        not read_detail
                        and not model_policy_id
                        and (reader.project / reference["file"]).is_file()
                        and sha256(
                            (reader.project / reference["file"]).read_bytes()
                        ).hexdigest()
                        == reference["sha256"]
                    ):
                        ctx = context(
                            gid,
                            key,
                            HIST,
                            contract.PROTOCOL,
                            0.0,
                            reference["issued_at"],
                            reason="DATED_RECIPE",
                        )
                        return empty | dict(
                            detail=reference | {"context": ctx},
                            context=ctx,
                            detail_current=True,
                            reason=None,
                        )
                    forecast_document = reconstructed(reader.project, gid, key)
                    ensure_main(forecast_document)
                    if (
                        forecast_document["game_id"] != int(gid)
                        or forecast_document["information_mode"] != contract.HISTORY
                        or (
                            game
                            and any(
                                forecast_document["identity"][k] != game[k]
                                for k in ("home", "away", "season", "date")
                            )
                        )
                    ):
                        raise ValueError("HISTORICAL_IDENTITY")
                    ctx = context(
                        gid,
                        key,
                        HIST,
                        contract.PROTOCOL,
                        0.0,
                        reference["issued_at"],
                        reason="DATED_RECIPE",
                    )
                    if model_policy_id and model_policy_id != ctx["model_policy_id"]:
                        continue
                    return empty | dict(
                        detail=(forecast_document if read_detail else reference) | {"context": ctx},
                        context=ctx,
                        detail_current=True,
                        reason=None,
                    )
                except (*MISSING_ERRORS, ArithmeticError, IndexError):
                    exclusions[key] = "HISTORICAL_RELEASE_UNREADABLE"
                    empty["reason"] = "HISTORICAL_RELEASE_UNREADABLE"
    # Исключаем из оценки архив без времени публикации
    if (
        purpose == "main_display"
        and as_of is None
        and model_policy_id in (None, contract.PROTOCOL)
    ):
        try:
            path = reader.store / "personal_index.json"
            bank = verified_index(path, stat(path))["banks"][gid]
            if version in (None, bank["release_id"]):
                ctx = context(
                    gid,
                    bank["release_id"],
                    HIST,
                    contract.PROTOCOL,
                    0.0,
                    None,
                    reason="SEALED_BANK",
                    obj=bank["object_hash"],
                )
                return empty | dict(
                    context=ctx, bank=bank, reason="SEALED_BANK_PROJECTION"
                )
        except (*MISSING_ERRORS, EOFError):
            pass
    if version in exclusions:
        empty["reason"] = exclusions[version]
    return fallback or empty


# Читаем краткие сведения и сверяем их с версией прогноза
_locks = [RLock() for _ in range(64)]


def stamp(path):
    s = path.stat()
    return [s.st_size, s.st_mtime_ns, s.st_ino, s.st_ctime_ns]


@lru_cache(maxsize=2048)
def read(path, signature):
    doc = json.loads(path.read_bytes())
    if digest(doc["body"]) != doc["hash"]:
        raise ValueError("COMPACT_HASH")
    return doc["body"]


def recipe_path(root, meta):
    path = (root / meta["calculation_recipe"]["file"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("PACKET_PATH")
    return input_path(path)


def recipe(root, meta):
    return stamp(recipe_path(root, meta))


@lru_cache(maxsize=2048)
def _recipe_hash(path, signature):
    return input_hash(path)


def _check_recipe(root, meta):
    path = recipe_path(root, meta)
    if not meta["input_verified"] or _recipe_hash(path, tuple(stamp(path))) != meta["calculation_recipe"]["sha256"]:
        raise ValueError("PACKET_CHANGED")


# Ограничиваем число полных карточек независимо от размера календаря
_bodies = OrderedDict()
_guard = RLock()


def _body(reader, receipt, token):
    cache_key = reader.store, token
    with _guard:
        if cache_key in _bodies:
            _bodies.move_to_end(cache_key)
            return _bodies[cache_key]
    result = reader.object(receipt)
    with _guard:
        _bodies[cache_key] = result
        if len(_bodies)>3:
            _bodies.popitem(last=False)
    return result


# При переносе подтверждаем исходную привязку сводки к объекту и входным данным
def _cached(reader, receipt, path, signature):
    index = reader.store / "compact-v1" / (receipt["release_id"] + ".json")
    try:
        row = read(index, tuple(stamp(index)))
        meta = row["meta"]
        if row["token"] == digest([POLICY, receipt, signature]) and recipe(reader.project, meta) == row["packet"]:
            if stamp(path) != signature:
                raise ValueError("OBJECT_CHANGED")
            return row
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return None


def _meta(root, doc):
    meta = metadata(root, doc)
    for field in ("elo_adjustment", "reconciliation"):
        meta.pop(field, None)
    return meta


def _summary(meta, doc):
    return meta | dict(calculation={"versions": meta["versions"]},
                       forecast={"regulation_outcomes": doc["forecast"]["regulation_outcomes"]})


# При копировании базы на другой компьютер идентификаторы файлов меняются
# Поэтому привязываем сводку к хешам данных и квитанции о публикации
def prepare_summary(reader, receipt, payload, path, signature):
    row = _cached(reader, receipt, path, signature) if signature is not None else None
    if row:
        meta, summary = row["meta"], row["summary"]
    else:
        doc = reader.decode(receipt, payload)
        meta = _meta(reader.project, doc)
        if not meta["players"]:
            return doc, None
        validate_detail(doc)
        summary = _summary(meta, doc)
    _check_recipe(reader.project, meta)
    token = digest([POLICY, receipt, sha256(payload).hexdigest()])
    return meta, json_bytes(dict(token=token, meta=meta, summary=summary))


def validated(reader, receipt, full):
    key = receipt["release_id"]
    with _locks[int(key[:2], 16) % len(_locks)]:
        card = reader.card_signature(key)
        if card:
            signature = card
        else:
            obj = reader.object_path(key)
            signature = stamp(obj)
        token = digest([POLICY, receipt, signature])
        if card:
            data = database.fetch(reader.project, "live", key, part="summary")
            row = json.loads(data) if data is not None else None
            if row:
                if row["token"] != token:
                    raise ValueError("SUMMARY_MISMATCH")
                _check_recipe(reader.project, row["meta"])
        else:
            row = _cached(reader, receipt, obj, signature)
        if row:
            meta = row["meta"]
            return (_body(reader, receipt, token) if full else row["summary"]), meta, True
        if getattr(reader, "compact_only", False):
            raise ValueError("INDEX_PENDING")
        forecast_document = _body(reader, receipt, token)
        meta = _meta(reader.project, forecast_document)
        if not meta["players"]:
            return forecast_document, meta, False
        validate_detail(forecast_document)
        if not card and stamp(obj) != signature:
            raise ValueError("OBJECT_CHANGED")
        if not meta["input_verified"] and meta.get("calculation_recipe"):
            raise ValueError("PACKET_CHANGED")
        if meta["input_verified"] and not card:
            try:
                packet = recipe(reader.project, meta)
                if metadata(reader.project, forecast_document)["input_verified"] and recipe(reader.project, meta) == packet:
                    summary = _summary(meta, forecast_document)
                    body = dict(token=token, packet=packet, meta=meta, summary=summary)
                    index = reader.store / "compact-v1" / (key + ".json")
                    index.parent.mkdir(exist_ok=True)
                    atomic_write(index, json_bytes(dict(hash=digest(body), body=body)))
            except OSError:
                pass
        return forecast_document, meta, True


@dataclass
class _LegacySearch:
    reader: "Reader"
    game: dict
    issued: list
    target: dict
    start: datetime | None
    version: str | None
    read_detail: bool
    reason: str | None = None

    def find(self, kind, match_version=None, outcome_id=None, only_elo=False, candidates=None):
        for job in reversed(self.issued if candidates is None else candidates):
            receipt = job["receipt"]
            if job["kind"] != kind or (kind == "outcome" and match_version is not None
                                       and receipt["release_id"] != match_version):
                continue
            stamp = instant(receipt["issued_at"])
            if not stamp or stamp > self.reader.at or (self.version is None and (not self.start or stamp >= self.start)):
                continue
            try:
                linked = job.get("outcome_release_id")
                if kind == "detail" and outcome_id is not None and linked is not None and linked != outcome_id:
                    if self.read_detail:
                        self.reason = "DETAIL_RELEASE_MISMATCH"
                    continue
                if kind == "detail" and not self.read_detail:
                    key = receipt["release_id"]
                    if self.version or not self.reader.has_object(key):
                        continue
                    if linked is None:
                        linked = next((other["receipt"]["release_id"] for other in self.issued if other.get("pair_only")
                                       and other["input_id"] == job["input_id"] and other["revision"] == job["revision"]), None)
                    if outcome_id and linked != outcome_id:
                        continue
                    return receipt | {"outcome_release_id": linked}, (
                        job["key"] == self.target.get(kind) and job["revision"] == revision(self.game))
                obj = self.reader.object(receipt)
                if kind == "detail" and match_version is not None and match_version not in (
                    receipt["release_id"], obj["forecast_version"]
                ):
                    continue
                if obj["job_key"] != job["key"] or obj["revision"] != job["revision"]:
                    raise ValueError("RELEASE_JOB_MISMATCH")
                identity = obj["identity"]
                if any(identity[key] != self.game[key] for key in ("game_id", "season", "home", "away", "game_type")):
                    continue
                if stamp >= instant(identity["start_time_utc"]):
                    raise ValueError("ISSUED_AFTER_START")
                if kind == "outcome":
                    if not valid_outcome(obj["forecast"]):
                        raise ValueError("INVALID_OUTCOME")
                    if only_elo and obj["forecast"]["method"] != "ELO":
                        continue
                if outcome_id is not None and obj.get("outcome_release_id") != outcome_id:
                    self.reason = "DETAIL_RELEASE_MISMATCH"
                    continue
                current_key = job.get("base_outcome_key", job["key"]) if kind == "outcome" else job["key"]
                return obj, current_key == self.target.get(kind) and job["revision"] == revision(self.game)
            except ABSENT:
                self.reason = f"{kind.upper()}_RELEASE_UNREADABLE"
        return None, False


def _outcome_triplet(obj):
    return obj["forecast"] | {"release_id": obj["release_id"], "issued_at": obj["issued_at"],
                              "start_time_utc": obj["identity"]["start_time_utc"]}


class Reader:
    def __init__(self, project, *, calendar=None, index=None, at=None, store=None, policy=None):
        self.project = project
        self.store = (project / STORE if store is None else Path(store)).resolve()
        self.use_database = self.store == (project / STORE).resolve()
        if not self.store.is_relative_to(project.resolve()):
            raise ValueError("RELEASE_STORE_OUTSIDE_PROJECT")
        self.calendar = load_calendar(project) if calendar is None else calendar
        self.index = load_index(project, self.store) if index is None else index
        self.at = at or now_utc()
        self.policy = load_policy(project) if policy is None else policy

    def object_path(self, key):
        if len(key) != 64 or any(ch not in "0123456789abcdef" for ch in key):
            raise ValueError("INVALID_RELEASE_ID")
        path = self.store / "objects" / (key + ".json")
        return path if path.is_file() else path.with_suffix(".json.gz")

    def card_signature(self, key):
        if self.use_database:
            return database.signature(self.project, "live", key)
        return None

    def has_object(self, key):
        return self.card_signature(key) is not None or self.object_path(key).is_file()

    @staticmethod
    def decode(receipt, payload):
        key = receipt["release_id"]
        try:
            raw = gzip.decompress(payload) if payload.startswith(b"\x1f\x8b") else payload
        except EOFError as error:
            raise ValueError("RELEASE_INCOMPLETE") from error
        obj=json.loads(raw)
        if sha256(raw).hexdigest() != key and digest(obj) != key:
            raise ValueError("RELEASE_HASH_MISMATCH")
        return obj | receipt

    def object(self, receipt):
        key = receipt["release_id"]
        payload = database.fetch(self.project, "live", key) if self.use_database else None
        # Поддерживаем чтение внешнего файлового архива при импорте
        if payload is None:
            payload = self.object_path(key).read_bytes()
        return self.decode(receipt, payload)

    def resolve_release(self, gid, **options):
        return resolve(self, gid, **options)

    def full(self, gid, *, version=None, read_detail=True):
        return self.get(gid, version=version, read_detail=read_detail)

    def get(self, gid, *, version=None, validate=True, read_detail=True):
        entry = self.index["games"].get(str(gid), {})
        published = [entry["jobs"][k] for k in entry.get("published",()) if k in entry.get("jobs",{})]
        if published and all(not j.get("method_version") for j in published):
            return self._unversioned(gid,version,published)
        if published and not any(j.get("kind") == "detail" and
                (j.get("public_policy_version") or j.get("input_status") == "READY" or j.get("calculated_at"))
                for j in published) and any(j.get("kind")=="detail" for j in published):
            return self._legacy_pair(gid,version=version,read_detail=True)
        result = self.resolve_release(gid, requested_release_id=version, read_detail=read_detail)
        if result["detail"] or result.get("bank"):
            return result
        # Из архива исходов берём результат матча, сохраняя исходный состав
        entry = self.index["games"].get(str(gid), {})
        if any(j.get("kind") == "detail" and j.get("receipt") and
               (j.get("public_policy_version") or j.get("input_status") == "READY" or j.get("calculated_at"))
               for j in entry.get("jobs", {}).values()):
            if not version or not any(j.get("kind") == "outcome" and j.get("receipt",{}).get("release_id")==version
                                      for j in entry.get("jobs",{}).values()):
                return result
        old = self._legacy_pair(gid, version=version, validate=True, read_detail=read_detail)
        return old if old.get("outcome") or old.get("detail") else result

    def _unversioned(self,gid,version,jobs):
        result=dict(game_id=int(gid),detail=None,outcome=None,detail_current=False,reason="UNVERIFIED_LEGACY")
        for job in reversed(jobs):
            receipt=job.get("receipt",{})
            stamp=instant(receipt.get("issued_at"))
            if job["kind"]!="detail" or not stamp or stamp>self.at:
                continue
            if not version and job.get("public_policy_version") and (
                self.policy.active!="unified" or job["public_policy_version"]!=self.policy.version):
                continue
            try:
                doc=self.object(receipt)
                if version and version not in (doc["release_id"],doc["forecast_version"]):
                    continue
                if (doc["identity"]["game_id"]!=int(gid) or doc["job_key"]!=job["key"] or
                    doc.get("research_id") or doc.get("status")=="RESEARCH_ONLY" or
                    (doc.get("gate") or {}).get("passed") is False):
                    continue
                validate_detail(doc)
                ctx=context(gid,doc["release_id"],OLD,doc.get("model_version"),job.get("effective_alpha",0),receipt["issued_at"])
                return result | dict(detail=doc | {"context":ctx},context=ctx)
            except ABSENT:
                continue
        return result

    def _legacy_pair(self, gid, *, version=None, validate=True, read_detail=True):
        gid = str(gid)
        fixture = self.calendar["games"].get(gid)
        if fixture is None:
            result = {"game_id": int(gid), "outcome": None, "detail": None, "reason": "GAME_NOT_IN_CALENDAR"}
            return result
        game = fixture["game"]
        if version is None and game.get("schedule_state") in BLOCKED:
            return {"game_id": int(gid), "outcome": None, "detail": None, "reason": game["schedule_state"]}
        entry = self.index["games"].get(gid, {})
        jobs = entry.get("jobs", {})
        target = entry.get("target", {})
        issued = [jobs[key] for key in entry.get("published", ()) if key in jobs and not jobs[key].get("public_policy_version")]
        detail_target = target.get("detail")
        if jobs.get(detail_target, {}).get("method_version") == METHOD:
            prior = next((job["key"] for job in reversed(issued)
                          if job["kind"] == "detail" and job["revision"] == revision(game)), None)
            target = target | {"detail": entry.get("legacy_detail_target", prior)}
        start = instant(game.get("start_time_utc"))
        actual = instant(game.get("actual_start_time_utc"))
        if actual and start:
            start = min(actual, start)
        search = _LegacySearch(self, game, issued, target, start, version, read_detail)

        detail, detail_current = None, False
        obj, current = search.find("outcome", version)
        if version and not obj:
            exact = [job for job in issued if job["kind"] == "detail" and job["receipt"]["release_id"] == version]
            # Вместо хеша ссылка может содержать внутреннюю версию прогноза
            detail, detail_current = search.find("detail", version, candidates=exact or None)
            if detail:
                obj, current = search.find("outcome", detail["outcome_release_id"])
        if obj:
            outcome_probabilities = _outcome_triplet(obj)
        else:
            outcome_probabilities = legacy(self.project, game, version, at=self.at)
            if version is not None and outcome_probabilities is None:
                for prior in entry.get("revisions", {}).values():
                    outcome_probabilities = legacy(self.project, prior["identity"], version, at=self.at)
                    if outcome_probabilities:
                        break
            current = bool(outcome_probabilities and not target.get("outcome"))
        if version is None and (not start or (outcome_probabilities is not None and instant(outcome_probabilities["issued_at"]) >= start)):
            outcome_probabilities, current = None, False
        if outcome_probabilities is None:
            detail, detail_current = None, False
        elif detail is None:
            detail, detail_current = search.find("detail", outcome_id=outcome_probabilities["release_id"])
        if detail is not None:
            try:
                if not outcome_probabilities or detail["outcome_release_id"] != outcome_probabilities["release_id"]:
                    raise ValueError("DETAIL_RELEASE_MISMATCH")
                if validate and read_detail:
                    validate_detail(detail, outcome_probabilities)
            except ABSENT as error:
                search.reason = error.args[0] if isinstance(error, ValueError) and error.args else "DETAIL_RELEASE_UNREADABLE"
                detail, detail_current = None, False
        if outcome_probabilities and outcome_probabilities["method"] == "PERSONAL_ELO" and not detail:
            fallback, current = search.find("outcome", only_elo=True) if version is None else (None, False)
            outcome_probabilities = _outcome_triplet(fallback) if fallback else None
            search.reason = search.reason or "DETAIL_RELEASE_UNREADABLE"
        job = jobs.get(target.get("detail"), {})
        result = {"game_id": int(gid), "outcome": outcome_probabilities, "outcome_current": bool(current), "detail": detail,
                  "detail_current": bool(detail_current and current), "reason": search.reason or job.get("error")}
        if detail and read_detail and (detail.get("research_id") or detail.get("status") == "RESEARCH_ONLY"
                or (detail.get("gate") or {}).get("passed") is False or detail.get("calculation")):
            return result | {"detail": None, "detail_current":False, "reason":"NOT_ADMITTED"}
        return result

    def batch(self, ids, *, read_detail=True):
        return {game_id: self.get(game_id, read_detail=read_detail) for game_id in dict.fromkeys(ids)}


def records(reader, gid, job, goalie_sha256=None, *, goalie_records):
    receipt = job["receipt"]
    version = receipt["release_id"]
    path = reader.object_path(version)
    packed = database.fetch(reader.project, "live", version, gid=gid) if reader.use_database else None
    signature = None
    if packed is None:
        signature = stamp(path)
        packed = path.read_bytes()
        if stamp(path) != signature:
            raise ValueError("OBJECT_CHANGED")
    rows = [("live", gid, version, "card", packed)]
    if job["kind"] == "detail":
        meta, summary = prepare_summary(reader, receipt, packed, path, signature)
        if summary is not None:
            rows.append(("live", gid, version, "summary", summary))
    else:
        meta = reader.decode(receipt, packed)
    if (meta["game_id"] != gid or meta["identity"]["game_id"] != gid or meta["kind"] != job["kind"]
            or meta["job_key"] != job["key"] or meta["release_id"] != version):
        raise ValueError(f"RELEASE_JOB_MISMATCH {gid}")
    if job["kind"] == "detail":
        rows.extend(goalie_records(reader.project, meta, goalie_sha256))
    return rows


# До смены указателя завершаем запись всех частей каждого нового выпуска
def publish(reader, ready, goalie_records):
    games = {id(entry): int(game_id) for game_id, entry in reader.index["games"].items()}
    batch = []
    for entry, job, _ in ready:
        batch.extend(records(reader, games[id(entry)], job, job.get("goalie_sha256"), goalie_records=goalie_records))
    database.save(reader.project, batch)


SAMPLE_STREAM = 20261208


@dataclass(frozen=True)
class Scenarios:
    team_sog: np.ndarray
    team_goals: np.ndarray
    sides: tuple
    keys: tuple

    @classmethod
    def draw(cls, card, size, stream=SAMPLE_STREAM):
        n, g, sides = sample_personal(card.f, card.rate, size, stream, draw_law=card.draw)
        for i, data in enumerate(sides):
            side = Side(**data)
            side.validate(n[:, i])
            if not np.array_equal(side.goals.sum(axis=1), g[:, i]):
                raise ValueError("UNIFIED_SCENARIO_GOALS_NOT_CONSERVED")
        return cls(n, g, tuple(sides), tuple(card.keys))


def probability(project, game_id, shots, goals, version=None):
    shots, goals = counts(shots, 2), counts(goals, 2)
    if any(n > 160 for n in shots):
        raise ValueError("The per-team shot query limit is 160")

    reader = Reader(project)
    release = reader.get(game_id, version=version).get("detail")
    if release is None or release.get("release_protocol") != "R2.1":
        return None
    fields = dict(context=release.get("context"),game_id=game_id, release_id=release["release_id"], forecast_version=release["forecast_version"],
                  shots=list(shots), goals=list(goals), information_mode=release["information_mode"])
    if any(g > n for n, g in zip(shots, goals, strict=True)):
        return fields | bounded(0., 0., structural=True)
    for point in release["forecast"]["team_joint_sog_goals"]["probabilities"]:
        if (point["shots"], point["goals"]) == (list(shots), list(goals)):
            return fields | point
    sources = registry.Sources(project)
    path, _ = sources.address(release["calculation_recipe"])
    recipe = read_json(path)
    task = recipe["task"]
    if (task["proof"] != release["calculation"]["input_sha256"] or task["game"]["game_id"] != game_id
        or digest({k: v for k, v in task.items() if k != "proof"}) != task["proof"]):
        raise ValueError("Release and point-query recipe mismatch")
    for reference in task["allow"].values():
        sources.address(reference)
    if "source" in task["recipe"]:
        sources.address(task["recipe"]["source"])
    with threadpool_limits(limits=1):
        _, law = bind(project, task)
        value = law.law.a.joint_team(shots, goals)[1]
        if isfinite(value):
            conditional_draw = float(np.trace(law.team.pair(shots)))
            b = task["b"]
            value += b * (goals[0] == goals[1]) - log1p(expm1(b) * conditional_draw)
    if not isfinite(value):
        return fields | bounded(0., release["forecast"]["regulation_outcomes"]["absolute_probability_error"])
    factor = 1.
    if tilt := release.get("elo_adjustment"):
        factor = tilt["factors_hda"][int(regions(*goals))]
        value += log(factor)
    p = exp(value)
    if p == 0.:
        return fields | dict(status="OK_LOG_ONLY", probability=None, log_probability=value, nll=-value,
                             nll_status="OK", accuracy="ANALYTIC_LOG_CONTRACTION_FLOAT64")
    error = p * np.expm1(contract.r11.r10.TOL["log_probability"])
    if factor != 1.:
        error += release["forecast"]["regulation_outcomes"]["absolute_probability_error"]
    return fields | bounded(p, float(error), mode="ANALYTIC_LOG_CONTRACTION_FLOAT64", exact_log=value)
