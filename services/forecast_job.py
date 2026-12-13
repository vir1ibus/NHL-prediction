import gzip
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter

import numpy as np
import psutil

from engine.compat.roster import cpu_compatibility
from ice_engine.core.files import atomic_write, digest, input_hash, input_path, json_bytes, read_json
from ice_engine.core.state import inside
from ice_engine.forecast.personal import forecast
from ice_engine.forecast.runtime import contract, engine, projection
from ice_engine.forecast.runtime.compute import PreparedGuard
from ice_engine.forecast.runtime.jobs import environment, resources, stop_process
from ice_engine.forecast.score import draw as draw_work
from ice_engine.forecast.score import mixture as predictions
from ice_engine.forecast.versions import PlayerGoals as allocation

from . import DETAIL_INPUT_DIRECTORY as WORK, capacity
from .fixtures import IDENTITY
from .fixtures import LEAGUE_ZONE
from .fixtures import instant
from .moneypuck import SHARE
from .moneypuck import extend
from .moneypuck import slot_times
from .outcome_policy import PROTOCOL
from .players import STORE as PLAYER_STORE
from .pregame import REGISTER
from .releases import OUTCOMES, SCOPE, Reader, valid_outcome, validate_detail
from .score_tilt import tilt_score


def _capture_shot_events(measure, chosen, shot_events, parent, size, seed):
    batch = measure(parent, size, seed)
    if None not in chosen:
        one, two = (s[:, j] >= 2 for s, j in zip(batch.shots, chosen, strict=True))
        shot_events.append([(one & two).mean(), one.mean(), two.mean()])
    return batch


class Card(projection.Card):
    """Применяем утверждённые методы расчёта проекций к новой записи."""

    def __init__(self, project, task, fixture, declared, as_of, *, operational=False):
        started = perf_counter()
        self.game = {"game_id": fixture["game_id"], "teams": [fixture["home"], fixture["away"]],
                     "coordinate": task["game"]["coordinate"]}
        self.method = "PERSONAL"
        self.coefficient = task["b"]
        self.g = fixture["game_id"]
        self.proof, self.f = projection.bind(project, task, compatibility=cpu_compatibility())
        self.keys = self.f.keys
        self.rate = engine.addressed(inside(project, task["rates"]["file"]), "rates", self.g)
        contract.require(self.proof["teams"] == self.game["teams"] and
                         [list(k[:-4]) for k in self.keys] == [declared["HOME"], declared["AWAY"]] and
                         all(tuple(k[-4:]) == contract.RESIDUALS for k in self.keys),
                         "PREGAME_CANDIDATE_COORDINATES_CHANGED")
        before = min(fixture["date"], instant(as_of).astimezone(LEAGUE_ZONE).date().isoformat())
        for date in (self.rate["latest_fact"], self.rate["pregame_role_max_date"], self.f.law.issued["before"]):
            contract.require(date < before, "PREGAME_PLAYER_HISTORY_AFTER_CUTOFF")
        contract.require(self.rate["actual_counts_used"] is False and self.rate["taus"] == [task["tau"]],
                         "PREGAME_PLAYER_RATE_SCOPE")
        spec = {"recipe": digest(task["recipe"]), "support": task["support"]["sha256"], "mode": "FORECAST",
                "b": task["b"], "forecast_version": allocation.DRAW_VERSION}
        self.frozen_draw = draw_work.issue(self.f, self.proof, spec)
        shot_events = []
        measure = forecast.scenarios.measure_pregame
        chosen = predictions.first_names(self.f)

        capture = partial(_capture_shot_events, measure, chosen, shot_events)

        # Для будущего матча сохраняем события из уже рассчитанных сценариев
        blocks = [
            forecast.sample(self.f, self.rate, task["law_version"], stream, i,
                            task["budget"] // allocation.BLOCKS, measure=capture if operational else measure)
            for stream in (0, 1) for i in range(allocation.BLOCKS)
        ]
        self.two_shots = None
        if shot_events:
            samples = np.asarray(shot_events)
            estimate, home, away = samples.mean(axis=0)
            radius = float(2.13145 * samples[:, 0].std(ddof=1) / np.sqrt(len(samples)))
            if not estimate:
                radius = 3. / (2 * task["budget"])
            self.two_shots = dict(probability=float(estimate) if estimate else None,
                                 point_estimate=float(estimate), product=float(home * away),
                                 status="OK_APPROXIMATE" if estimate else "NUMERICALLY_UNCERTAIN",
                                 accuracy="COMMON_PERSONAL_SHOT_BLOCKS", scenarios=2*task["budget"],
                                 interval_95_empirical=[max(0., float(estimate)-radius), min(1., float(estimate)+radius)])
        for block in blocks:
            block["roster_sha256"] = list(block["roster_sha256"])
        contract.require(len({block["seed"] for block in blocks}) == 2*allocation.BLOCKS, "PREGAME_SEED_COLLISION")
        self.record = {"budget": task["budget"], "blocks": blocks, "grid_caps": self.f.law.a.grid.caps,
                       "normalizer_sha256": self.frozen_draw["draw_given_n_sha256"]}
        self.kernel_seconds = perf_counter()-started


def project_approved(project, doc):
    fixture, task = doc["fixture"], doc["task"]
    expected = doc["expected_roster"]
    guard = PreparedGuard(project, task)
    engine.initialize_worker()
    start = perf_counter()
    operational = doc.get("mode") in {"prospective", "reconstructed_history"}
    with guard.active():
        direct = engine.addressed(inside(project, task["recipe"]["direct"]["file"]), "direct", fixture["game_id"])
        contract.require(direct["version"] == doc["direct_fit_sha256"], "PREGAME_DIRECT_FIT_BINDING")
        main = doc.get("main_roster", expected["players"])
        contract.require(("main_roster" in doc) == ("reserve" in doc), "INCOMPLETE_ROSTER")
        card = Card(project, task, fixture, main, doc["as_of"], operational=operational)
        team = card.team_card()
        players = []
        for i, side in enumerate(card.keys):
            for j in range(len(side)):
                entry = card.row(i, j, detail=True)
                time = entry["time"]
                if time is not None and time["unconditional"] is None and time["participation"] == 0:
                    time["unconditional"] = projection.pmf([1.0], unit="REGULATION_SECONDS",
                                                            trials=task["budget"], maximum=3600)
                players.append(entry)
        summaries = card.common_summary()
        if operational:
            team["joint_events"] = card.joint_events()
            team["team_joint_sog_goals"]["query"] = "POINTWISE_ON_IMMUTABLE_RECIPE"
            team["team_joint_sog_goals"]["retained_points"] = len(team["team_joint_sog_goals"]["probabilities"])
            sample = card.sample(16, 0, sampler="corrected")
            for entry in players:
                if entry["player_id"] is not None:
                    entry["name"] = doc.get("player_names", {}).get(entry["side"], {}).get(str(entry["player_id"]))
    result = {"forecast": team, "players": players, "expected_roster": expected,
            "reconciliation": summaries, "calculation": {"model_seconds": card.kernel_seconds,
                "total_seconds": perf_counter()-start, "seed": task["seed"], "budget": task["budget"],
                "blocks": [b["seed"] for b in card.record["blocks"]],
                "sources_read": dict(guard.read_tables), "scenarios": task["budget"]*2,
                "kernel_implementation": task["implementation_version"], "versions": doc["identities"],
                "input_sha256": task["proof"], "outcomes_opened": False}}
    if operational:
        result["release_protocol"] = "R2.1"
        result["scenario_check"] = sample
        result["calculation"].update(
            joint_points_sha256=digest(team["team_joint_sog_goals"]["probabilities"]),
            joint_events_sha256=digest(team["joint_events"]), scenario_sha256=digest(sample),
            nll_capabilities={"full_joint_personal_sog_goals": "NOT_IMPLEMENTED",
                              "arbitrary_player_compound": "NOT_IMPLEMENTED"},
            latest_fact_date=card.rate["latest_fact"], roster_sha256=digest(expected["players"]),
            normalizer_sha256=card.record["normalizer_sha256"])
    if "reserve" in doc:
        contract.require(operational, "RESERVE_OUTSIDE_LIVE_FORECAST")
        result["expected_roster"] = expected | dict(players=main, version=digest(main))
        result = extend(result, expected, doc["reserve"], slot_times(card), SHARE, fixture["game_id"])
        result["calculation"]["total_seconds"] = perf_counter() - start
    if operational and (request := doc.get("unified_elo")):
        # Данные вратарей сохраняем отдельно от основного распределения

        contract.require(request["alpha"] == 0., "PRIMARY_OUTCOME_ADJUSTMENT_DISABLED")
        _, goals, _, _, error = card.team
        result["unified_adjustment"] = tilt_score(
            goals, 0., request["q_elo"], error=error, unavailable=request.get("reason")
        ).diagnostics()
    contract.require(not guard.attempts and guard.network_attempts == 0, "PREGAME_KERNEL_READ_FORBIDDEN_RESOURCE")
    return result


def main(argv):
    project = Path(argv[0]).resolve()
    source, result = (Path(s).resolve() for s in argv[1:3])
    if not source.is_relative_to(project) or not result.is_relative_to(project):
        raise ValueError("Calculation input and output must be in the workspace")
    value = project_approved(project, read_json(source))
    payload = json_bytes(value)
    if result.suffix == ".gz":
        payload = gzip.compress(payload, compresslevel=1, mtime=0)
    atomic_write(result, payload)
    return 0


# Запуск дочернего процесса и проверка результата
MIXED_METHOD = "elo-and-frozen-personal-v1"
MAX_CONCURRENT = 3
MAX_SECONDS = 160


def parallelism(previous):
    """Пока замеров меньше трёх, берём исходный лимит.
    Затем учитываем доступную память, расход на процесс
    и число логических процессоров."""
    available = min(16 * 1024**3, psutil.virtual_memory().available) - 2 * 1024**3
    runs = [r for r in previous if r.get("processes", 0) >= 4 and r.get("peak_tree_rss_bytes")]
    if len(runs) < 3:
        return MAX_CONCURRENT
    process_memory = max(512 * 1024**2, max(r["peak_tree_rss_bytes"] / r["processes"] for r in runs[-10:]))
    return max(1, min(8, (psutil.cpu_count() or 2) - 1, int(available / (process_memory * 1.65))))


def guard_files(project, fixture, package):
    results = []
    for path, keys in (
        (REGISTER, (("admissions", str(fixture["season"])), ("inputs", str(fixture["game_id"])))),
        (f"{PLAYER_STORE}/rosters.json", ((fixture["home"], "players_sha256"), (fixture["away"], "players_sha256"))),
    ):
        try:
            doc = read_json(project / path)
        except FileNotFoundError:
            doc = {}
        results.extend(doc.get(group, {}).get(key) for group, key in keys)
    refs = {reference["file"]: reference["sha256"] for reference in (*package["sources"].values(), *package["task"]["allow"].values())}
    for name, signature in refs.items():
        if input_hash(input_path(inside(project, name))) != signature:
            raise ValueError(f"PERSONAL_INPUT_OBJECT_CHANGED {name}")
    return digest(results)


@contextmanager
def _process(args, project, env, log, launch):
    if launch is not None:
        with launch(args, cwd=project, env=env, log=log) as process:
            yield process
    else:
        with log.open("wb") as stream, subprocess.Popen(
                args, cwd=project, env=env, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as process:
            yield process


def compute(project, directory, doc, *, worker_module="services.forecast_job", launch=None, stop_at=None):
    if stop_at is not None and monotonic() >= stop_at:
        raise TimeoutError("PERSONAL_COMPUTE_WINDOW_CLOSED")
    with TemporaryDirectory(prefix=".personal-", dir=directory) as work:
        work = Path(work)
        source, result = work / "prepared.json", work / "projection.json.gz"
        atomic_write(source, json_bytes(doc))
        args = [sys.executable, "-B", "-m", worker_module, str(project), str(source), str(result)]
        peak, processes, total_rss, total_processes, cpu = 0, 0, 0, 0, 0.
        worker_rss = 0
        system_min = psutil.virtual_memory().available
        all_scopes = True
        started = monotonic()
        log = work / "worker.log"
        env = environment()
        env["PYTHONPATH"] = os.pathsep.join((str(Path(__file__).resolve().parents[1]), env["PYTHONPATH"]))
        with _process(args, project, env, log, launch) as proc:
            cpu_before = proc.cpu_before if launch is not None else 0.
            worker_reused = proc.reused if launch is not None else False
            try:
                while proc.poll() is None:
                    if stop_at is not None and monotonic() >= stop_at:
                        raise TimeoutError("PERSONAL_COMPUTE_WINDOW_CLOSED")
                    state = resources()
                    project_state = capacity.sample(project, cached=True)
                    total_rss = max(total_rss, project_state["rss_bytes"])
                    total_processes = max(total_processes, project_state["processes"])
                    system_min = min(system_min, project_state["system_available_bytes"])
                    all_scopes &= not project_state["unmeasured"]
                    try:
                        child = psutil.Process(proc.pid)
                        cpu_time = child.cpu_times()
                        cpu = max(cpu, cpu_time.user + cpu_time.system - cpu_before)
                        worker_rss = max(worker_rss, child.memory_info().rss)
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                    peak = max(peak, state["tree_rss_bytes"])
                    processes = max(processes, state["processes"])
                    if (total_rss > capacity.MEMORY_LIMIT or total_processes > capacity.MAX_PROCESSES
                            or system_min < capacity.SYSTEM_RESERVE or peak > state["memory_limit"]
                            or monotonic()-started > MAX_SECONDS):
                        raise OSError("PERSONAL_COMPUTE_RESOURCE_LIMIT")
                    try:
                        proc.wait(.25)
                    except subprocess.TimeoutExpired:
                        pass
                if proc.returncode != 0:
                    raise ValueError(log.read_bytes()[-1400:].decode("utf-8", errors="replace"))
            finally:
                stop_process(proc)
        with gzip.open(result, "rt", encoding="utf-8") as source:
            value = json.load(source)
    if value["calculation"]["input_sha256"] != doc["task"]["proof"]:
        raise ValueError("PERSONAL_COMPUTATIONAL_INPUT_MISMATCH")
    return value, {"peak_tree_rss_bytes": peak, "processes": processes, "worker_seconds": monotonic()-started,
                   "project_peak_rss_bytes": total_rss, "project_peak_processes": total_processes,
                   "minimum_system_available_bytes": system_min, "worker_cpu_seconds": cpu,
                   "resource_scopes_measured": all_scopes, "numerical_threads": 1,
                   "worker_peak_rss_bytes": worker_rss, "worker_session_reused": worker_reused}


def assemble(directory, write_object, fixture, job, base_job, elo, prepared, value, at):
    """Данные храним отдельно от индекса.
    Обе записи процесса фиксируем вместе."""
    digestable = value["calculation"]
    law = dict(value, calculation={k: v for k, v in digestable.items() if not k.endswith("seconds")})
    values = law["forecast"]["regulation_outcomes"]["probabilities"]
    seed = law["calculation"]
    version = digest([job["revision"], prepared.fingerprint, seed["input_sha256"], seed["versions"], seed["blocks"]])
    game_id = fixture["game_id"]
    common = {"schema": 2, "game_id": game_id, "revision": job["revision"], "input_id": job["input_id"],
              "identity": {k: fixture.get(k) for k in IDENTITY}, "inputs_known_at": prepared.available_at,
              "information_mode": "prospective", "scope": SCOPE}
    blended = elo | {"method": "PERSONAL_ELO", "model_version": MIXED_METHOD,
                     "probabilities": {k: .5*elo["probabilities"][k] + .5*values[k] for k in OUTCOMES},
                     "elo_probabilities": elo["probabilities"], "personal_probabilities": values,
                     "personal_game_id": game_id, "personal_forecast_version": version, "elo_weight": .5}
    if not valid_outcome(blended):
        raise ValueError("INVALID_PERSONAL_ELO")
    mixed_key = digest([job["key"], base_job["key"], MIXED_METHOD])
    outdoor = common | {"kind": "outcome", "job_key": mixed_key, "method_version": MIXED_METHOD,
                        "forecast": blended, "elo_release_id": base_job["receipt"]["release_id"]}
    outcome_id = digest(outdoor)
    details = common | law | {"kind": "detail", "job_key": job["key"], "method_version": job["method_version"],
                             "forecast_version": version, "outcome_release_id": outcome_id,
                             "as_of": prepared.package["as_of"], "sources": prepared.package["sources"],
                             "admission_sha256": prepared.package["admission_sha256"]}
    if value.get("release_protocol") == "R2.1":
        passport = digest(prepared.package)
        details["calculation_recipe"] = {"file": f"{WORK}/input_objects/{passport}.json", "sha256": passport}
        details["information_cutoff"] = prepared.package["information_cutoff"]
    validate_detail(details | {"calculated_at": at.isoformat()}, blended)
    outcome_version = write_object(directory, outdoor)
    detail_version = write_object(directory, details)
    assert outcome_version == outcome_id
    return {"detail": detail_version, "outcome": outcome_version, "outcome_key": mixed_key,
            "base_outcome_key": base_job["key"], "guard": None}


def available_result(reader, entry, rev, fingerprint):
    for key in reversed(entry["published"]):
        job = entry["jobs"][key]
        if job["kind"] == "detail" and job["revision"] == rev and job.get("prepared_key") == fingerprint:
            try:
                recorded = reader.object(job["receipt"])
                if recorded.get("elo_adjustment", {}).get("effective_alpha"):
                    continue
                validate_detail(recorded)
                fields = ("forecast", "players", "reconciliation", "expected_roster", "calculation")
                optional = ("release_protocol", "scenario_check")
                return ({k: recorded[k] for k in fields} | {k: recorded[k] for k in optional if k in recorded}
                        | {"reused_release_id": recorded["release_id"]})
            except (OSError, KeyError, TypeError, ValueError):
                continue
    return None


def base_outcome(project, calendar, index, job, clock):
    return Reader(project, calendar=calendar, index=index, at=clock()).object(job["receipt"])["forecast"]


def assemble_unified(directory, write_object, fixture, job, prepared, value, request, calculated_at):
    package = prepared.package
    if request["alpha"] != 0 or value.get("unified_projection") is not None:
        raise ValueError("PRIMARY_OUTCOME_ADJUSTMENT_DISABLED")
    baseline = {key: value[key] for key in ("forecast", "players", "expected_roster", "reconciliation", "calculation",
                                             "release_protocol", "scenario_check")}
    identity = {key: fixture.get(key) for key in IDENTITY}
    passport = digest(package)
    common = {"schema": 3, "kind": "detail", "game_id": fixture["game_id"], "revision": job["revision"],
              "input_id": job["input_id"], "method_version": job["method_version"], "identity": identity,
              "inputs_known_at": prepared.available_at, "information_mode": "prospective", "scope": SCOPE,
              "publication_protocol": PROTOCOL, "model_version": request["policy_version"], "as_of": package["as_of"],
              "sources": package["sources"], "admission_sha256": package["admission_sha256"],
              "information_cutoff": package["information_cutoff"],
              "calculation_recipe": {"file": f"{WORK}/input_objects/{passport}.json", "sha256": passport}}
    if value.get("reused_release_id"):
        common["baseline_numeric_source"] = value["reused_release_id"]
    base_score = baseline["forecast"]["score_pair"]
    diagnostics = value.get("unified_adjustment")
    if diagnostics is None:
        diagnostics = tilt_score(base_score["probabilities"], request["alpha"], request["q_elo"],
                                 error=base_score["absolute_probability_error"], unavailable=request.get("reason")).diagnostics()
    if diagnostics["effective_alpha"]:
        raise ValueError("PRIMARY_OUTCOME_ADJUSTMENT_DISABLED")

    calculation = {k: v for k, v in baseline["calculation"].items() if not k.endswith("seconds")}
    projection_data = baseline["forecast"]
    calculation.update(joint_points_sha256=digest(projection_data["team_joint_sog_goals"]["probabilities"]),
                       joint_events_sha256=digest(projection_data["joint_events"]), scenario_sha256=digest(baseline["scenario_check"]))
    evidence = {k: v for k, v in request.items() if k not in {"alpha", "reason", "q_elo"}} | diagnostics
    if request.get("reason"):
        evidence["elo_input_status"] = request["reason"]
    version = digest([common["model_version"], job["revision"], prepared.fingerprint, calculation["input_sha256"],
                      calculation["blocks"], evidence, digest(projection_data["score_pair"]["probabilities"])])
    detail = common | baseline | {"calculation": calculation, "job_key": job["key"], "forecast_version": version,
                                "elo_adjustment": evidence}
    validate_detail(detail | {"calculated_at": calculated_at})
    receipt = write_object(directory, detail)

    return {"detail": receipt,
            "public_policy_version": request["policy_version"], "effective_alpha": 0.}


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
