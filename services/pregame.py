import csv
import gzip
import json
import os
from collections import Counter, defaultdict, deque
from contextlib import ExitStack, closing
from dataclasses import dataclass
from datetime import date
from functools import cached_property, lru_cache, partial
from itertools import groupby
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import psutil
from ice_engine.baselines import gate, parent
from ice_engine.baselines import model as baseline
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
from ice_engine.core.state import TABLES, inside
from ice_engine.forecast.allocation import history as role_history
from ice_engine.forecast.direct import contract as direct_spec
from ice_engine.forecast.direct import inputs as direct_inputs
from ice_engine.forecast.direct import model as direct
from ice_engine.forecast.history import contract as final
from ice_engine.forecast.history import inputs as selection
from ice_engine.forecast.history import parents, seed, timeline
from ice_engine.forecast.ice_time import observations as ice_time_observations
from ice_engine.forecast.personal import history as allocation
from ice_engine.forecast.personal import profiles as allocation_profile
from ice_engine.forecast.personal.history import Rolling, actor_facts, admit
from ice_engine.forecast.runtime import contract, registry as forecast_registry
from ice_engine.forecast.runtime.cli import installed_runtime
from ice_engine.forecast.score import goals as anchor
from ice_engine.forecast.score import inputs as conditional
from ice_engine.individual import factor, timebank
from ice_engine.individual import fit as individual
from ice_engine.individual.lineup import CAPACITY
from ice_engine.individual.storage import read_game
from ice_engine.recovery import raw
from ice_engine.recovery.facts import derive_game
from ice_engine.recovery.store import Writer, descriptor, reader
from ice_engine.roster import history as roster
from ice_engine.roster import inputs as roster_inputs
from ice_engine.selection.facts import channels
from ice_engine.selection.history import State
from ice_engine.source_archive import contract as sc
from ice_engine.source_archive.index import CLOCK
from ice_engine.sources.moneypuck import STORE as PLAYER_DIR
from ice_engine.sources.moneypuck import _reference
from ice_engine.sources.teams import FINAL
from ice_engine.team import data as team_data
from ice_engine.team.partitions import PACK, documents, receipt
from threadpoolctl import threadpool_limits

from . import DETAIL_INPUT_DIRECTORY as WORK
from .direct_training import SEALED_DIRECT, accepted_sources, prepare_direct, publisher, training_keys
from .direct_training import WORK as DIRECT_WORK
from .fixtures import IDENTITY, LEAGUE_ZONE, classify, instant, now_utc, revision, season_for
from .fixtures import load as prior_schedule
from .model_registry import (
    APPROVED,
    FEATURE_VERSION,
    FROZEN_MONTHS,
    REGISTER,
    InputError,
    admitted,
    current,
    inspect_direct,
    matches_direct,
    reproduced,
)
from .model_registry import checked_input as checked
from .moneypuck import VERSION as roster_policy
from .moneypuck import apply, apply_confirmed, confirmed_inputs, include_reserve, weights
from .outcome_policy import ABSENT, DETAIL_MISSING
from .releases import _database

OUTER_SHA = "b03fd93cff5715039ece73988b83683c914f2ec60542d6c37bd5471bfa91d802"
RELEASE_HISTORY = "32b48ab9ba5526c5f58354fcf44b52cc034b0a02c60782e01a35d370aaac7e00"
RELEASE_HISTORY_SHA = "85763463b659dcca07dacd557e0f23b32b8d4748ac464262710d881abf035737"
CLOSING_RATES = dict(file=f"{TABLES}/personal_goal_allocation/objects/a78667922bdf43b8bc77e98be4497e81.sqlite",
                     sha256="5ef05f3ae06ca12395e5eb745a4514a601577f870a3c23ae069e61b27340ccff")


def frozen_calendar(project):
    p = project / FROZEN_MONTHS
    if file_hash(p) != OUTER_SHA:
        raise InputError("ARCHIVE_FORECAST_MANIFEST_CHANGED", FROZEN_MONTHS)
    return read_json(p)


def clock_state(state):
    people = {str(k): dict(reg=list(p.reg), full=list(p.full), strength=list(p.strength),
                           last=p.last.isoformat() if p.last else None, team=p.team, role=p.role)
              for k, p in state.people.items()}
    return dict(people=people, rate=state.rate.seal(), errors=state.errors, counts=state.counts,
                latest=state.latest, training=state.training)


def restore_clocks(data, blocks):
    state = seed.TimePast()
    state.blocks = blocks
    state.rate = individual.Rate(data["rate"])
    state.latest, state.training = data["latest"], data["training"]
    state.counts = Counter(data["counts"])
    for year, roles in data["errors"].items():
        state.errors[int(year)].update(roles)
    for k, row in data["people"].items():
        person = state.people[int(k)]
        for field in ("reg", "full", "strength"):
            setattr(person, field, deque(row[field], maxlen=20))
        person.last = date.fromisoformat(row["last"]) if row["last"] else None
        person.team, person.role = row["team"], row["role"]
    return state


def save_closed(path, numerics, state, meta):
    data = dict(baseline=state.baseline.seal(), roster=state.roster.seal(),
                rate=[state.rate.version, state.rate.seal()], pi=[state.pi.version, state.pi.seal()],
                factor=state.factor.seal(), role=state.role.current(), time=clock_state(state.time),
                team=state.team, issued=state.issued, lineage=state.lineage,
                club={k: list(rows) for k, rows in state.club.items()},
                conversion=state.conversion.state())
    with numerics.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, *[arr for block in state.time.blocks for arr in block])
    numerics.with_suffix(".tmp").replace(numerics)
    atomic_write(path, gzip.compress(json_bytes(dict(meta=meta | {"numerics_sha256": file_hash(numerics)}, state=data)),
                                    compresslevel=4, mtime=0))


def load_closed(path, numerics):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        doc = json.load(stream)
    if file_hash(numerics) != doc["meta"]["numerics_sha256"]:
        raise InputError("HISTORICAL_CHECKPOINT_NUMERICS_CHANGED", numerics.name)
    with np.load(numerics, allow_pickle=False) as archive:
        blocks = list(zip(*(iter(archive[k] for k in archive.files),) * 3, strict=True))
    data = doc["state"]
    return SimpleNamespace(
        baseline=baseline.History(data["baseline"]["model_version"], data["baseline"]),
        roster=roster.History(data["roster"]["version"], data["roster"]),
        rate=individual.History("rate_obs", *data["rate"]),
        pi=individual.History("pi_obs", *data["pi"]),
        factor=factor.Past(data["factor"]), role=role_history.History(data["role"]),
        time=restore_clocks(data["time"], blocks), team=data["team"],
        issued={int(k): x for k, x in data["issued"].items()}, lineage=data["lineage"],
        club={k: deque(rows, maxlen=20) for k, rows in data["club"].items()},
        conversion=Rolling(data["conversion"])), doc["meta"]


def remember_clubs(clubs, day, gid, teams, counts):
    """Сохраняем исходную структуру истории команды и опубликованные маски."""
    for i, club in enumerate(teams):
        sog, goals = counts[i]
        against, conceded = counts[1-i]
        clubs.setdefault(club, deque(maxlen=20)).append(
            [day, gid, teams[1-i], sog, against, goals, conceded])


def replay(project, *, progress=None):
    project = Path(project).resolve()
    accepted = frozen_calendar(project)
    cutoff_end = max(accepted["forecast_by_day"])
    basis = digest([OUTER_SHA, CLOSING_RATES["sha256"], file_hash(Path(__file__))])
    directory = project / DIRECT_WORK / "history"
    directory.mkdir(parents=True, exist_ok=True)
    snapshot, numerics = directory / (basis + ".json.gz"), directory / (basis + ".npz")
    if snapshot.is_file():
        return load_closed(snapshot, numerics)
    released = directory / (RELEASE_HISTORY + ".json.gz")
    if released.is_file():
        if file_hash(released) != RELEASE_HISTORY_SHA:
            raise InputError("HISTORICAL_CHECKPOINT_CHANGED", released.name)
        state, meta = load_closed(released, directory / (RELEASE_HISTORY + ".npz"))
        if (meta["source_sha256"] != OUTER_SHA or meta["conversion_source"]["sha256"] != CLOSING_RATES["sha256"]
                or meta["max_archive_day"] != cutoff_end or meta["reviewed_matches"] != accepted["calendar"]
                or meta["versions"] != accepted["source_versions"] or timeline.checkpoints(state) != meta["model_state"]):
            raise InputError("HISTORICAL_CHECKPOINT_MISMATCH", released.name)
        return state, meta
    with state_lock(directory, wait=False), threadpool_limits(limits=1):
        if snapshot.is_file():
            return load_closed(snapshot, numerics)
        started = perf_counter()
        state = seed.Initial(SimpleNamespace(project=project, parents=parents.release(project)))
        state.club = {}
        for row in state.team:
            frame = row["frame"]
            remember_clubs(state.club, frame["day"], frame["id"], [x["team"] for x in frame["sides"]], row["values"])
        current_fit, current_month, games = None, None, 0
        for day, refs in sorted(accepted["forecast_by_day"].items()):
            month = day[:7]
            if month != current_month:
                state.time.finish_month()
                current_fit, = documents(checked(project, accepted["monthly_fits"][month]), "monthly")
                current_month = month
                if progress:
                    progress(month, games)
            pre = list(documents(checked(project, dict(file=refs["pregame_file"], sha256=refs["pregame_sha256"])),
                                 "pregame"))
            obs = list(documents(checked(project, dict(file=refs["outcome_file"], sha256=refs["outcome_sha256"])),
                                 "outcomes"))
            if any(row["day"] != day or row["season"] not in (2024, 2025) for row in obs):
                raise InputError("DATED_ARCHIVE_DAY_MISMATCH", day)
            timeline.add_history(state, day, pre, obs, current_fit)
            for row in obs:
                v2 = row["v2"]
                if v2["history_allowed"]:
                    remember_clubs(state.club, day, row["game_id"], v2["teams"],
                                   list(zip(v2["legacy"]["N"], v2["legacy"]["G"], strict=True)))
            games += len(pre)
        state.time.finish_month()
        window, = documents(checked(project, CLOSING_RATES), "window")
        state.conversion = Rolling(window)
        if state.conversion.latest > cutoff_end or games != accepted["calendar"]:
            raise InputError("DATED_ARCHIVE_SCOPE_MISMATCH", cutoff_end)
        meta = dict(max_archive_day=cutoff_end, reviewed_matches=games, model_state=timeline.checkpoints(state),
                    duration_seconds=perf_counter()-started, source=FROZEN_MONTHS, source_sha256=OUTER_SHA,
                    conversion_source=CLOSING_RATES, versions=accepted["source_versions"],
                    archived_numerics=direct_spec.PARENT_ROOT)
        save_closed(snapshot, numerics, state, meta)
        return state, meta


PARAMETERS = (
    f"{TABLES}/personal_goal_allocation/"
    f"parameters_{contract.PARAMETER}.json"
)
DIRECT_MANIFEST = f"{direct_spec.ROOT}/{anchor.PARENT}/evidence/direct_fit_manifest.json"
SCHEMA = "nhl.personal.pregame.v1"


def _require(test, resource):
    if not test:
        raise InputError("INCOMPATIBLE_PREGAME_INPUT", resource)


def _same_reference(first, second):
    return all(first.get(key) == second.get(key) for key in ("file", "sha256"))


def _read_optional(path, default):
    try:
        return read_json(path)
    except FileNotFoundError:
        return default


@dataclass(frozen=True)
class Prepared:
    fingerprint: str
    available_at: str
    status: str
    resource: str | None
    context: dict
    package: dict | None = None
    retry: bool = False


class Inputs:
    def __init__(self, project, at, profiles=None):
        self.project = project
        self.at = at
        self.profiles = profiles or {}
        self.files = forecast_registry.Sources(project)
        self.register_error = None
        try:
            self.registry = _read_optional(project / REGISTER, {})
            if self.registry and self.registry["schema"] != SCHEMA:
                raise ValueError("DETAIL_INPUT_REGISTRY_SCHEMA")
        except ABSENT as error:
            self.registry = {}
            self.register_error = str(error)

    @cached_property
    def installed_fits(self):
        archived = _read_optional(self.project / DIRECT_MANIFEST, {})
        operational = {
            f"{season}/{anchor.DIRECT}": row["direct_fit"] for season, row in self.registry.get("admissions", {}).items()
            if row.get("admission_version") == "UPCOMING_R2" and row.get("identities") == APPROVED
            and row.get("direct_fit")
        }
        return archived | operational

    @cached_property
    def parameter_status(self):
        path = self.project / PARAMETERS
        if not path.is_file():
            return {"expected": contract.PARAMETER, "status": "MISSING"}
        try:
            freeze = read_json(path)
            payload = freeze["payload"]
            state = ("VERIFIED" if freeze["parameter_version"] == digest(payload) == contract.PARAMETER
                     and payload["tau"] == 150 and payload["b"] == contract.r11.r10.B else "INCOMPATIBLE")
            return {"expected": contract.PARAMETER, "status": state, "file": PARAMETERS, "sha256": file_hash(path),
                    "frozen_at": freeze["frozen_at"], "tau": payload["tau"], "b": payload["b"]}
        except ABSENT:
            return {"expected": contract.PARAMETER, "status": "UNREADABLE"}

    @lru_cache(maxsize=16)
    def admission(self, season, kind):
        if kind != 2:
            raise InputError("UNSUPPORTED_GAME_TYPE", "REGULATION_REGULAR_SEASON")
        row = self.registry.get("admissions", {}).get(str(season))
        if row is None:
            if f"{season}/{anchor.DIRECT}" not in self.installed_fits:
                raise InputError(DETAIL_MISSING, f"{anchor.DIRECT}/fit/{season}; training_season={season-1}")
            raise InputError("PARAMETER_ADMISSION_UNAVAILABLE", f"{REGISTER}#admissions/{season}")
        stamp = instant(row.get("registered_at"))
        _require(stamp is not None and stamp <= self.at and row["season"] == season and row["game_types"] == [2]
                 and row["identities"] == APPROVED, f"parameter admission for {season}")
        _require(self.parameter_status["status"] == "VERIFIED"
                 and instant(self.parameter_status["frozen_at"]) <= stamp, PARAMETERS)
        reference = row["direct_fit"]
        path, _ = self.files.address(reference)
        model = inspect_direct(path, reference["sha256"])
        if row.get("weekly_run"):
            active = admitted(self.project, row["weekly_run"])
            _require(reference == active["direct_fit"] and active["season"] == season
                     and row["team_time_fits"] == [active["monthly"]["fit"]]
                     and model["season"] == model["training_season"] == season
                     and model["max_day"] < row["month_cutoff"] and model["variant"] == anchor.DIRECT
                     and model["features"] == list(direct_spec.FEATURES) and model["cohort"] == "VALID_V2"
                     and 0 < model["q"] < 1, "weekly fit admission")
        else:
            _require(matches_direct(model, season), f"{anchor.DIRECT}/fit/{season}")
        _require(bool(row.get("team_time_fits")), f"dated team and time coefficients for {season}")
        if row.get("admission_version") == "UPCOMING_R2":
            latest = self.at.astimezone(LEAGUE_ZONE).date().isoformat()
            _require(len(row["team_time_fits"]) == 1, "monthly team and time coefficient version")
            fit_path, _ = self.files.address(row["team_time_fits"][0])
            fitted, = documents(fit_path, "monthly")
            effective = fitted["date"]
            limits = dates_of_fit(fitted)
            _require(effective == row["month_cutoff"] and effective <= latest
                     and limits == row["component_max_facts"] and all(d and d < effective for d in limits.values())
                     and all(fitted[k]["cutoff"] == effective for k in limits)
                     and fitted["team_s"]["train_matches"] > 0 and fitted["team_g"]["train_matches"] > 0
                     and fitted["time"]["model"] and fitted["team_factor"]["matches"] > 0,
                     f"team and time coefficient contents for {season}")
        return row

    def _package(self, addr, fixture, admission, profiles):
        path, _ = self.files.address(addr)
        doc = read_json(path)
        game_id = fixture["game_id"]
        start = instant(fixture["start_time_utc"])
        cutoff = instant(doc["as_of"])
        _require(doc["schema"] == SCHEMA and doc["fixture"] == {k: fixture.get(k) for k in IDENTITY}
                 and doc["schedule_revision"] == revision(fixture) and doc["admission_sha256"] == digest(admission)
                 and doc["direct_fit_sha256"] == admission["direct_fit"]["sha256"]
                 and doc["identities"] == APPROVED and cutoff is not None and cutoff <= self.at < start
                 and instant(admission["registered_at"]) <= cutoff, "fixture, cutoff and admission")
        if doc.get("mode") == "prospective":
            _require(doc.get("weekly_run") == admission.get("weekly_run"), "weekly recipe version")
            _require(doc["information_cutoff"] <= min(fixture["date"], cutoff.astimezone(LEAGUE_ZONE).date().isoformat())
                     and admission["month_cutoff"] <= doc["information_cutoff"],
                     "operational information cutoff")
        versions = {side: profile.get("sha256") for side, profile in profiles.items()}
        if doc["profile_versions"] != versions:
            raise InputError("PREPARED_JOINT_RECIPE_OUTDATED", f"{REGISTER}#inputs/{game_id}/profile_versions")
        expected_roster = doc["expected_roster"]
        names = expected_roster["players"]
        _require(set(names) == {"HOME", "AWAY"} and all(
            len(values) >= 2 and values == sorted(set(values)) and all(type(player_id) is int and player_id > 0 for player_id in values)
            for values in names.values()) and not set(names["HOME"]).intersection(names["AWAY"])
            and expected_roster["version"] == digest(names) and instant(expected_roster["as_of"]) <= cutoff
            and expected_roster["sources"], "independent expected roster")
        task = doc["task"]
        expected = {k: fixture[k] for k in ("game_id", "season", "date")}
        game_data = task["game"]
        _require(all(game_data[k] == v for k, v in expected.items()) and game_data["fallback"] is False
                 and task["pregame_cutoff"] == fixture["date"]
                 and task["proof"] == digest({k: v for k, v in task.items() if k != "proof"}),
                 "prepared task identity")
        numerics = contract.r11.r10
        _require(all(task[k] == APPROVED[k] for k in ("parameter_version", "law_version",
            "implementation_version", "numerical_version"))
            and tuple(task[k] for k in ("seed", "budget", "b", "tau", "role_prior"))
            == (numerics.SEED, numerics.BUDGET, numerics.B, numerics.TAU, numerics.ROLE_PRIOR)
            and task["methods"] == {m: contract.r11.LAWS[m] for m in contract.r11.r7.METHODS},
            "frozen numerical versions")
        recipe = task["recipe"]
        _require(set(recipe) == {"year", "month", "games", "direct", "fit", "days", "versions", "numerical"}
                 and recipe["year"] == fixture["season"] and recipe["month"] == fixture["date"][:7]
                 and recipe["games"] == [game_id] and set(recipe["days"]) == {fixture["date"]}, "prepared recipe scope")
        _require(any(_same_reference(recipe["fit"], reference) for reference in admission["team_time_fits"]),
                 "team and time coefficient version")
        references = [(recipe["direct"], "direct"), (recipe["fit"], "monthly"),
                      (recipe["days"][fixture["date"]], "pregame"), (task["support"], "support"),
                      (task["rates"], "rates")]
        sources = doc["sources"]
        independent = [reference for reference in sources.values() if reference["role"] in {"TEAM_HISTORY", "PREGAME_ROSTER", "PLAYER_PROFILE"}]
        for side in ("HOME", "AWAY"):
            _require({reference["role"] for reference in independent if reference["side"] == side} ==
                     {"TEAM_HISTORY", "PREGAME_ROSTER", "PLAYER_PROFILE"}, f"dated sources for {side}")
        for reference in sources.values():
            stamp = instant(reference["known_at"])
            day_cutoff = doc.get("information_cutoff",
                                 min(fixture["date"], cutoff.astimezone(LEAGUE_ZONE).date().isoformat()))
            _require(stamp is not None and stamp <= cutoff and reference["max_game_date"] < day_cutoff,
                     "a past input source is dated after the cutoff")
            self.files.address(reference)
        tables = {r["file"] for r, _ in references}
        _require(set(tables) == set(task["allow"]) and "draw" not in task, "outcome-free input table allowlist")
        for r, table in references:
            _require(_same_reference(r, task["allow"][r["file"]]) and task["allow"][r["file"]]["tables"] == [table],
                     "outcome-free input table allowlist")
            self.files.address(r)
        if doc.get("mode") == "prospective":
            support_path, _ = self.files.address(task["support"])
            with closing(reader(support_path)) as db:
                certificate = read_game(db, "support", game_id)
            _require(certificate and certificate.get("section") == "OPERATIONAL_DATED"
                     and certificate.get("teams") == [fixture["home"], fixture["away"]]
                     and certificate["coordinate"] == game_data["coordinate"] and certificate["date"] == fixture["date"]
                     and all(p["certified"] for p in certificate["side_proof"]), "operational coordinate certificate")
        return doc

    def for_game(self, fixture):
        game_id = str(fixture["game_id"])
        year, kind = fixture["season"], fixture["game_type"]
        relevant = {side.upper(): self.profiles.get(fixture[side], {}) for side in ("home", "away")}
        prospect = {side: {k: doc.get(k) for k in ("candidates", "team_games", "sha256", "known_at")}
                    for side, doc in relevant.items()}
        key = self.registry.get("inputs", {}).get(game_id)
        scope = self.registry.get("admissions", {}).get(str(year))
        identity = digest([SCHEMA, self.parameter_status.get("sha256"), scope, key, self.register_error,
                           [doc.get("sha256") for doc in relevant.values()]])
        available = max((st for doc in relevant.values() if (st := instant(doc.get("known_at"))) is not None),
                        default=self.at)
        try:
            if self.register_error:
                raise InputError("DETAIL_INPUT_REGISTRY_UNREADABLE", REGISTER, retry=True)
            admission = self.admission(year, kind)
            if key is None:
                reason = self.registry.get("blockers", {}).get(game_id)
                if reason:
                    raise InputError(reason["code"], reason["resource"], retry=reason.get("retry", False))
                raise InputError("PREPARED_JOINT_RECIPE_UNAVAILABLE", f"{REGISTER}#inputs/{game_id}")
            package = self._package(key, fixture, admission, relevant)
            return Prepared(identity, package["as_of"], "READY", None, prospect, package)
        except InputError as error:
            return Prepared(identity, available.isoformat(), error.code, error.resource, prospect, retry=error.retry)
        except (OSError, KeyError, TypeError, ValueError) as error:
            return Prepared(identity, available.isoformat(), "DETAIL_RESOURCE_UNREADABLE", str(error), prospect, retry=True)

    def passport(self, season):
        latest = self.installed_fits.get(f"{season-1}/{anchor.DIRECT}")
        requested = self.installed_fits.get(f"{season}/{anchor.DIRECT}")
        installed = {}
        if latest:
            reference = {k: latest[k] for k in ("file", "sha256")}
            installed = inspect_direct(inside(self.project, reference["file"]), reference["sha256"]) | reference
        months = _read_optional(self.project / FROZEN_MONTHS, {}).get("monthly_fits", {})
        operational = self.registry.get("admissions", {}).get(str(season), {})
        return {"requested_season": season, "parameter": self.parameter_status, "feature_schema_version": FEATURE_VERSION,
                "features": list(direct_spec.FEATURES), "expected_direct": {"variant": anchor.DIRECT, "season": season,
                    "training_season": season-1, "type": 2, "scheme": "PREVIOUS_SEASON_ONLY"},
                "registered_historical_seasons": sorted({int(k.split("/")[0]) for k in self.installed_fits}),
                "latest_installed_direct": installed, "direct_fit_for_requested_season": f"{season}/{anchor.DIRECT}" in self.installed_fits,
                "current_direct_fit": requested, "current_team_time_fit": operational.get("team_time_fits"),
                "current_month_cutoff": operational.get("month_cutoff"),
                "latest_team_time_fit": months[max(months)] if months else None,
                "latest_candidate_applies": bool(installed and matches_direct(installed, season)),
                "direct_manifest_sha256": file_hash(self.project / DIRECT_MANIFEST) if self.installed_fits else None,
                "admission_registry": REGISTER, "admitted": str(season) in self.registry.get("admissions", {})}


METRICS = ("sog", "goals")
OLD = dict(team_game_facts=[], player_game_facts=[])
OLD_EVALUATION = dict(team=[], players=[], groups=[], pool=[])
R2_SHA = "ebdcc0402f3cdf6491f21f79cdaa1922123b20d998604e3265034c5904480aec"


def selection_manifest(project):
    p = project / parent.PARENT_PATH / "evidence/recovery_manifest.json"
    if file_hash(p) != R2_SHA:
        raise InputError("RECOVERY_MANIFEST_CHANGED", p.name)
    return read_json(p)


def selected_checkpoint(project, month):
    refs = selection_manifest(project)["partitions"]
    reference = next(r for r in refs if r["descriptor"]["kind"] == "history" and r["descriptor"]["month"] == month)
    p = inside(project, reference["file"])
    if file_hash(p) != reference["sha256"]:
        raise InputError("DATED_FEATURE_CHECKPOINT_CHANGED", reference["file"])
    return restore_selection_checkpoint(project, p), reference


def restore_selection_checkpoint(project, p):
    with closing(reader(p)) as db:
        tag, = db.execute("SELECT state_sha256 FROM history_checkpoint").fetchone()
    return State.restore(read_json(project / "config/features.json"), (p, tag))


def normalized_games(path, family, eligible):
    result = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        source = csv.reader(stream)
        mapping = raw.indexes(next(source), family)
        cols = list(mapping.values())
        id_col = mapping["gid"]
        season_col = mapping["season"]
        bad = Counter()
        for line, row in enumerate(source, start=1):
            game_id = raw.integer(row[id_col])
            if family == "shots":
                game_id = raw.event_game(raw.integer(row[season_col]), game_id)
            if game_id not in eligible:
                continue
            x = raw.normalize([row[i] for i in cols], family, mapping, bad)
            result[game_id].append(x | {"source": path.name, "row_no": line})
    return result


def _official_duration(fixture, normal, event_proof):
    last = fixture["last_period_type"]
    if last not in {"REG", "OT", "SO"}:
        raise InputError("OFFICIAL_REGULATION_SCOPE_UNKNOWN", str(fixture["game_id"]))
    end = event_proof["reg_score"]["end"]
    # Определяем длительность матча по данным последнего периода
    clock_end = 3600 if last == "REG" else 3900 if last == "SO" else normal["d"]
    if last == "OT" and (type(clock_end) is not int or clock_end <= 3600):
        clock_end = None
    return normal | dict(kind="REG60" if last == "REG" else last, d=clock_end, completion=True,
                         d_max=0 if last == "REG" else 300 if clock_end is None else clock_end-3600,
                         quality="CONFIRMED", reason="CALENDAR_TERMINAL_PERIOD", after_reg_score=end)


def _can_admit(calendar_game, moneypuck_game):
    if (calendar_game["state"] not in FINAL or calendar_game["team_resolution"] != "known" or calendar_game["game_type"] != 2
        or calendar_game["last_period_type"] not in {"REG", "OT", "SO"} or len(calendar_game["final_score"] or []) != 2):
        return "UNCONFIRMED_FINAL_CALENDAR"
    if any(moneypuck_game[k] != calendar_game[k] for k in ("date", "home", "away", "season")):
        return "CALENDAR_MONEYPUCK_IDENTITY_CONFLICT"
    if moneypuck_game["goals"] is not None:
        final_score = calendar_game["final_score"]
        expected = [min(final_score)]*2 if calendar_game["last_period_type"] in {"OT", "SO"} else final_score
        if moneypuck_game["goals"] != expected:
            return "CALENDAR_MONEYPUCK_REGULATION_SCORE_CONFLICT"
    return None


def admit_completed(game, money, layers, known_at):
    actual = {family: rows.get(game["game_id"], []) for family, rows in layers.items()}
    if not actual["skaters"] or not actual["goalies"]:
        return None, "MONEYPUCK_GAME_PROTOCOL_UNAVAILABLE"
    frame = dict(game_id=game["game_id"], game_date=game["date"], season=game["season"],
                 home=game["home"], away=game["away"], game_type=2, calendar_status="KNOWN",
                 as_of_date=game["date"], hard_conflict=False, pregame_sha256=None,
                 duration_class={"REG": "REG60", "OT": "OT", "SO": "SO"}[game["last_period_type"]],
                 completion_status="FINAL_ATTESTED")
    recovered = derive_game(frame, actual, defaultdict(list), OLD, OLD_EVALUATION, archive_preferred=False,
                            duration_override=lambda _g, normal, _t, _r, _i, _gt, ev, _b: _official_duration(game, normal, ev))
    duration = recovered["duration"]
    timing = dict(details=duration, gameplay_duration_seconds=duration["d"])
    events = [dict(team=r["team"], player_id=r["player"], goals=r["goals"],
                   source_id=r["source"], source_row=r["row_no"]) for r in recovered["scoring"]["reg"]]
    sides, people, _ = channels(game["game_id"], frame, timing, recovered["sides"], recovered["skater_rows"],
                                recovered["goalie_rows"], [], OLD, events, {})
    for i, club in enumerate((game["home"], game["away"])):
        for metric, field in zip(METRICS, ("shots", "goals"), strict=True):
            expected = money[field]
            row = sides[club]["counts"][metric]
            if expected is not None and row[0] is not None and row[0] != expected[i]:
                return None, "REGULATION_COUNTS_DISAGREE_WITH_INDEPENDENT_TOTALS"
    skaters = {(p["team"], p["player"]): p for p in recovered["skater_rows"]}
    situations = defaultdict(lambda: defaultdict(list))
    for row in actual["skaters"]:
        situations[row["team"], row["player"]][row["situation"]].append([row["toi"], row["source"], row["row_no"]])
    actors = [(club, player_id, p) for club in (game["home"], game["away"]) for player_id, p in sorted(people[club].items())]
    return dict(frame=frame, sides=sides, actors=actors, skaters=skaters, lines=[r[:4] for r in recovered["lines"]],
                duration=duration, situations=situations, known_at=known_at), None


def sources(project, year, official, as_of, cutoff):
    path = project / "data/moneypuck/current.json"
    try:
        m = read_json(path)["seasons"][str(year)]
    except (FileNotFoundError, KeyError) as error:
        raise InputError("MONEYPUCK_SEASON_UNAVAILABLE", str(year), retry=True) from error
    if not (received := instant(m["checked_at"])) or received > as_of:
        raise InputError("MONEYPUCK_SNAPSHOT_AFTER_CUTOFF", str(year), retry=True)
    files = m["files"]
    names = {name: _reference(project, files, key) for name, key in
             dict(skaters=f"by_game/Skaters_{year}.csv", goalies=f"by_game/Goalies_{year}.csv",
                  lines=f"by_game/Lines_{year}.csv", shots=f"shots/shots_{year}.csv", games="games.json").items()}
    return collect_sources(project, official, as_of, cutoff, received, names)


def collect_sources(project, official, as_of, cutoff, received, names):
    facts, missing = {}, {}
    targets = {}
    moneypuck_games = {r["game_id"]: r for r in read_json(names["games"])["games"]}
    confirmed = confirmed_inputs(project, next(iter(moneypuck_games.values()))["season"], as_of) if moneypuck_games else {}
    # Отбор завершённых матчей, доступных на дату наблюдения
    for game_id, row in official["games"].items():
        game = row["game"]
        if game["date"] >= cutoff or game["state"] not in FINAL or instant(row["known_at"]) > as_of:
            continue
        moneypuck_game = moneypuck_games.get(int(game_id))
        why = _can_admit(game, moneypuck_game) if moneypuck_game else "MONEYPUCK_MATCH_FACTS_UNAVAILABLE"
        if why:
            missing[game_id] = why
        else:
            targets[int(game_id)] = (row, moneypuck_game)
    layers = {kind: normalized_games(p, kind, targets) for kind, p in names.items() if kind != "games"}
    for game_id, (row, moneypuck_game) in targets.items():
        known_at = max(received, instant(row["known_at"])).isoformat()
        fact, reason = admit_completed(row["game"], moneypuck_game, layers, known_at)
        if reason:
            missing[str(game_id)] = reason
        else:
            if game_id in confirmed:
                apply_confirmed(fact, confirmed[game_id])
            facts[game_id] = fact
    proof = dict(database={str(game_id):confirmed[game_id][2] for game_id in facts if game_id in confirmed},
                 moneypuck={k: {"file": p.relative_to(project).as_posix(), "sha256": p.stem}
                           for k, p in names.items()},
                 official_finals={str(game_id): r["signature"] for game_id, (r, _) in targets.items()},
                 maximum_known_at=max((r["known_at"] for r in facts.values()), default=None),
                 source_received_at=received.isoformat(), rejected=missing)
    return facts, proof


def training_observation(fixture, pools, team_frame, verified):
    """Приводим доступные данные прошлых матчей к формату временной шкалы."""

    game_id, day = fixture.game_id, fixture.day
    frame = dict(id=game_id, day=day, split=fixture.split)
    sides = verified["sides"]
    teams = [fixture.home, fixture.away]
    records = {team: {} for team in teams}
    for team, player_id, player_data in verified["actors"]:
        records[team][player_id] = player_data
    player_appearance_counts = Counter(player_id for team_players in records.values() for player_id, player_data in team_players.items() if player_data["role"] == "SKATER"
                   and (player_data["time"].get("full_play") == 1 or player_data["time"].get("reg_play") == 1))
    v2, base, shape, increments, observed_rates, observed_pi = [], [], [], [], [], []
    counts = [[sides[team]["counts"][metric][0] for metric in METRICS] for team in teams]
    for i, team in enumerate(teams):
        own = {roster_player["player_id"]: roster_player for roster_player in pools[team][1]}
        box = sides[team]["box"]
        actors = records[team]
        skater_clocks = [[player_id, gate.selected_role(player_data["position"]), player_data["time"].get("full"), player_data["time"].get("reg"),
                          player_data["time"].get("full_play"), player_data["time"].get("reg_play")]
                         for player_id, player_data in actors.items() if player_data["role"] == "SKATER"]
        report = roster_inputs.side_roster(box, skater_clocks, own, {player_id for player_id in player_appearance_counts if player_appearance_counts[player_id] > 1}, game_id, team)
        # В протоколе перенесённого матча могут быть игроки из обеих его частей
        # Подтверждённое время игрока учитываем отдельно от состава команды
        complete = (report["counts"] + report["outside_by_role"]
                    if report["complete"] and 0 < sum(report["counts"]) <= CAPACITY else None)
        shape.append([team, report["budget"] if complete else None, complete,
                      [[player_id, r, seconds, player_id not in own] for player_id, r, _, seconds, _, _ in report["actors"]]])
        named, rate_rows, pi_rows = [], [], []
        residual_shots, residual_goals = Counter(), Counter()
        observed_totals = [0, 0]
        duration = verified["duration"]
        for player_id, player_data in actors.items():
            seconds, played = player_data["time"].get("reg"), player_data["time"].get("reg_play")
            role = gate.selected_role(player_data["position"])
            player_shots, player_goals = (player_data["counts"][metric][0] for metric in METRICS)
            if player_data["role"] == "SKATER" and player_appearance_counts[player_id] <= 1:
                if player_id in own:
                    named.append([player_id, role, player_shots, player_goals, seconds if played == 1 else None, played])
                    if r := individual.rate_row(player_id, role, player_shots, seconds):
                        rate_rows.append(r)
                    if r := individual.conversion_row(player_id, role, player_shots, player_goals):
                        pi_rows.append(r)
                    if type(player_shots) is int and type(seconds) is int and seconds > 0 and played == 1:
                        increments.append([team, player_id, role, player_shots, seconds])
                kind = "OTHER_SKATERS"
            else:
                kind = "GOALIE_EVENTS" if player_data["role"] == "GOALIE" else "OTHER_UNCLASSIFIED"
            if player_shots is not None:
                observed_totals[0] += player_shots
                if player_id not in own:
                    residual_shots[kind] += player_shots
            if player_goals is not None:
                observed_totals[1] += player_goals
                if player_id not in own:
                    residual_goals[kind] += player_goals
            delta = duration["d"]-3600 if duration["d"] is not None else None
            actor = ice_time_observations.actor(team, player_id, player_data, verified["situations"].get((team, player_id), {}), None, None, delta,
                                duration["kind"], True, player_appearance_counts[player_id] > 1)
            v2.append(actor | {"known_available_at": verified["known_at"]})
        team_shots, team_goals = counts[i]
        remaining = [residual_shots, residual_goals]
        for j, total in enumerate((team_shots, team_goals)):
            unknown = sides[team]["anonymous"][METRICS[j]]
            if type(total) is int and observed_totals[j] + unknown == total:
                remaining[j]["UNKNOWN_AUTHOR"] = unknown
            else:
                remaining[j] = None
        base.append([team, team_shots, team_goals, box["budget"]["protocol_reg"], sorted(named), *(
            [q[k] for k in sc.RESIDUALS] if q is not None else None for q in remaining)])
        observed_rates.append([team, team_shots, rate_rows])
        observed_pi.append([team, pi_rows])
    return dict(game_id=game_id, day=day, split=fixture.split, season=fixture.season,
                v2=dict(game_id=game_id, date=day, season=fixture.season, history_allowed=True,
                        sides=[dict(team=team, N=team_shots, G=team_goals) for team, (team_shots, team_goals) in zip(teams, counts, strict=True)],
                        actors=v2, legacy=dict(N=[player_shots for player_shots, _ in counts])),
                history=dict(baseline=base, roster=frame | dict(teams=shape), rate=frame | dict(sides=observed_rates),
                             pi=frame | dict(sides=observed_pi), role_increments=increments),
                team_training=dict(frame=team_frame, values=[team_data.checked_counts(team_shots, team_goals if team_shots is not None else None)
                                                           for team_shots, team_goals in counts]))


# Подготовка задания на расчёт по данным команд на выбранную дату
LIVE = "prospective"
HISTORY = "reconstructed_history"
FIT_FIELDS = ("team_s", "team_g", "team_factor", "time")
FIT_BOUNDS = ("max_source", "max_source", "max_source", "max_fact")


def stored(project, group, value):
    path = project / WORK / group / (digest(value) + ".json")
    physical = input_path(path)
    if not physical.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(path, json_bytes(value))
    return dict(file=path.relative_to(project).as_posix(), sha256=input_hash(physical))


def bank(project, table, contents, *, basis=None):
    spec = descriptor(f"upcoming_{table}", source=basis if basis is not None else digest(contents))
    directory = project / WORK / "objects" / table
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (spec["calculation_key"] + ".sqlite")
    if not path.is_file():
        temp = path.with_suffix(".tmp")
        temp.unlink(missing_ok=True)
        try:
            with Writer(temp, spec, {table: PACK}) as writer:
                for day, game_id, value in contents:
                    packed(writer, table, (day, game_id), value)
                writer.finish(dict(no_outcomes=table != "monthly", rows=len(contents)))
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    return dict(file=path.relative_to(project).as_posix(), sha256=file_hash(path))


def dates_of_fit(data):
    return {role: data[role].get(field) for role, field in zip(FIT_FIELDS, FIT_BOUNDS, strict=True)}


def _saved_monthly_fit(project, month, latest):
    path = project / WORK / "runtime/current.json"
    proof = read_json(path).get("proof", {}) if path.is_file() else {}
    fit_receipt = proof.get("fit_receipts", {}).get(month)
    cutoff = month + "-01"
    if not fit_receipt or fit_receipt.get("cutoff") != cutoff or fit_receipt.get("state") != latest:
        raise InputError("WEEKLY_FIT_REQUIRED", month)
    fitted, = documents(checked(project, fit_receipt["fit"]), "monthly")
    bounds = dates_of_fit(fitted)
    if (fitted["date"] != cutoff or bounds != fit_receipt["max_fact_by_component"]
            or any(not day or day >= cutoff for day in bounds.values())):
        raise InputError("INVALID_WEEKLY_CUTOFF", month)
    return fit_receipt, fitted


def monthly(project, state, month, *, allow_cold_factor=False, fallback=None):
    cutoff = month + "-01"
    latest = timeline.checkpoints(state)
    basis = [cutoff, latest, state.time.latest, len(state.team),
             [[r["frame"]["id"], r["frame"]["features_sha256"], r["values"]] for r in state.team],
             file_hash(project / "engine/ice_engine/forecast/history/timeline.py")]
    if allow_cold_factor:
        basis.append("ACCEPTED_INITIAL_FACTOR_FALLBACK")
    fit_key = digest(basis)
    directory = project / WORK / "monthly"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (fit_key + ".json")
    if path.is_file():
        evidence = read_json(path)
        fitted, = documents(checked(project, evidence["fit"]), "monthly")
        return evidence, fitted
    if fallback is not None:
        # При обновлении прогнозов исключаем обучение
        # и применение коэффициентов из будущего
        if fallback["cutoff"] > cutoff:
            return _saved_monthly_fit(project, month, latest)
        fitted, = documents(checked(project, fallback["fit"]), "monthly")
        return fallback, fitted
    started = perf_counter()
    with threadpool_limits(limits=1):
        fitted = timeline.monthly_params(state, cutoff)
    bounds = dates_of_fit(fitted)
    cold = allow_cold_factor and fitted["team_factor"]["reason"] == "INSUFFICIENT_PAST_PAIRS"
    if any((v is None and not (k == "team_factor" and cold)) or (v is not None and v >= cutoff)
           for k, v in bounds.items()):
        raise InputError("TEAM_TIME_FIT_TRAINING_DATES_UNAVAILABLE", str(bounds))
    fit = bank(project, "monthly", [(cutoff, 0, fitted)], basis=fit_key)
    memory = psutil.Process().memory_info()
    evidence = dict(fit=fit, cutoff=cutoff, max_fact_by_component=bounds, state=latest,
                    registered_at=utc_now(), elapsed_seconds=perf_counter()-started,
                    peak_rss_bytes=getattr(memory, "peak_wset", memory.rss), numerical_threads=1,
                    team_s={k: fitted["team_s"][k] for k in ("first_source", "train_matches", "source_keys_sha256", "status")},
                    team_g={k: fitted["team_g"][k] for k in ("first_source", "train_matches", "source_keys_sha256", "status")},
                    team_factor_sha256=digest(fitted["team_factor"]), time_sha256=digest(fitted["time"]))
    atomic_write(path, json_bytes(evidence, pretty=True))
    return evidence, fitted


def fixture_of(game):
    return SimpleNamespace(game_id=game["game_id"], day=game["date"], season=game["season"],
                           home=game["home"], away=game["away"], split=final.OUTER)


def snapshots(state, fixture, rosters=None):
    coords = dict(game_id=fixture.game_id, game_date=fixture.day, as_of_date=fixture.day, split=fixture.split,
                  season=fixture.season, home=fixture.home, away=fixture.away)
    frozen, body, sha = state.freeze(coords)
    data = json.loads(body)
    pools = {t: (frozen.sides[t]["pool_sha256"], frozen.pools[t]) for t in (fixture.home, fixture.away)}
    if rosters is not None:
        pools = {}
        for club in (fixture.home, fixture.away):
            names = sorted((int(player_id), role) for player_id, role in rosters[club]["players"].items())
            pools[club] = (digest([p for p, _ in names]), [
                dict(player_id=player_id, historical_role=role, last_observed_team=club,
                     last_date=state.time.latest_team.get(player_id, (None, None, None))[2]) for player_id, role in names])
        choices = [dict(team_id=t, player_id=p["player_id"], pool_sha256=h)
                   for t, (h, members) in pools.items() for p in members]
        _, data["time_and_roles"] = state.time.freeze(coords | {"pregame_sha256": sha}, choices)
        sha = digest([sha, choices, data["time_and_roles"]])
    frame = dict(id=fixture.game_id, day=fixture.day, year=fixture.season, split=fixture.split, feature=sha,
                 r2_max_source_day=data["max_history_date"], sides=[
                     [t, pools[t][0], [[p["player_id"], gate.selected_role(p["historical_role"])] for p in pools[t][1]]]
                     for t in (fixture.home, fixture.away)])
    return frame, pools, data, team_data.project_snapshot(data, frame)


def _monthly_fit(fits, state, project, fallback, progress, seen, month):
    if month not in fits:
        state.time.finish_month()
        fits[month] = monthly(project, state, month, fallback=fallback)
        if progress:
            progress(month, len(seen))
    return fits[month]


# Добавляем результаты дня после расчёта прогнозов всех матчей за этот день
def raw_history(project, games, season, at, selected, build_history=None, history_ids=(), progress=None,
                fallback=None):

    data, proof = sources(project, season, games, at, at.astimezone(LEAGUE_ZONE).date().isoformat())
    state, restored = replay(project, progress=progress)
    context, checkpoint = selected_checkpoint(project, restored["max_archive_day"][:7])
    state.conversion.expire(season, max(min((x["frame"]["game_date"] for x in data.values()), default="9999-12-31"),
                                       f"{season}-08-01"))
    fits = {}
    seen = []
    opening = min(row["game"]["date"] for row in games["games"].values())

    get = partial(_monthly_fit, fits, state, project, fallback, progress, seen)

    potential = {int(game_id): r["game"] for game_id, r in games["games"].items() if int(game_id) in history_ids
                 and r["game"]["date"] < at.astimezone(LEAGUE_ZONE).date().isoformat()
                 and r["game"]["state"] in {"FINAL", "OFF"} and r["game"]["team_resolution"] == "known"}
    frames = {game_id: row["frame"] | {"date": row["frame"]["game_date"]} for game_id, row in data.items()} | potential
    grouped = groupby(sorted(frames.values(), key=lambda row: (row["date"], row["game_id"])), key=lambda row: row["date"])
    for day, batch in grouped:
        if day <= restored["max_archive_day"]:
            continue
        history = {}
        marks, projections, observations, additions = [], [], [], []
        fit_ref, fit = get(day[:7])
        for game in batch:
            game_fixture = fixture_of(game)
            feat = snapshots(context, game_fixture)
            prediction = timeline.prepared(state, game_fixture, feat, fit, selected["versions"])
            if build_history is not None and game_fixture.game_id in potential:
                build_history(game_fixture, prediction, feat[1], fit_ref, state.conversion, opening)
            if (x := data.get(game_fixture.game_id)) is None:
                continue
            observations.append(training_observation(game_fixture, feat[1], feat[3], x))
            sg, _ = allocation.admit(dict(game_id=game_fixture.game_id, teams=[game_fixture.home, game_fixture.away], history_allowed=True), x["actors"])
            additions.extend(sg)
            projections.append(prediction)
            history[game_fixture.game_id] = x | {"frame": x["frame"] | {"split": game_fixture.split}}
            marks.append(dict(game_id=game_fixture.game_id, day=day, candidates=sum(len(v[1]) for v in feat[1].values()),
                              goals=sum(s["counts"]["goals"][0] is not None for s in x["sides"].values()),
                              shots=sum(s["counts"]["sog"][0] is not None for s in x["sides"].values())))
        if observations:
            timeline.add_history(state, day, projections, observations, fit)
            context.add(day, [], history)
            state.conversion.append(day, sorted(additions))
        seen.extend(marks)
    current_fit = get(at.astimezone(LEAGUE_ZONE).date().isoformat()[:7])
    proof |= dict(checkpoint=checkpoint, archive_replay=restored, admitted=seen, official_weeks=games["pages"],
                  ready_state=timeline.checkpoints(state), fit_receipts={k: v[0] for k, v in fits.items()},
                  latest_fact_day=context.base.max_history_date, opening=opening)
    return state, context, current_fit, proof


def operational_state(project, past, season, at, template, progress, *, fallback=None):
    month = at.astimezone(LEAGUE_ZONE).date().isoformat()[:7]
    stamp = at.astimezone(LEAGUE_ZONE).date().isoformat()
    money = read_json(project / "data/moneypuck/current.json")["seasons"][str(season)]
    verified = {str(k):row[2] for k,row in confirmed_inputs(project,season,at).items() if row[0]["date"] < stamp}
    source_key = digest([template, month, verified, sorted(
        (game_id, r["signature"]) for game_id, r in past["games"].items() if r["game"]["date"] < stamp
        and r["game"]["state"] in {"FINAL", "OFF"}),
        [v["sha256"] for _, v in sorted(money["files"].items())],
        file_hash(Path(__file__))])
    directory = project / WORK / "runtime"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "current.json"
    existing = read_json(path) if path.is_file() else {}
    if existing.get("key") == source_key:
        state, _ = load_closed(directory / "history.json.gz", directory / "history.npz")
        proof = existing["proof"]
        fit = proof["fit_receipts"][month]
        fitted, = documents(checked(project, fit["fit"]), "monthly")
        context = restore_selection_checkpoint(project, directory / "selection.sqlite")
        return state, context, (fit, fitted), proof
    result = raw_history(project, past, season, at, template, progress=progress, fallback=fallback)
    state, context, _, proof = result
    appendix = context.seal()
    spec = descriptor("upcoming_operational_feature_checkpoint", basis=source_key)
    checkpoint = directory / "selection.tmp"
    checkpoint.unlink(missing_ok=True)
    with Writer(checkpoint, spec, {}) as writer:
        writer.db.execute("CREATE TABLE history_checkpoint(base BLOB,time BLOB,base_sha256 TEXT,time_sha256 TEXT,state_sha256 TEXT)")
        writer.db.execute("INSERT INTO history_checkpoint VALUES (?,?,?,?,?)", appendix)
        writer.finish(dict(max_fact=proof["latest_fact_day"]))
    checkpoint.replace(directory / "selection.sqlite")
    save_closed(directory / "history.json.gz", directory / "history.npz", state, {"key": source_key})
    atomic_write(path, json_bytes({"key": source_key, "proof": proof}))
    return result


def _numerical_template(project):
    _, path = installed_runtime(project)
    index = path / "index.json"
    if file_hash(index) != read_json(path / "runtime_manifest.json")["sha256"]["index"]:
        raise InputError("ACCEPTED_JOINT_INDEX_CHANGED", index.name)
    payload = read_json(index)
    game = payload["calendar"]["2025020001"]
    sample = payload["recipe_parts"][game["part"]]
    return {"versions": sample["versions"], "numerical": sample["numerical"]}


def calculation_task(project, prediction, fixture, model, direct_ref, fit_ref, window, opening, template, scales=None):
    game_id, day = fixture.game_id, fixture.day
    if prediction["coordinates"]["id"] != digest([game_id, day, prediction["coordinates"]["sides"]]):
        raise InputError("PREGAME_COORDINATE_MISMATCH", str(game_id))
    coord = prediction["coordinates"]
    with threadpool_limits(limits=1):
        features, dates = direct_inputs.feature_rows(prediction["t1"], prediction["docs"], prediction["team_reg"],
                                                    coord, fixture, opening)
        matrix = np.asarray([values for _, _, values in features], dtype=float)
        classes = model[0].predict(matrix)
        direct.Geometric(classes, model[1])
    ready_direct = dict(game_id=game_id, date=day, season=fixture.season, coordinate=coord["id"],
                        keys=[[side, key] for side, key, _ in features], classes=classes.tolist(), q=model[1],
                        version=direct_ref["sha256"], features=digest([features, dates]))
    if scales:
        apply(prediction["docs"], ready_direct, scales)
    pregame = bank(project, "pregame", [(day, game_id, prediction)])
    direct_object = bank(project, "direct", [(day, game_id, ready_direct)])
    recipe = dict(year=fixture.season, month=day[:7], games=[game_id], direct=direct_object,
                  fit=fit_ref, days={day: pregame}, **template)
    part = f"{fixture.season}/{day}/{game_id}"
    game = dict(game_id=game_id, season=fixture.season, date=day, coordinate=coord["id"], part=part, fallback=False)
    with ExitStack() as stack:
        loader = conditional.Recipes(project, recipe, stack)
        side_proof, bounds = loader.support(game)
        if not all(row["certified"] for row in side_proof):
            raise InputError("JOINT_SUPPORT_UNCERTIFIED", f"{game_id}: {side_proof}")
        profile = allocation_profile.profile(loader, game_id, game)
    rates = window.issue(profile, day, {fixture.season: opening}, [contract.r11.r10.TAU])
    support = bank(project, "support", [(day, game_id, game | dict(teams=[fixture.home, fixture.away],
                                                             section="OPERATIONAL_DATED",
                                                             side_proof=side_proof, bounds=bounds))])
    rate_ref = bank(project, "rates", [(day, game_id, rates)])
    address = [(pregame, "pregame"), (direct_object, "direct"), (fit_ref, "monthly"),
               (support, "support"), (rate_ref, "rates")]
    numeric = contract.r11.r10
    task = dict(game=game, recipe=recipe, support=support, rates=rate_ref,
                allow={r["file"]: r | {"tables": [table]} for r, table in address},
                methods={m: contract.r11.LAWS[m] for m in contract.r11.r7.METHODS},
                **{k: APPROVED[k] for k in ("law_version", "parameter_version", "numerical_version", "implementation_version")},
                seed=numeric.SEED, budget=numeric.BUDGET, b=numeric.B, tau=numeric.TAU, role_prior=numeric.ROLE_PRIOR,
                pregame_cutoff=day)
    return task | {"proof": digest(task)}


def read_register(project):
    path = project / REGISTER
    return read_json(path) if path.is_file() else {"schema": SCHEMA, "admissions": {}, "inputs": {}}


def _put_admission(project, registry, season, direct_ref, fit, timestamp):
    admissions = registry["admissions"]
    old = admissions.get(str(season), {})
    if old.get("direct_fit") == direct_ref and old.get("team_time_fits") == [fit["fit"]]:
        return old
    approved = dict(registered_at=timestamp, season=season, game_types=[2], identities=APPROVED,
                    direct_fit=direct_ref, team_time_fits=[fit["fit"]], month_cutoff=fit["cutoff"],
                    component_max_facts=fit["max_fact_by_component"], admission_version="UPCOMING_R2")
    admissions[str(season)] = approved
    return approved


def prepare_live(project, calendar, profiles, *, at=None, clock=now_utc, limit=None, progress=None,
                 installed_only=False):

    project = Path(project).resolve()
    at = at or clock()
    day = at.astimezone(LEAGUE_ZONE).date().isoformat()
    season = season_for(at.astimezone(LEAGUE_ZONE).date())
    past = prior_schedule(project, season)
    if not past["games"]:
        raise InputError("OFFICIAL_HISTORY_SNAPSHOT_UNAVAILABLE", f"season calendar/{season}", retry=True)
    candidates = sorted((r["game"] for r in calendar["games"].values() if classify(r["game"], at) == "ELIGIBLE"
                         and r["game"]["game_type"] == 2 and r["game"]["season"] == season
                         and r["game"]["team_resolution"] == "known"),
                        key=lambda r: (r["start_time_utc"], r["game_id"]))
    if not candidates:
        return dict(prepared=0, already_ready=0, blocked={})
    directory = project / WORK
    with state_lock(directory, wait=False):
        locked = read_register(project)
        open_at = at.isoformat()
        weekly = current(project, season)
        prior = locked["admissions"].get(str(season))
        if installed_only and not weekly and not prior:
            raise InputError("WEEKLY_FIT_REQUIRED", str(season))
        direct_fit = weekly or (prior if installed_only else prepare_direct(project, season))
        template = _numerical_template(project)
        rosters = read_json(project / PLAYER_DIR / "rosters.json")
        player_names = {club: team_roster["names"] for club, team_roster in rosters.items()}
        direct_ref = {k: direct_fit["direct_fit"][k] for k in ("file", "sha256")}
        fallback = None
        if installed_only:
            fallback = weekly["monthly"] if weekly else dict(fit=prior["team_time_fits"][0],
                cutoff=prior["month_cutoff"], max_fact_by_component=prior["component_max_facts"])
        state, context, (fit_receipt, fitted), proof = operational_state(
            project, past, season, at, template, progress, fallback=fallback)
        if weekly or installed_only:
            fit_receipt = weekly["monthly"] if weekly else fallback
            fitted, = documents(checked(project, fit_receipt["fit"]), "monthly")
            if fit_receipt["cutoff"] > day or fitted["date"] != fit_receipt["cutoff"]:
                raise InputError("INVALID_WEEKLY_CUTOFF", day)
        fit = fit_receipt["fit"]
        model, = documents(checked(project, direct_ref), "fit")
        rehearsal = os.environ.get("ICE_EDGE_REPLAY_RUN")
        if rehearsal:
            model = reproduced(project, rehearsal, model, direct_ref)
        tree = direct.Predictor(model["tree"]), model["q"]
        updated = clock().isoformat()
        admission = _put_admission(project, locked, season, direct_ref, fit_receipt, updated)
        if weekly and weekly.get("run"):
            admission["weekly_run"] = weekly["run"]
        history_ref = stored(project, "sources", proof)
        atomic_write(directory / "live_preparation.json", json_bytes(dict(current_fit=fit_receipt, history=history_ref,
                       admission=admission, season=season), pretty=True))
        atomic_write(project / REGISTER, json_bytes(locked))
        ready, prior, errors = [], 0, {}
        for game in candidates:
            game_id = str(game["game_id"])
            names = [game[k] for k in ("home", "away")]
            if any(not rosters.get(t, {}).get("players") or not instant(rosters[t].get("known_at"))
                   or instant(rosters[t]["known_at"]) > at or rosters[t].get("policy") != roster_policy
                   or rosters[t].get("inputs", {}).get("active") for t in names):
                errors[game_id] = {"code": "DATED_MONEYPUCK_ROSTER_UNAVAILABLE", "resource": "/".join(names)}
                continue
            versions = {s: profiles.get(t, {}).get("sha256") for s, t in zip(("HOME", "AWAY"), names, strict=True)}
            source_key = digest(["R2.1_DATED_SCOPE_AND_COORDINATES", game["game_id"], revision(game), digest(admission), proof["ready_state"],
                                 state.conversion.anchor(), versions, [rosters[t]["players_sha256"] for t in names]])
            old = locked["inputs"].get(game_id, {})
            if not rehearsal and old.get("preparation_key") == source_key:
                prior += 1
                continue
            if limit is not None and len(ready) + len(errors) >= limit:
                break
            if instant(game["start_time_utc"]) <= clock():
                continue
            game_fixture = fixture_of(game)
            try:
                team_snapshots = snapshots(context, game_fixture, rosters)
                predicted = timeline.prepared(state, game_fixture, team_snapshots, fitted, template["versions"])
                task = calculation_task(project, predicted, game_fixture, tree, direct_ref, fit, state.conversion,
                                        proof["opening"], template, scales=[weights(rosters[t], game_fixture.day) for t in names])
                ids = {s: sorted(int(p) for p in rosters[t]["players"]) for s, t in zip(("HOME", "AWAY"), names, strict=True)}
                sources_by_side = {}
                for s, t in zip(("HOME", "AWAY"), names, strict=True):
                    team_roster = rosters[t]
                    source = stored(project, "sources", {k: v for k,v in team_roster.items() if k != "checked_at"})
                    sources_by_side[s+"/PREGAME_ROSTER"] = dict(source, known_at=team_roster["known_at"],
                        max_game_date=team_roster["games"][0][0], role="PREGAME_ROSTER", side=s)
                    for kind in ("TEAM_HISTORY", "PLAYER_PROFILE"):
                        sources_by_side[s+"/"+kind] = dict(history_ref, known_at=proof["maximum_known_at"] or open_at,
                            max_game_date=proof["latest_fact_day"], role=kind, side=s)
                assembled = clock().isoformat()
                bundle = dict(schema=SCHEMA, mode=LIVE, fixture={k: game.get(k) for k in IDENTITY},
                              schedule_revision=revision(game), as_of=assembled, information_cutoff=day,
                              admission_sha256=digest(admission), identities=APPROVED, direct_fit_sha256=direct_ref["sha256"],
                              profile_versions=versions, task=task, sources=sources_by_side,
                              player_names={s: player_names.get(t, {}) for s, t in zip(("HOME", "AWAY"), names, strict=True)},
                              expected_roster=dict(players=ids, version=digest(ids), as_of=assembled,
                                                   sources=[v["sha256"] for v in sources_by_side.values()]))
                bundle = include_reserve(bundle, rosters, names)
                if admission.get("weekly_run"):
                    bundle["weekly_run"] = admission["weekly_run"]
                reference = stored(project, "input_objects", bundle)
                verified = Inputs(project, clock(), profiles)._package(reference, game, admission,
                    {s: profiles.get(t, {}) for s, t in zip(("HOME", "AWAY"), names, strict=True)})
                if verified != bundle:
                    raise InputError("PREPARED_ROUND_TRIP_CHANGED", game_id)
            except (ValueError, KeyError, TypeError, OSError, RuntimeError, ArithmeticError) as error:
                errors[game_id] = {"code": getattr(error, "code", "PREPARED_INPUT_ERROR"), "resource": str(error)}
                continue
            locked["inputs"][game_id] = reference | {"preparation_key": source_key}
            ready.append(int(game_id))
            atomic_write(project / REGISTER, json_bytes(locked))
        blockers = locked.setdefault("blockers", {})
        for game_id in ready:
            blockers.pop(str(game_id), None)
        blockers.update(errors)
        atomic_write(project / REGISTER, json_bytes(locked))
        result = dict(prepared=len(ready), game_ids=ready, already_ready=prior, blocked=errors, history=history_ref)
        atomic_write(directory / "last_preparation.json", json_bytes(result, pretty=True))
        return result


def _accepted_index(project):
    _, runtime = installed_runtime(project)
    p = runtime / "index.json"
    expected = read_json(runtime / "runtime_manifest.json")["sha256"]["index"]
    if file_hash(p) != expected:
        raise InputError("ACCEPTED_JOINT_INDEX_CHANGED", p.name)
    return read_json(p)

def register_recipe(project, gid, bundle):
    reference = stored(project, "historical_inputs", bundle)
    with closing(_database(project, writable=True)) as db, db:
        return bool(db.execute("""UPDATE games SET state='ready', input_file=?,input_sha=?,reason=NULL,next_attempt=NULL
                      WHERE gid=? AND latest_release IS NULL AND identity=?
                       AND NOT (state='unsupported' AND input_sha=?)
                       AND phase NOT IN ('outside','future','excluded','conflict')""",
                               (reference["file"], reference["sha256"], gid, json_bytes(bundle["fixture"]).decode(),reference["sha256"])).rowcount)


class DatedAccess:
    """Открываем результаты дня, когда готовы прогнозы
    на все матчи этого дня."""

    def __init__(self):
        self.day = None
        self.predicted = None

    def authorize_forecast(self, fixture):
        if fixture.day != self.day or self.predicted is not None:
            raise InputError("HISTORICAL_SNAPSHOT_PHASE_MISMATCH", str(fixture.game_id))

    def outcome(self, fixture):
        if fixture.day != self.day or fixture.game_id not in self.predicted:
            raise InputError("HISTORICAL_OBSERVATION_BEFORE_PREGAME", str(fixture.game_id))


def _initial(project):
    frozen = _accepted_index(project)
    address = next(p["source"] for p in frozen["recipe_parts"].values() if "source" in p)
    objects = read_json(checked(project, address))["objects"]
    _, base = seed.latest(objects, "fit")
    _, roles_ref = seed.latest(objects, "roster_history")
    _, rate_ref = seed.latest(objects, "rate_fit")
    _, conversion_ref = seed.latest(objects, "conversion_fit")
    return SimpleNamespace(
        baseline=baseline.History(base["descriptor"]["calculation_model"]),
        roster=roster.History(roles_ref["descriptor"]["model"]),
        rate=individual.History("rate_obs", rate_ref["descriptor"]["model"]),
        pi=individual.History("pi_obs", conversion_ref["descriptor"]["model"]),
        factor=factor.Past(), role=role_history.History(), time=seed.TimePast(),
        team=[], issued={}, club={}, conversion=Rolling(), lineage={"seed": "DATED_RECOVERED_INITIAL_HISTORY"})


def _frames(db):
    for game_id, day, season, split, grant, frame_data in db.execute(
        "SELECT game_id,day,season,split,history_allowed,details FROM match_facts WHERE day IS NOT NULL ORDER BY day,game_id"
    ):
        meta = json.loads(frame_data)
        if meta["game_type"] == 2 and meta["home"] and meta["away"] and not meta["hard_conflict"] and split not in final.CLOSED:
            yield SimpleNamespace(game_id=game_id, day=day, season=season, split=split, home=meta["home"],
                                  away=meta["away"]), bool(grant)


def _advance(state, day, prepared, rows, current_fit):
    # До первого подходящего обучения T1 обновляем исходное состояние
    # по подтверждённым данным. Параметры прогноза пересчитываем
    # по мере поступления наблюдений
    admitted_rows = [row for row in rows if row["v2"]["history_allowed"]]
    if not admitted_rows:
        return
    facts = lambda k: [(day, row["game_id"], digest(v), v) for row in admitted_rows if (v := row["history"][k]) is not None]
    state.baseline.add(day, [(row["game_id"], row["history"]["baseline"], final.OUTER)
                             for row in admitted_rows if row["history"]["baseline"] is not None])
    state.roster.add_day(day, facts("roster"), allowed_roles=timeline.ALLOWED_HISTORY)
    state.rate.update(day, facts("rate"), allowed_roles=timeline.ALLOWED_HISTORY)
    state.pi.update(day, facts("pi"), allowed_roles=timeline.ALLOWED_HISTORY)
    moments = []
    for row in admitted_rows:
        game_id = row["game_id"]
        keys = {}
        if f := prepared.get(game_id):
            docs = f["docs"]
            state.issued[game_id] = f["team_reg"]
            if None not in row["v2"]["legacy"]["N"]:
                component = docs["component"]
                clocks = timebank.expansion(*(docs[k] for k in CLOCK), component["time_order"], component["time_seed"])
                m = factor.moment_source(component["rate"], docs["baseline"], clocks)
                moments.append((game_id, m, row["v2"]["legacy"]["N"], digest(m)))
            keys = {(s["team"], n["player"]): n["role"] for s in f["roles"]["sides"] for n in s["nodes"]}
        for team, player, role, shots, seconds in row["history"]["role_increments"]:
            state.role.advance(day, game_id, player, keys.get((team, player), role), shots, seconds)
        state.time.put(row["v2"], model=current_fit["time"]["model"] if current_fit else None)
        if row["team_training"]:
            state.team.append(row["team_training"])
    state.factor.update(day, moments)
    state.time.finish_day()


def _operational(frame, source):
    pregame_data = source.load_pregame(frame)
    live = SimpleNamespace(**(vars(frame) | {"split": final.OUTER}))
    feature, pools, snapshot, team_frame = pregame_data
    clean = feature | {"split": live.split}, pools, snapshot, team_frame | {"split": live.split}
    return live, pregame_data, clean


def _validated_fit(project, year, parts, protocol, directory):
    earlier = parts.get(str(year-1), {})
    if not earlier:
        return None
    key = digest([year, earlier, file_hash(project / SEALED_DIRECT), protocol["sha256"]])
    name = directory / f"direct-{year}-{key}.json"
    if name.is_file():
        return read_json(name)
    receipts = {m: (row["features"], row["labels"]) for m, row in earlier.items()}
    coordinate_blob, counts, _ = training_keys(project, year, receipts)
    if not ({0, 1, 2} <= counts.keys() and any(k >= 3 for k in counts)):
        return None
    features = {m: SimpleNamespace(path=h["file"], sha256=h["sha256"]) for m, (h, _) in receipts.items()}
    labels = {m: SimpleNamespace(path=h["file"], sha256=h["sha256"]) for m, (_, h) in receipts.items()}
    code = digest([file_hash(project / SEALED_DIRECT)])
    with publisher(project, f"upcoming-history-{year}-{uuid4().hex}", key) as output:
        run = SimpleNamespace(project=project, publisher=output, s=Counter(), version=lambda _: code,
                              parents={"protocol": protocol})
        reference, trained = direct.fit(run, year, "DIRECT_V2", features, labels)
    addressed = receipt(reference)
    coords = directory / f"training-{year}-{key}.csv.gz"
    atomic_write(coords, coordinate_blob)
    atomic_write(name, json_bytes(dict(direct_fit=addressed, inputs=earlier, keys_file=coords.relative_to(project).as_posix(),
                                       keys_sha256=file_hash(coords), registered_at=utc_now(), model={
                                           k: v for k, v in trained.items() if k not in ("tree", "rows")}), pretty=True))
    return read_json(name)


def rebuild(project, *, through_month=None, progress=None, annual_fits=None, initial=None, prior_profiles=None,
            checkpoint_only=False):
    """Расширяем начальную обучающую выборку.
    После каждого месяца сохраняем контрольную точку."""
    project = project.resolve()
    selection_manifest(project)
    template = _numerical_template(project)
    protocol = accepted_sources(project)["experiment_protocol"]
    label = "early_history" if not annual_fits else "early_history_official"
    directory = project / DIRECT_WORK / ("dated_roster_repair" if checkpoint_only
                                 else label if initial is None else label + "_seeded")
    directory.mkdir(parents=True, exist_ok=True)
    access = DatedAccess()
    cursor = directory / "current.json"
    with state_lock(directory, wait=False), threadpool_limits(limits=1):
        saved = read_json(cursor) if cursor.is_file() else {}
        if saved and saved.get("source_sha256") != R2_SHA:
            raise InputError("EARLY_HISTORY_CHECKPOINT_SOURCE_MISMATCH", str(cursor.name))
        if saved:
            month = saved["month"]
            state, _ = load_closed(directory / f"{month}.json.gz", directory / f"{month}.npz")
        else:
            state = _initial(project) if initial is None else initial
        parts, fit_refs = saved.get("parts", {}), saved.get("fit_refs", {})
        selection_path = project / parent.PARENT_PATH / "evidence/recovery_manifest.json"
        identities = {}
        with closing(_database(project, writable=True)) as db:
            identities = {game_id: json.loads(x) for game_id, x in db.execute(
                """SELECT gid,identity FROM games WHERE season<2020 AND game_type=2 AND latest_release IS NULL
                   AND input_file IS NULL
                   AND phase NOT IN ('outside','future','excluded','conflict')""")}
            openings = dict(db.execute("""SELECT season,min(day) FROM games WHERE game_type=2 AND day IS NOT NULL
                                         AND phase NOT IN ('outside','future','excluded','conflict') GROUP BY season"""))
        started = perf_counter()
        with selection.Inputs(project, {"recovery_manifest.json": selection_path}, access) as source:
            for month in sorted(source.catalog):
                if month <= saved.get("month", "") or month > (through_month or "2020-03"):
                    continue
                with closing(reader(source.file(month, "facts"))) as facts:
                    observed = list(_frames(facts))
                    if not observed:
                        continue
                    year = observed[0][0].season
                    if initial and state.time.latest and month <= state.time.latest[:7]:
                        continue
                    opening = openings.get(year, min(prepared_fixture.day for prepared_fixture, _ in observed))
                    if not checkpoint_only and month >= "2019-10" and year > 2019:
                        break
                    if state.conversion.latest:
                        state.conversion.expire(year, observed[0][0].day)
                    annual = None if checkpoint_only else ((annual_fits or {}).get(year)
                                                           or _validated_fit(project, year, parts, protocol, directory))
                    fit_ref, fit = (None, None)
                    if state.time.latest and state.time.blocks:
                        fit_ref, fit = monthly(project, state, month, allow_cold_factor=True)
                        fit_refs[month] = fit_ref
                    tree = None
                    if annual:
                        reference = {k: annual["direct_fit"][k] for k in ("file", "sha256")}
                        trained, = documents(checked(project, reference), "fit")
                        if trained["training_season"] != year-1:
                            raise InputError("EARLY_ANNUAL_CUTOFF_MISMATCH", str(year))
                        tree = direct.Predictor(trained["tree"]), trained["q"]
                    feature_rows, label_rows, failures = [], [], {}
                    prepared_games = 0
                    for day, batch in groupby(observed, key=lambda x: x[0].day):
                        access.day, access.predicted = day, None
                        rows, prepared = {}, {}
                        for fixture, granted in batch:
                            prepared_fixture, pregame_data, picked = _operational(fixture, source)
                            fixture_id = fixture.game_id
                            rows[fixture_id] = (fixture, granted, pregame_data)
                            if prior_profiles is not None and min(len(v[1]) for v in picked[1].values()) < 2:
                                picked = snapshots(prior_profiles, prepared_fixture)
                            if not fit or not fit["time"]["model"] or min(len(v[1]) for v in picked[1].values()) < 2:
                                continue
                            try:
                                prediction = timeline.prepared(state, prepared_fixture, picked, fit, template["versions"])
                                if checkpoint_only:
                                    prepared[fixture_id] = prediction
                                    continue
                                x, dates = direct_inputs.feature_rows(prediction["t1"], prediction["docs"], prediction["team_reg"],
                                                                     prediction["coordinates"], prepared_fixture, opening)
                                prepared[fixture_id] = prediction
                                frame = dict(game_id=fixture_id, date=day, season=year, coordinate=prediction["coordinates"]["id"],
                                             features=x, feature_sha256=digest([x, dates]))
                                feature_rows.append((day, fixture_id, frame))
                                if tree and fixture_id in identities:
                                    task = calculation_task(project, prediction, prepared_fixture, tree, reference, fit_ref["fit"], state.conversion,
                                                            opening, template)
                                    ids = {key: v["named"] for key, v in zip(
                                        ("HOME", "AWAY"), prediction["coordinates"]["sides"], strict=True)}
                                    registered_at = utc_now()
                                    register_recipe(project, fixture_id, dict(mode=HISTORY, schema=SCHEMA, fixture=identities[fixture_id],
                                        as_of=registered_at, information_cutoff=day, task=task, identities=APPROVED,
                                        direct_fit_sha256=reference["sha256"],
                                        expected_roster=dict(players=ids, version=digest(ids), as_of=registered_at,
                                                           sources=[task["recipe"]["days"][day]["sha256"]]),
                                        sources={"pregame": task["recipe"]["days"][day], "monthly": fit_ref["fit"]}))
                                    prepared_games += 1
                            except (OSError, KeyError, ValueError, ArithmeticError, RuntimeError) as error:
                                failures[str(fixture_id)] = str(error)[-450:]
                        access.predicted = rows
                        outcome_rows, conversions = [], []
                        actors = actor_facts(facts, [{"game_id": game_id} for game_id in rows])
                        saved_features = {fixture_id: doc for d, fixture_id, doc in feature_rows[-len(rows):] if d == day}
                        for fixture_id, (prepared_fixture, granted, pregame_data) in rows.items():
                            actual = source.load_outcome(prepared_fixture, pregame_data[0], pregame_data[1], pregame_data[3])
                            if granted:
                                for name in ("roster", "rate", "pi"):
                                    if actual["history"][name]:
                                        actual["history"][name]["split"] = final.OUTER
                                if actual["team_training"]:
                                    actual["team_training"]["frame"]["split"] = final.OUTER
                                sg, _ = admit(dict(game_id=fixture_id, teams=[prepared_fixture.home, prepared_fixture.away], history_allowed=True),
                                              actors.get(fixture_id, ()))
                                conversions.extend(sg)
                                outcome_rows.append(actual)
                            if fixture_id in saved_features:
                                groups = direct_inputs.outer_groups(actual)
                                values = groups[direct.SOG][direct.c.V2] if granted else []
                                label_rows.append((day, fixture_id, dict(game_id=fixture_id, date=day, coordinate=saved_features[fixture_id]["coordinate"],
                                    groups={direct.SOG: {direct.c.V2: values}},
                                    hashes={direct.SOG: {direct.c.V2: digest([direct.SOG, values])}})))
                        _advance(state, day, prepared, outcome_rows, fit)
                        state.conversion.append(day, sorted(conversions))
                    if feature_rows:
                        features = bank(project, "features", feature_rows)
                        labels = bank(project, "labels", label_rows)
                        parts.setdefault(str(year), {})[month] = dict(features=features, labels=labels)
                    state.time.finish_month()
                    save_closed(directory / f"{month}.json.gz", directory / f"{month}.npz", state,
                                {"latest_month": month, "source_sha256": R2_SHA})
                    saved = dict(month=month, parts=parts, fit_refs=fit_refs, source_sha256=R2_SHA,
                                 total_seconds=perf_counter()-started, prepared_this_month=prepared_games,
                                 eligible_training_games_this_month=len(feature_rows), failures=failures)
                    atomic_write(cursor, json_bytes(saved, pretty=True))
                    if progress:
                        progress(month, prepared_games, len(feature_rows), len(failures))
    return saved
