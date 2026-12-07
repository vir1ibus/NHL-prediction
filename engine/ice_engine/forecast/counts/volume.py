from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from ice_engine.audit.checks import verify_bundle
from ice_engine.baselines.parent import confirmed
from ice_engine.core.files import digest, read_json
from ice_engine.core.state import inside
from ice_engine.source_archive import api
from ice_engine.source_archive import contract as source
from ice_engine.team.parent import check, receipt_map
from scipy.special import gammaln, logsumexp, pdtrc, xlogy


def log_poisson(rate, n):
    return xlogy(n, rate) - rate - gammaln(n + 1.)


def poisson_matrix(rate, cap):
    n = np.arange(cap + 1, dtype=float)
    return np.exp(log_poisson(np.asarray(rate)[..., None], n))


def log_weights(a):
    out = np.full(np.shape(a), -np.inf)
    return np.log(a, out=out, where=np.asarray(a) > 0)


def source_parts(p0):
    old, *reserves = p0.law.parts
    weight, *remaining = p0.law.mass
    return ([(weight * prob, sides) for prob, sides in zip(old.law.weights, old.law.groups, strict=True)]
            + [(prob, part.sides) for prob, part in zip(remaining, reserves, strict=True)])


def tail_for_rate(rate, cap):
    return pdtrc(cap, rate), rate * (pdtrc(cap - 1, rate) if cap else 1.)


def union_bounds(t1, m1, r1, t2, m2, r2):
    # Делим момент по границе каждой координаты, затем объединяем события
    return t1 + (1. - t1) * t2, m1 + m2 + (r1 - m1) * t2 + (r2 - m2) * t1


@dataclass
class Pair:
    # При расчёте снизу вверх два набора состояний в группе независимы.
    # При расчёте сверху вниз обе интенсивности зависят
    # от одного узла квадратуры
    groups: tuple = ()
    team_rates: np.ndarray | None = None
    team_weights: np.ndarray | None = None

    @classmethod
    def bottom(cls, p0, target):
        attr = "s" if target == SOG else "g"
        return cls(tuple((mass, tuple((getattr(side, attr), side.weights) for side in sides))
                         for mass, sides in source_parts(p0) if mass))

    @classmethod
    def top(cls, pT, target):
        t = pT.law
        rates = t.intensities(target)
        if t.independent:
            return cls(((1., tuple((r, t.weights) for r in rates.T)),))
        return cls(team_rates=rates, team_weights=t.weights)

    def support(self):
        if self.groups:
            regions = [(np.any(r1[w1 > 0] > 0), np.any(r2[w2 > 0] > 0)) for _, ((r1, w1), (r2, w2)) in self.groups]
        else:
            regions = list(map(tuple, np.unique(self.team_rates[self.team_weights > 0] > 0, axis=0)))
        return tuple((bool(h), bool(a)) for h, a in regions)

    def moments(self):
        if self.groups:
            mean = sum(m * np.array([w @ r for r, w in s]) for m, s in self.groups)
            second = sum(m * np.array([w @ (r * (r + 1)) for r, w in s]) for m, s in self.groups)
        else:
            r, w = self.team_rates, self.team_weights
            mean, second = w @ r, w @ (r * (r + 1))
        return mean, np.sqrt(np.maximum(0, second - mean * mean))

    def grid(self, caps):
        if self.groups:
            return sum(m * np.outer(*[w @ poisson_matrix(r, k) for (r, w), k in zip(s, caps, strict=True)])
                       for m, s in self.groups)
        h, a = (poisson_matrix(r, k) for r, k in zip(self.team_rates.T, caps, strict=True))
        return (h * self.team_weights[:, None]).T @ a

    def tails(self, caps):
        if self.groups:
            values = []
            for m, s in self.groups:
                sides = []
                for (r, w), k in zip(s, caps, strict=True):
                    t, first = tail_for_rate(r, k)
                    sides.extend((w @ t, w @ first, w @ r))
                values.append(m * np.asarray(union_bounds(*sides)))
            out = sum(values)
        else:
            v = [x for r, k in zip(self.team_rates.T, caps, strict=True) for x in (*tail_for_rate(r, k), r)]
            out = np.asarray(union_bounds(*v)) @ self.team_weights
        # Верхнюю границу уточняем с учётом ошибки сложения положительных чисел
        return np.nextafter(np.maximum(0, out) * (1. + 1e-12) + 1e-300, np.inf)

    def log_probability(self, n):
        if self.groups:
            return float(logsumexp([np.log(m) + sum(logsumexp(log_weights(w) + log_poisson(r, x))
                                      for (r, w), x in zip(s, n, strict=True)) for m, s in self.groups]))
        return float(logsumexp(log_weights(self.team_weights) + log_poisson(self.team_rates, np.asarray(n)).sum(axis=1)))

    def sample(self, rng, size):
        if not self.groups:
            i = rng.choice(len(self.team_weights), size, p=self.team_weights)
            return rng.poisson(self.team_rates[i])
        component = rng.choice(len(self.groups), size, p=[m for m, _ in self.groups])
        pairs = np.empty((size, 2), dtype=np.int64)
        for i, (_, sides) in enumerate(self.groups):
            mask = component == i
            for j, (r, w) in enumerate(sides):
                pairs[mask, j] = rng.poisson(r[rng.choice(len(w), int(mask.sum()), p=w)])
        return pairs


def parse_method(family, weight):
    if family not in FAMILIES or not isinstance(weight, (float, int, np.number)) or isinstance(weight, (bool, np.bool_)) or not isfinite(weight) or not 0 <= weight <= 1:
        raise api.InvalidArgument("Expected geo/mix and a weight in [0, 1]")
    return float(weight)


def combine_logs(a, t, family, weight):
    w = parse_method(family, weight)
    if w == 0:
        return a
    if w == 1:
        return t
    if family == "geo":
        return (1. - w) * a + w * t
    return np.logaddexp(np.log1p(-w) + a, np.log(w) + t)


class VolumeGrid:
    def __init__(self, a, t, tails, compatibility, scalar_check=0.):
        self.a, self.t = a, t
        self.tails = np.asarray(tails)
        self.compatibility = compatibility
        self.scalar_check = scalar_check
        self.caps = (a.shape[0] - 1, a.shape[1] - 1)
        self.logs = log_weights(a), log_weights(t)

    @classmethod
    def build(cls, p0, pT):
        pa, pt = p0.support(), pT.support()
        compatible = all(any((not i or h) and (not j or a) for h, a in pa) for i, j in pt)
        proof = dict(compatible=compatible, p0_regions=pa, pT_regions=pt,
                     full_support=(True, True) in pa and (True, True) in pt)
        mu = [r.moments() for r in (p0, pT)]
        caps = np.minimum(MAX_CAP, np.ceil(np.max([m + 10 * sd for m, sd in mu], axis=0)).astype(int))
        while True:
            grid = [r.grid(caps) for r in (p0, pT)]
            tails = np.asarray([r.tails(caps) for r in (p0, pT)])
            overlap = float(np.minimum(*grid).sum())
            if overlap > 0 and np.all(tails.max(axis=0) <= overlap * np.array([MASS, MOMENT])):
                break
            if np.all(caps == MAX_CAP):
                break
            caps = np.minimum(MAX_CAP, caps + 12)
        built = cls(*grid, tails, proof)
        worst = 0.
        for n in ((0, 0), tuple(np.minimum(caps, np.rint(mu[0][0]).astype(int))), tuple(caps)):
            for r, arr in zip((p0, pT), built.logs, strict=True):
                x, y = float(arr[n]), r.log_probability(n)
                if x == y == -np.inf:
                    continue
                worst = max(worst, abs(x - y))
        if worst > 1e-9 or any(np.any(~np.isfinite(g)) for g in grid):
            raise ArithmeticError("T9_GRID_SCALAR_CONTRACTION_DIFFERS")
        built.scalar_check = worst
        proof.update(overlap_grid=overlap, positive_p0_cells=int(np.count_nonzero(grid[0])),
                     positive_pT_cells=int(np.count_nonzero(grid[1])), grid_cells=int(grid[0].size),
                     top_only_cells=int(np.count_nonzero((grid[0] == 0) & (grid[1] > 0))))
        return built

    def normalizer(self, family, weight):
        w = parse_method(family, weight)
        if family == "geo" and 0 < w < 1:
            logs = combine_logs(*self.logs, family, w)
            log_z = float(logsumexp(logs))
            if log_z == -np.inf:
                return dict(status="ZERO_OVERLAP", log_z=None)
            bounds = np.exp(combine_logs(*np.log(self.tails), family, w) - log_z)
        else:
            log_z = 0.
            bounds = (1. - w) * self.tails[0] + w * self.tails[1]
        return dict(status="OK" if bounds[0] <= MASS and bounds[1] <= MOMENT else "NUMERICAL_BUDGET",
                    log_z=log_z, tail_mass=float(bounds[0]), tail_first_moment=float(bounds[1]),
                    log_z_error=float(np.log1p(bounds[0])) if family == "geo" and 0 < w < 1 else 0.)

    def effective(self, family, weight, full=True):
        d = self.normalizer(family, weight)
        if d["status"] != "OK":
            return 0., d["status"], self.normalizer(family, 0.)
        if full and weight > 0 and (family == "mix" or weight == 1) and not self.compatibility["compatible"]:
            return 0., "INCOMPATIBLE_SUPPORT", self.normalizer(family, 0.)
        return weight, None, d

    def value(self, n, which, scalar=None):
        values = self.logs[which]
        if all(x <= k for x, k in zip(n, self.caps, strict=True)) and np.isfinite(values[n]):
            return float(values[n])
        if scalar is None:
            raise api.InvalidArgument("Analytic source required for a structural zero or a pair outside the grid")
        return scalar(n)

    def log_volume(self, n, family, weight, pairs=None, normalizer=None):
        n = api.counts(n, 2)
        d = self.normalizer(family, weight) if normalizer is None else normalizer
        if d["status"] != "OK":
            raise ArithmeticError(d["status"])
        a = self.value(n, 0, None if pairs is None else pairs[0].log_probability) if weight < 1 else 0.
        t = self.value(n, 1, None if pairs is None else pairs[1].log_probability) if weight > 0 else 0.
        return float(combine_logs(a, t, family, weight) - d["log_z"])

    def distribution(self, family, weight):
        """Ограничиваем распределение областью D
        с проверенной оценкой хвоста."""
        logs = combine_logs(*self.logs, family, weight)
        return np.exp(logs - logsumexp(logs))


def sample_volume(pair, grid, family, weight, rng, size):
    w = parse_method(family, weight)
    size, = api.counts((size,), 1)
    if w in (0, 1):
        return pair[int(w)].sample(rng, size), size
    accepted, attempts, remaining = [], 0, size
    while remaining:
        proposed = np.empty((remaining, 2), dtype=np.int64)
        side = rng.random(remaining) < w
        for j in (0, 1):
            mask = side == bool(j)
            proposed[mask] = pair[j].sample(rng, int(mask.sum()))
        if family == "geo":
            unique, inverse = np.unique(proposed, axis=0, return_inverse=True)
            a, t = (np.array([grid.value(tuple(n), j, pair[j].log_probability) for n in unique]) for j in (0, 1))
            threshold = np.minimum(0, combine_logs(a, t, "geo", w) - combine_logs(a, t, "mix", w))
            keep = np.log(rng.random(remaining)) <= threshold[inverse]
            accepted.append(proposed[keep])
            attempts += remaining
            remaining -= int(keep.sum())
            if attempts > 10000 * max(1, size):
                raise ArithmeticError("T9_REJECTION_BUDGET_EXHAUSTED")
        else:
            accepted.append(proposed)
            attempts += remaining
            remaining = 0
    return np.concatenate(accepted) if size else np.empty((0, 2), dtype=np.int64), attempts


def history(project, accepted, current, protected):
    first = inside(project, f"models/training/sources/{FIRST}")
    if any(not (first / name).is_file() for name in ("manifest.json", "summary.json", "run.log",
            "evidence/traceback.txt", "evidence/partition_reuse.json")):
        return dict(status="LOCAL_JOURNAL_UNAVAILABLE", run_id=FIRST)
    prior = read_json(first / "manifest.json")
    paths = {}
    for name in ("summary.json", "run.log", "evidence/traceback.txt", "evidence/partition_reuse.json"):
        paths[name] = confirmed(project, first / name, prior["output_sha256"][name], protected)
    summary = read_json(paths["summary.json"])
    traceback = paths["evidence/traceback.txt"].read_text(encoding="utf-8")
    cause = "zip() argument 2 is shorter than argument 1"
    check(summary["status"] == prior["status"] == "ARCHIVE_NEEDS_REVISION" and cause in traceback and
          "in sample_invariants" in traceback and "zip(k[:n],secs[:n],strict=True)" in traceback,
          "T9_PARENT_FIRST_FAILURE_UNEXPLAINED")
    before = receipt_map(read_json(paths["evidence/partition_reuse.json"]))
    after = receipt_map(read_json(accepted / "evidence/partition_reuse.json"))
    check(before == after and len(before) == 99, "T9_PARENT_NUMERIC_PARTITIONS_CHANGED")
    changes = {p: [prior["code_files"].get(p), current["code_files"].get(p)]
               for p in sorted(prior["code_files"].keys() | current["code_files"].keys())
               if prior["code_files"].get(p) != current["code_files"].get(p)}
    check("engine/ice_engine/source_archive/fixtures.py" in changes and all(
        Path(p).name in {"api.py", "fixtures.py", "parents.py", "report.py",
                        "check_source_archive_bundle.py", "source_archive_math.py"} for p in changes),
        "T9_PARENT_CHANGE_BEYOND_VALIDATOR_AND_PUBLICATION")
    excerpt = [line for line in paths["run.log"].read_text(encoding="utf-8").splitlines()
               if cause in line or "ARCHIVE_NEEDS_REVISION" in line]
    return dict(status="VERIFIED_LOCAL_JOURNAL", run_id=FIRST, cause=cause, log_excerpt=excerpt,
                traceback_excerpt=traceback.splitlines()[-3:], matching_units=99, receipt_digest=digest(before),
                code_changes=changes, why="Replay paired the named list with compact slot seconds. The accepted validator resolves slots before matching names and seconds. Archive/validation changes left the 99 numerical receipts identical.")


def release(project):
    protected = {}
    confirmed(project, SPEC, SPEC_SHA, protected)
    folder = inside(project, PARENT_ROOT)
    document = confirmed(project, folder / "manifest.json", MANIFEST_SHA, protected)
    package = confirmed(project, folder / "result_bundle.zip", ARCHIVE_SHA, protected)
    check(verify_bundle(package) == 69, "T9_PARENT_ZIP_ENTRIES_CHANGED")
    with ZipFile(package) as archived:
        check(archived.read("manifest.json") == document.read_bytes(), "T9_PARENT_ZIP_MANIFEST_CHANGED")
    manifest_info = read_json(document)
    named = ("summary.json", "source_archive_manifest.json", "evidence/partition_reuse.json",
             "evidence/bootstrap_contract.json", "evidence/sources.md", "evidence/portable_verification.json")
    for name in named:
        confirmed(project, folder / name, manifest_info["output_sha256"][name], protected)
    confirmed(project, folder / "evidence/sources.md", PARENT_SPEC_SHA, protected)
    summary = read_json(folder / "summary.json")
    path = folder / "source_archive_manifest.json"
    archive = api.open_archive(project, path)
    x = archive.manifest
    check(summary["run_id"] == manifest_info["run_id"] == PARENT and summary["status"] == manifest_info["status"] == "ARCHIVE_READY"
          and manifest_info["calculation_key"] == summary["calculation_key"] == PARENT_KEY
          and summary["exit_code"] == 0 and x["archive_version"] == ARCHIVE_VERSION
          and x["observation_version"] == OBSERVATION_VERSION and len(x["games"]) == 5886
          and manifest_info["versions"] == x["versions"] == summary["versions"] and x["protocol"] == PROTOCOL
          and all(archive.records[s]["status"] != "NOT_BUILT" for s in
                  (source.P0, source.MIX, source.BOTTOM, source.BASE, source.B0_PLAYER)),
          "T9_PARENT_IDENTITIES_OR_SOURCE_CAPABILITIES_CHANGED")
    record = dict(status="ACCEPTED", decision_source=SPEC + " §1", accepted_run_id=PARENT,
                  bundle_sha256=ARCHIVE_SHA, manifest_sha256=MANIFEST_SHA, calculation_key=PARENT_KEY,
                  archive_version=ARCHIVE_VERSION, observation_version=OBSERVATION_VERSION, scope=source.SCOPE,
                  channel=source.CHANNEL, p0=source.P0, pT=source.MIX, versions=x["versions"],
                  archive_files=69, history=history(project, folder, manifest_info, protected))
    return path, archive, record, protected


STAGE = "volume"
SERIES, PROTOCOL = source.SERIES, source.PROTOCOL
SPEC = f"specs/{SERIES}/{STAGE}.md"
SPEC_SHA = "1d9d8ee370681415b36393197bd4e309bdb0c8b61b856a4d0d22bb1a41cd1a4c"
PARENT = "2026-11-28_a2425b344fb0461ead51b10fcb4f7261"
FIRST = "2026-11-28_5fe787f97527489980d765c0f61239e1"
PARENT_ROOT = f"models/training/sources/{PARENT}"
PARENT_SPEC_SHA = "fe64ddc15feebfb0c26f099c885dba294204f24781c8f73a46163ac19e9d6815"
ARCHIVE_SHA = "d9799e34b5143f5f930f22549777ee713771e79d4ff1731c3b7de5fff65be40c"
MANIFEST_SHA = "d8c61075485d2676aad3352682905790cbd2fac972a9b04c61bc28331b5db606"
PARENT_KEY = "7f033abdf5b9406848d9cae0d4b5ce35c9e5ed6ffa3576822f261cc0aa768855"
ARCHIVE_VERSION = "8d7df02cf7259f6eeced272f285fe9707fab8c83066417c1f2f8eb8535f8ddf7"
OBSERVATION_VERSION = "11e77ea4b2f630ea73619c84a8d55dd3011c73569eba6ae8a92158b70c2cc450"
SOG, GOALS = source.SOG, source.GOALS
OOF, DEV = source.OOF, source.DEV
FAMILIES = ("geo", "mix")
TIE, MASS, MOMENT = 1e-8, 1e-8, 1e-6
MAX_CAP = 192
MARGINAL_TOL = 2e-10
SEED = 942041
COUNTS = {OOF: (4574, 4418, 4527, 4416, 4377, 4377), DEV: (1312, 1161, 1299, 1160, 1132, 1131)}
MASKS = ("calendar", "team_sog", "team_goals", "joint_sg", "full_sog", "personal_goals")
