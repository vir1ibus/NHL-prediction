from dataclasses import dataclass
import numpy as np
from scipy.stats import beta
from ice_engine.core.files import digest
from ice_engine.individual.lineup import Side as ReserveSide
from ice_engine.forecast.counts import scenarios
from ice_engine.forecast.allocation.geometry import ANON, FORBIDDEN, build
from ice_engine.forecast.allocation.roster import sample as sample_roster
from ice_engine.source_archive import api
from ice_engine.team.parent import check
from ice_engine.forecast.score import goals as c
from ice_engine.forecast.score.goals import TeamConditional, allocate_goals
from ice_engine.forecast.score.sampling import sample_counts


def assess(side, keys):
    """Проверяем положительность на всех допустимых значениях,
    включая те, что не вошли в выборку."""
    geometry = build(side, keys)
    roles = side["roles"]
    pi = [r["pi"] for r in roles]
    fitted = [pi[row[2]] for row in side["named"]] + [None] + [row[2] for row in side["rare"]]
    needed = []
    reasons = []
    for j, code in enumerate(geometry.codes):
        if code == FORBIDDEN:
            continue
        one = [0] * len(keys)
        one[j] = 1
        if not geometry.permits(one):
            continue
        if code != ANON:
            needed.append(fitted[j])
        else:
            for role, spec in enumerate(roles):
                if spec["anonymous_slots"] > 0 and any(quota[role] > 0 for quota in geometry.quotas):
                    needed.append(pi[role])
                    if spec["rate"] <= 0.:
                        reasons.append("ANONYMOUS_POSITIVE_SHOTS_WITHOUT_CONVERSION")
    if not needed or any(not 0. < p < 1. for p in needed):
        reasons.append("STRICT_CONVERSION_SUPPORT_UNPROVEN")
    return dict(certified=not reasons, reasons=sorted(set(reasons)), conversion_min=min(needed, default=None),
                conversion_max=max(needed, default=None), role_geometry=geometry.summary(),
                checked_coordinates=len(needed), conversion_sha256=digest([fitted, roles, side["rare"]]))


@dataclass
class Draw:
    volume: np.ndarray
    goal_volume: np.ndarray
    sides: tuple
    old_goals: tuple
    conversion: tuple
    goal_pmfs: tuple
    proposals: int


class Forecast:
    def __init__(self, law, support, version=None, budget=None, *, compatibility=None):
        self.compatibility = compatibility
        self.law = law
        self.support = support
        self.id, self.keys = law.id, law.keys
        self.coordinate = law.original.coord
        self.team = TeamConditional(law.a)
        self.fallback = not all(s["certified"] for s in support)
        self.version, self.budget = version, budget
        self._shots = self._estimate = None

    def binding(self):
        """Связываем параметры и оси распределения с подтверждённой
        версией предматчевых данных."""
        return digest(dict(coordinate=self.coordinate, keys=self.keys, issued=self.law.issued, support=self.support,
                           flex=self.law.flex, component=self.law.original.docs["component"],
                           baseline=self.law.original.docs["baseline"], direct=self.law.direct, gamma=self.law.gamma,
                           grid=self.law.a.grid.caps, q=digest(self.law.q.tolist())))

    def draw(self, size, stream, *, marginal=False):
        size, = api.counts((size,), 1)
        stream, = api.counts((stream,), 1)
        if not size:
            raise ValueError("SAMPLING_BUDGET_MUST_BE_POSITIVE")
        if self.fallback:
            n, _, sides, trials = scenarios.mix(self.law, (), 0., size, stream)
            return Draw(n, np.column_stack([s.goals.sum(axis=1) for s in sides]), sides, (), (), (), trials)
        volume_rng, _, roster_rng, time_rng, total_rng, goal_rng = (np.random.default_rng(seq) for seq in
            np.random.SeedSequence([c.NUMERICAL["seed"], self.id, stream]).spawn(6))
        n, trials = scenarios.pairs(self.law, volume_rng, size)
        # При gamma=1 в R2 тоже расходуется случайное число.
        # Сохраняем порядок выборки
        volume_rng.random(size)
        m = self.team.sample(n, total_rng)
        sides, old_goals, conversions, probability = [], [], [], []
        for i, (kernel, doc) in enumerate(zip(self.law.kernels(), self.law.flex["sides"], strict=True)):
            reserve = ReserveSide(doc)
            result = scenarios.Side.empty(size, len(reserve.keys), repair=True)
            shots = sample_counts(kernel,n[:, i],roster_rng)
            legacy = np.zeros_like(shots)
            conversion = np.empty_like(shots, dtype=float)
            named = reserve.named_count
            conversion[:, :named] = [reserve.pi[p[2]] for p in reserve.named]
            conversion[:, -3:] = reserve.rare_pi
            for offset in range(0, size, 512):
                batch = slice(offset, offset + 512)
                z = sample_roster(reserve, shots[batch], roster_rng, compatibility=self.compatibility)
                t, _ = scenarios.repair(self.law.issued["sides"][i], self.law.fitted, z, time_rng)
                result.shots[batch], legacy[batch] = z.shots, z.goals
                result.time[batch], result.old_time[batch] = t[:, :named], z.seconds
                result.budget[batch] = z.budgets
                result.state[batch, 0], result.state[batch, 1] = 2, z.state
                anon = t[:, named:]
                order = np.argsort(anon == 0, axis=1, kind="stable")[:, :18]
                result.anonymous[batch, :order.shape[1]] = np.take_along_axis(anon, order, axis=1)
                roles = np.column_stack([(a > 0).sum(axis=1) for a in z.anonymous_seconds])
                weights = reserve.shots[z.state] * roles
                exposure = weights.sum(axis=1)
                conversion[batch, -4] = np.divide(weights @ reserve.pi, exposure,
                                                  out=np.zeros_like(exposure), where=exposure > 0.)
                check(np.array_equal(result.time[batch] > 0, z.active), "R3_T1_CHANGED_ROSTER")
            result.goals, pmf = allocate_goals(shots, conversion, m[:, i],
                                               goal_rng.random(shots.shape), marginal)
            check(np.array_equal(result.goals.sum(axis=1), m[:, i]), "R3_GOAL_TOTAL_CHANGED")
            result.validate(n[:, i])
            sides.append(result)
            old_goals.append(legacy)
            conversions.append(conversion)
            probability.append(pmf / size if marginal else None)
        return Draw(n, m, tuple(sides), tuple(old_goals), tuple(conversions), tuple(probability), trials)

    def _result(self, status, **result):
        return dict(status=status, coordinate=self.coordinate, version=self.version,
                    effective_method=c.A11 if self.fallback else c.ANCHOR, **result)

    def _with_result(self, result):
        return self._result(**result)

    def sample(self, size, stream):
        return self._result("OK", sample=self.draw(size, stream))

    def full_sog(self, vector, coordinate_sha256):
        try:
            if coordinate_sha256 != self.coordinate:
                raise ValueError("COORDINATE_MISMATCH")
            obs = [api.counts(v, len(k)) for v, k in zip(vector, self.keys, strict=True)]
            return self._with_result(api.log_result(lambda:self.law.log_parts(obs, 0. if self.fallback else 1.)[2]))
        except (TypeError, ValueError) as error:
            return self._result("INVALID_ARGUMENT", reason=str(error))

    def team_probability(self, shots=None, goals=None):
        try:
            if shots is None and goals is None:
                raise ValueError("PROVIDE_SHOTS_OR_GOALS")
            n = api.counts(shots, 2) if shots is not None else None
            g = api.counts(goals, 2) if goals is not None else None
        except (TypeError, ValueError) as error:
            return self._result("INVALID_ARGUMENT", reason=str(error))
        if g is None:
            return self._with_result(self.law.team_sog(n))
        if n is not None:
            return self._with_result(api.log_result(lambda:self.law.a.joint_team(n, g)[1]))
        pm = self.team.prepare()
        tolerance = self.law.a.norm[1]["tail_mass"]
        if any(v >= k for v, k in zip(g, pm.shape, strict=True)) or pm[g] <= 10 * tolerance:
            return self._result("NUMERICALLY_UNCERTAIN", probability=None, omitted_bound=tolerance)
        return self._with_result(api.log_result(lambda:float(np.log(pm[g]))))

    def regulation_outcomes(self):
        p = self.team.prepare()
        return self._result("OK", probabilities=wdl(p), omitted_bound=self.law.a.norm[1]["tail_mass"])

    def _coordinate(self, side, player, residuals=False):
        if side not in (0, 1):
            return None
        keys = self.keys[side] if residuals else self.keys[side][:-4]
        return keys.index(player) if player in keys else None

    def _estimated(self):
        if self._estimate is None and self.budget:
            self._estimate = self.draw(self.budget, 0, marginal=True)
        return self._estimate

    def person_marginal(self, side, player, target):
        j = self._coordinate(side, player, residuals=not self.fallback)
        if j is None:
            return self._result("OUTSIDE_NAMED_POOL", probabilities=None)
        if target not in ("SOG", "GOALS"):
            return self._result("INVALID_ARGUMENT", probabilities=None)
        method, size = "OK", None
        if self.fallback:
            pm = self.law.named()[side][int(target == "GOALS")][:, j]
        elif target == "SOG":
            if self._shots is None:
                self._shots = self.law.direct_marginals()
            pm = self._shots[side][0][:, j]
        elif self._estimated() is not None:
            pm = self._estimate.goal_pmfs[side][:, j]
            method, size = "OK_APPROXIMATE", len(self._estimate.volume)
        else:
            return self._result("NUMERICALLY_UNCERTAIN", probabilities=None)
        return self._result(method, probabilities=pm.tolist(), mean=float(np.arange(len(pm)) @ pm),
                            mode=int(np.argmax(pm)), trials=size)

    def time_marginal(self, side, player, *, conditional=True):
        j = self._coordinate(side, player)
        if j is None:
            return self._result("OUTSIDE_NAMED_POOL", probabilities=None)
        if self.fallback:
            tables, weights, _ = self.law.a.time(side, [j])
            pm, supported, size, status = tables[:, 0, 1], float(weights[0, 1]), None, "OK"
        elif self._estimated() is not None:
            time = self._estimate.sides[side].time[:, j]
            size = len(time)
            supported = float(np.mean(time > 0))
            pm = np.bincount(time[time > 0], minlength=3601) / max(1, int((time > 0).sum()))
            status = "OK_APPROXIMATE"
        else:
            return self._result("NUMERICALLY_UNCERTAIN", probabilities=None)
        if conditional and not supported:
            return self._result("UNDEFINED_CONDITIONAL" if self.fallback else "NUMERICALLY_UNCERTAIN",
                                probabilities=None, positive_mass=0., trials=size)
        if not conditional:
            pm = pm * supported
            pm[0] = 1. - supported
        return self._result(status, probabilities=pm.tolist(), positive_mass=supported, trials=size,
                            conditional_on_positive_time=conditional, unit="REGULATION_SECONDS")

    def joint_event(self, side, player, shots_at_least, home_goals_at_least=None, *,
                    second_side=None, second_player=None, second_shots_at_least=None, size=8192, stream=0):
        j = self._coordinate(side, player)
        k = self._coordinate(second_side, second_player) if second_side is not None else None
        if j is None or (second_side is not None and k is None):
            return self._result("OUTSIDE_NAMED_POOL", probability=None)
        try:
            n, shot = api.counts((size, shots_at_least), 2)
            if n == 0 or (home_goals_at_least is None) == (second_side is None):
                raise ValueError("CHOOSE_ONE_JOINT_QUERY")
            other, = api.counts((home_goals_at_least if k is None else second_shots_at_least,), 1)
        except (TypeError, ValueError) as error:
            return self._result("INVALID_ARGUMENT", probability=None, reason=str(error))
        draw = self.draw(n, stream)
        p = draw.sides[side].shots[:, j] >= shot
        q = draw.goal_volume[:, 0] >= other if k is None else draw.sides[second_side].shots[:, k] >= other
        return self._with_result(event_estimate(p, q))


def wdl(pm):
    return dict(home_win=float(np.tril(pm, -1).sum()), draw=float(np.trace(pm)),
                away_win=float(np.triu(pm, 1).sum()))


def event_estimate(p, q):
    size = len(p)
    hits = int((p & q).sum())
    low = float(beta.ppf(.025, hits, size - hits + 1)) if hits else 0.
    high = float(beta.ppf(.975, hits + 1, size - hits)) if hits < size else 1.
    good = 0 < hits < size and max(hits / size - low, high - hits / size) <= .02
    return dict(status="OK_APPROXIMATE" if good else "NUMERICALLY_UNCERTAIN",
                probability=hits / size if good else None, product=float(p.mean() * q.mean()),
                hits=hits, trials=size, interval_95=[low, high])
