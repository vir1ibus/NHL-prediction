from math import inf

import numpy as np
from ice_engine.forecast.counts.marginal import state_goal_joint
from ice_engine.forecast.counts.volume import log_poisson
from ice_engine.forecast.direct import contract as r2
from ice_engine.source_archive import api
from ice_engine.team.parent import check
from numba import njit
from scipy.special import logsumexp
from scipy.stats import binom

SERIES = r2.SERIES
PARENT = "2026-11-29_a42dc6ed968248ba8fafdc6a4142653e"
A11, OLD, ANCHOR = r2.A11, "DIRECT_FEAS_OLD_G", "DIRECT_SG_ANCHOR"
DIRECT, GAMMA = "DIRECT_V2", 1.
METHODS = (A11, OLD, ANCHOR)
STEPS = (8192, 32768, 65536)
STREAMS = (0, 1)
NUMERICAL = dict(seed=120291126, streams=STREAMS, budgets=STEPS, agreement=.001,
                 maximum_rise=.01, maximum_pair_tail=1e-8, maximum_pair_first_moment=1e-6,
                 maximum_personal_first_moment=1e-7, probability_roundoff=1e-9)


class TeamConditional:
    """При заданном N берём локальные состояния общей ветви A11
    из одного апостериорного распределения."""

    def __init__(self, projection):
        self.a = projection
        self.weights = np.asarray([mass for mass, _ in projection.parts])
        self.states = [sides for _, sides in projection.parts]
        self.finite = None
        self.goals = None
        self.error = None

    def components(self, totals):
        """Находим вероятность ветви при заданном N и два распределения
        голов при заданных бросках команды и ветви."""
        n = api.counts(totals, 2)
        if self.a.volume_logs(n)[1] == -inf:
            raise ValueError("UNDEFINED_CONDITIONAL")
        log_mass = np.full(len(self.weights), -inf)
        sides = [np.zeros((len(self.weights), k + 1)) for k in n]
        for j, (mass, models) in enumerate(zip(self.weights, self.states, strict=True)):
            factor = np.log(mass)
            for k, (model, shots) in enumerate(zip(models, n, strict=True)):
                log_state = np.log(model.weights) + log_poisson(model.s, shots)
                z = logsumexp(log_state)
                factor += z
                if np.isfinite(z):
                    pi = np.divide(model.g, model.s, out=np.zeros_like(model.g), where=model.s > 0.)
                    check(np.all((0 <= pi) & (pi <= 1.)), "R3_A11_INVALID_CONVERSION")
                    pmf = binom.pmf(np.arange(shots + 1)[None, :], shots, pi[:, None])
                    sides[k][j] = np.exp(log_state - z) @ pmf
            log_mass[j] = factor
        z = logsumexp(log_mass)
        if not np.isfinite(z):
            raise ValueError("UNDEFINED_CONDITIONAL")
        return np.exp(log_mass - z), sides

    def pair(self, totals):
        mass, (home, away) = self.components(totals)
        return (home * mass[:, None]).T @ away

    def prepare(self):
        """Суммируем пары N и G по общей ветви.
        Оцениваем вклад отброшенных значений N."""
        if self.finite is None:
            caps = self.a.grid.caps
            out = np.zeros(tuple(k + 1 for k in caps))
            tables, maximum = [], 0.
            projected = self.a.ratio[1]
            for j, sides in enumerate(self.states):
                h, a = [state_goal_joint(side, cap, cap) for side, cap in zip(sides, caps, strict=True)]
                for p, expected in zip((h, a), self.a.team[j], strict=True):
                    supported = expected > 1e-280
                    maximum = max(maximum, float(np.max(
                        np.abs(p.sum(axis=1)[supported] / expected[supported] - 1.), initial=0.)))
                out += self.weights[j] * (h.T @ projected @ a)
                tables.append((h, a))
            reference = self.a.post_team_goals()[1]
            extended = np.zeros_like(out)
            extended[:min(out.shape[0], len(reference)), :min(out.shape[1], len(reference))] = reference[:out.shape[0], :out.shape[1]]
            self.error = dict(conditional_closure=maximum, joint_g_l1=float(np.abs(out - extended).sum()),
                              mass_error=float(abs(out.sum() - 1.)))
            check(max(self.error.values()) <= NUMERICAL["probability_roundoff"], "R3_TEAM_PAIR_CLOSURE")
            self.finite = tuple(np.stack([v[k] for v in tables]) for k in (0, 1))
            self.goals = out
        return self.goals

    def sample(self, n, rng):
        self.prepare()
        n = np.asarray(n)
        result = np.empty_like(n)
        ordinary = np.all(n <= self.a.grid.caps, axis=1)
        u = rng.random((len(n), 3))
        if np.any(ordinary):
            h, a = n[ordinary].T
            loads = [(self.weights[j] * side[0][h] * side[1][a]) for j, side in enumerate(self.a.team)]
            groups = _categories(np.asarray(loads).T, u[ordinary, 0])
            for i, table in enumerate(self.finite):
                result[ordinary, i] = _categories(table[groups, n[ordinary, i]], u[ordinary, i + 1])
        for row in np.flatnonzero(~ordinary):
            mass, sides = self.components(n[row])
            group = _categories(mass[None, :], u[row:row + 1, 0])[0]
            for i, side in enumerate(sides):
                result[row, i] = _categories(side[group:group + 1], u[row:row + 1, i + 1])[0]
        return result


def _categories(weights, uniform):
    acc = np.cumsum(weights, axis=1)
    check(np.all(acc[:, -1] > 0.), "R3_UNDEFINED_TEAM_CONDITIONAL")
    return np.sum(acc <= (uniform * acc[:, -1])[:, None], axis=1)


def _multiply_allocation(m, a, b):
    return np.asarray([logsumexp([a[j] + b[k - j] for j in range(max(0, k - len(b) + 1),
                                               min(len(a), k + 1))])
                       for k in range(min(m + 1, len(a) + len(b) - 1))])


def allocation_exact(shots, pi, goals):
    """Считаем коэффициенты в логарифмической шкале
    с учётом граничных случаев и редких n."""
    shots = api.counts(shots, len(pi))
    m, = api.counts((goals,), 1)
    pi = np.asarray(pi)
    if np.any(~np.isfinite(pi)) or np.any((pi < 0.) | (pi > 1.)):
        raise ValueError("INVALID_GOAL_CONVERSION")
    lower = sum(s for s, p in zip(shots, pi, strict=True) if p == 1.)
    upper = sum(s for s, p in zip(shots, pi, strict=True) if p > 0.)
    if m < lower or m > upper:
        raise ValueError("UNDEFINED_CONDITIONAL")
    factors = [binom.logpmf(np.arange(min(s, m) + 1), s, p) for s, p in zip(shots, pi, strict=True)]

    prefix, suffix = [np.zeros(1)], [np.zeros(1)]
    for j, factor in enumerate(factors):
        prefix.append(_multiply_allocation(m, prefix[-1], factor))
        suffix.append(_multiply_allocation(m, suffix[-1], factors[len(factors) - 1 - j]))
    result = []
    z = prefix[-1][m]
    for j, factor in enumerate(factors):
        other = _multiply_allocation(m, prefix[j], suffix[len(factors) - 1 - j])
        result.append(np.asarray([np.exp(p + other[m - k] - z) if m - k < len(other) else 0.
                                  for k, p in enumerate(factor)]))
    return float(z), result


@njit(cache=True)
def _goal_batch(shots, chance, totals, uniforms, max_count, marginal):
    """Вычисляем отношения шансов. При обратной выборке
    накапливаем точные условные вероятности."""
    rows, columns = shots.shape
    draws = np.zeros((rows, columns), dtype=np.int32)
    probabilities = np.zeros((max_count + 1, columns))
    for row in range(rows):
        n = totals[row]
        capacity = 0
        largest = 0.
        for j in range(columns):
            prob = chance[row, j]
            if prob == 1.:
                n -= shots[row, j]
                draws[row, j] = shots[row, j]
            elif prob > 0. and shots[row, j]:
                capacity += shots[row, j]
                largest = max(largest, prob / (1. - prob))
        if n < 0 or n > capacity:
            raise ValueError("UNDEFINED_CONDITIONAL")
        if n == 0 or n == capacity:
            for j in range(columns):
                if n > 0 and 0. < chance[row, j] < 1.:
                    draws[row, j] = shots[row, j]
                if marginal:
                    probabilities[draws[row, j], j] += 1.
            continue
        factor = np.zeros((columns, n + 1))
        suffix = np.zeros((columns + 1, n + 1))
        suffix[columns, 0] = 1.
        extent = np.zeros(columns, dtype=np.int32)
        for j in range(columns - 1, -1, -1):
            prob = chance[row, j]
            s = shots[row, j]
            factor[j, 0] = 1.
            if 0. < prob < 1. and s:
                odds = (prob / (1. - prob)) / largest
                extent[j] = min(n, s)
                for t in range(1, extent[j] + 1):
                    factor[j, t] = factor[j, t - 1] * (s - t + 1) / t * odds
            for degree in range(n + 1):
                for t in range(min(degree, extent[j]) + 1):
                    suffix[j, degree] += factor[j, t] * suffix[j + 1, degree - t]
        if suffix[0, n] <= 0. or not np.isfinite(suffix[0, n]):
            raise ArithmeticError("NUMERICALLY_UNCERTAIN_GOAL_COEFFICIENT")
        remaining = n
        prefix = np.zeros(n + 1)
        prefix[0] = 1.
        for j in range(columns):
            if extent[j] == 0:
                if marginal:
                    probabilities[draws[row, j], j] += 1.
                continue
            threshold = uniforms[row, j] * suffix[j, remaining]
            draw, last = 0, 0
            for t in range(min(remaining, extent[j]) + 1):
                p = factor[j, t] * suffix[j + 1, remaining - t]
                if p > 0.:
                    last = t
                    if threshold < p:
                        draw = t
                        break
                    threshold -= p
            else:
                draw = last
            draws[row, j] = draw
            remaining -= draw
            if marginal:
                for t in range(extent[j] + 1):
                    rest = 0.
                    for k in range(n - t + 1):
                        rest += prefix[k] * suffix[j + 1, n - t - k]
                    probabilities[t, j] += factor[j, t] * rest / suffix[0, n]
                for degree in range(n, 0, -1):
                    for t in range(1, min(degree, extent[j]) + 1):
                        prefix[degree] += factor[j, t] * prefix[degree - t]
        if remaining != 0:
            raise ArithmeticError("R3_GOAL_ALLOCATION_CHANGED_TOTAL")
    return draws, probabilities


def allocate_goals(shots, pi, totals, uniforms, marginal=True):
    shots, pi, totals, uniforms = map(np.ascontiguousarray, (shots, pi, totals, uniforms))
    check(np.all(np.isfinite(pi)) and np.all((pi >= 0.) & (pi <= 1.)), "R3_INVALID_GOAL_CONVERSION")
    size = min(shots.max(initial=0), totals.max(initial=0))
    return _goal_batch(shots, pi, totals, uniforms, size, marginal)
