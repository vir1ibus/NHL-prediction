from collections import defaultdict
from math import comb
import numpy as np
from scipy.special import logsumexp
from scipy.stats import binom
from ice_engine.individual.lineup import Side
from ice_engine.forecast.allocation.roster import compatible
from ice_engine.forecast.personal.kernel import conditional_log, effective
from ice_engine.source_archive.api import counts


class ExactSumBudget(Exception):
    """Для расчёта одной точки в интерфейсе пришлось бы
    перебрать слишком много слагаемых."""


def _log_count_mass(shots, probabilities, degree):
    """Коэффициенты производящей функции суммы независимых
    величин Бернулли до степени G."""
    masses = np.full(degree + 1, -np.inf)
    masses[0] = 0.
    for s, p in zip(shots, probabilities, strict=True):
        if not s or p == 0:
            continue
        if p == 1:
            masses = np.pad(masses, (s, 0), constant_values=-np.inf)[:degree+1]
            continue
        for _ in range(s):
            masses[1:] = np.logaddexp(masses[1:] + np.log1p(-p), masses[:-1] + np.log(p))
            masses[0] += np.log1p(-p)
    return masses


def _anonymous_rates(reserve, shots):
    """Для обеих групп неизвестных игроков восстанавливаем состав
    по тем же правилам, что и при выборке."""
    state, (forward, defense), _ = compatible(reserve, np.array([shots]))
    posterior = state[0] / state.sum()
    weights = defaultdict(float)
    for i, (nf, nd) in enumerate(reserve.quotas):
        if not posterior[i]:
            continue
        pair = np.outer(forward.t[0, nf], defense.t[0, nd])
        # В этой ветви хотя бы один бросок приходится на неизвестного игрока
        pair[0, 0] = 0.
        pair *= posterior[i] / pair.sum()
        for f, d in zip(*np.nonzero(pair), strict=True):
            exposure = reserve.shots[i] * (f, d)
            if exposure.sum() <= 0:
                raise ArithmeticError("Undefined conversion of positive anonymous shots")
            p = float(exposure @ reserve.pi / exposure.sum())
            weights[p] += pair[f, d]
    if abs(sum(weights.values())-1.) > 1e-10:
        raise ArithmeticError("Anonymous role posterior does not normalize")
    return weights.items()


def _compositions(total, allowed):
    if not len(allowed):
        if total == 0:
            yield ()
        return
    if len(allowed) == 1:
        if allowed[0] or total == 0:
            yield (total,)
        return
    for k in range(total + 1 if allowed[0] else 1):
        for rest in _compositions(total-k, allowed[1:]):
            yield (k, *rest)


def _side(kernel, reserve, personal, shots, goals, n, g):
    remaining, named_goals = n - sum(shots), sum(goals)
    residual_goals = g - named_goals
    if remaining < 0 or not 0 <= residual_goals <= remaining or any(y > x for x, y in zip(shots, goals, strict=True)):
        return -np.inf
    parent_p = np.array([reserve.pi[row[2]] for row in reserve.named])
    named_log = conditional_log(shots, goals, effective(parent_p, personal))
    if not np.isfinite(named_log):
        return named_log
    parent_named = _log_count_mass(shots, parent_p, g)
    kernel = kernel.extended(n)
    allowed = kernel.kernels[-4:, 1] > 0
    active_residuals = int(allowed.sum())
    terms = comb(remaining + active_residuals - 1, active_residuals - 1) if active_residuals else int(remaining == 0)
    if terms > 1024 or terms * max(1, g) * max(1, remaining) > 200_000:
        raise ExactSumBudget(terms)
    rates = None
    anonymous_factors = {}
    result = -np.inf
    for residual in _compositions(remaining, allowed):
        vector = (*shots, *residual)
        shot_mass = kernel.conditional(vector, n)
        if shot_mass["status"] == "ZERO_PROBABILITY":
            continue
        if shot_mass["status"] != "OK":
            raise ArithmeticError("Unresolved feasible player shot likelihood")
        retained = 0.
        if g and remaining and sum(shots):
            if residual[0] and rates is None:
                rates = tuple(_anonymous_rates(reserve, vector))
            a = residual[0]
            if a not in anonymous_factors:
                p, w = np.array(rates if a else ((0., 1.),)).T
                anonymous_factors[a] = np.log(w), binom.logpmf(np.arange(g+1), a, p[:, None])
            log_weights, anon = anonymous_factors[a]
            rare = _log_count_mass(residual[1:], reserve.rare_pi, g)
            nonanon = np.array([logsumexp(parent_named[:j+1] + rare[j::-1]) for j in range(g+1)])
            normalizers = logsumexp(anon + nonanon[::-1], axis=1)
            if not np.isfinite(normalizers).all():
                raise ArithmeticError("Undefined allocation given team goals")
            other = logsumexp(anon[:, :residual_goals+1] + rare[residual_goals::-1], axis=1)
            retained = parent_named[named_goals] + logsumexp(log_weights + other - normalizers)
        result = np.logaddexp(result, shot_mass["log_probability"] + retained)
    return float(result + named_log)


def named_vector(card, kernels, n, g, shot_vectors, goal_vectors, team_point):
    if len(shot_vectors) != 2 or len(goal_vectors) != 2:
        raise ValueError("Named vectors require both teams")
    x = [counts(v, len(k)-4) for v, k in zip(shot_vectors, card.keys, strict=True)]
    y = [counts(v, len(k)-4) for v, k in zip(goal_vectors, card.keys, strict=True)]
    if any(a > b for a, b in zip(g, n, strict=True)):
        return dict(status="STRUCTURAL_ZERO", conditional_status="UNDEFINED_TEAM_CONDITIONAL", nll=None)
    if any(sum(xi) > ni or sum(yi) > gi or gi - sum(yi) > ni - sum(xi) or
           any(b > a for a, b in zip(xi, yi, strict=True))
           for xi, yi, ni, gi in zip(x, y, n, g, strict=True)):
        return dict(status="STRUCTURAL_ZERO", conditional_status="ZERO_PROBABILITY", nll=None)
    try:
        conditional = sum(_side(kernels[i], Side(card.f.law.flex["sides"][i]),
                                [p["personal"][0] for p in card.rate["sides"][i]["players"]], x[i], y[i], n[i], g[i])
                          for i in (0, 1))
    except ExactSumBudget as error:
        return dict(status="NOT_COMPUTED", conditional_status="EXACT_SUM_BUDGET_EXCEEDED",
                    potential_residual_allocations=error.args[0], nll=None)
    if conditional == -np.inf:
        return dict(status="STRUCTURAL_ZERO", conditional_status="ZERO_PROBABILITY", nll=None)
    if not np.isfinite(conditional) or conditional > 1e-9:
        raise ArithmeticError("Invalid joint likelihood of named shot and goal authors")
    result = dict(status=team_point["status"], conditional_status="OK", conditional_nll=-min(0., conditional),
                  accuracy="FINITE_ROSTER_AND_RESIDUAL_MARGINALIZATION", axes="ALL_NAMED_BOTH_TEAMS")
    result["nll"] = result["conditional_nll"] + team_point["nll"] if team_point["status"] == "OK" else None
    return result
