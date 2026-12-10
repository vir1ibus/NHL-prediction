from collections import defaultdict
from functools import partial
from math import log

import numpy as np
from scipy.optimize import minimize

from services.releases import region_mass
from services.releases import regions

from .base import RULES
from .law import mixture
from .learning import starter_forecast

MODES = ("global", "expected", "top", "joint")


def players_for(sides, mode):
    if mode == "joint":
        return sides
    result = []
    for roster in sides:
        if mode == "top":
            skill = max(roster, key=lambda p: p["start"])["strength"]
        elif mode == "expected":
            skill = sum(p["start"]*p["strength"] for p in roster)
        else:
            skill = 0.
        result.append([dict(start=1., strength=skill)])
    return result


def fixtures(rows, model, prior):
    return [(g, starter_forecast(slate, model, prior), score, elo) for g, slate, score, elo in rows]


def _objective(strength, home_count, away_count, matrix, obs, prior, target, x):
    shift, beta = x[0], x[1] if len(x) == 2 else 0.
    home, away = shift+beta*strength[1], shift+beta*strength[0]
    h_factor = np.exp(home[:, :, None]*home_count)
    a_factor = np.exp(away[:, :, None]*away_count)
    mass = h_factor @ matrix @ a_factor.transpose(0, 2, 1)
    probability = obs * (prior * (np.exp(home*target[0, :, None])[:, :, None] *
                                   np.exp(away*target[1, :, None])[:, None, :]/mass)).sum(axis=(1, 2))
    return float(-np.log(probability).sum()+.5*(x@x))


def fit(rows, mode):
    # При обучении и расчёте учитываем вероятность старта каждого вратаря.
    # Для каждой пары проверяем, что нормирующий множитель положителен
    h, a = (max(r[2].shape[i] for r in rows) for i in range(2))
    size = 4 if mode == "joint" else 1
    matrix = np.zeros((len(rows), h, a))
    strength = np.zeros((2, len(rows), size))
    weights = np.zeros_like(strength)
    target = np.empty((2, len(rows)), dtype=int)
    for j, (g, sides, p, _) in enumerate(rows):
        matrix[j, :p.shape[0], :p.shape[1]] = p
        target[:, j] = g["goals"]
        for i, group in enumerate(players_for(sides, mode)):
            for k, person in enumerate(group):
                strength[i, j, k] = person["strength"]
                weights[i, j, k] = person["start"]
    row_index = np.arange(len(rows))
    obs = matrix[row_index, *target]
    if np.any(obs <= 0):
        raise ValueError("Invalid training score support")
    prior = weights[1, :, :, None] * weights[0, :, None, :]
    home_count, away_count = np.arange(h), np.arange(a)

    objective = partial(_objective, strength, home_count, away_count, matrix, obs, prior, target)

    n = 1 if mode == "global" else 2
    result = minimize(objective, np.zeros(n), bounds=[(-.35, .35)]*n, method="L-BFGS-B")
    if not result.success:
        raise ArithmeticError(f"Unable to fit {mode} score law: {result.message}")
    return dict(shift=float(result.x[0]), beta=float(result.x[1]) if n == 2 else 0.,
                fit_nll=float((result.fun-.5*(result.x@result.x))/len(rows)), n=len(rows))


def score_variant(matrix, sides, effect, elo, mode, *, alpha=None):
    chosen = effect["variants"][mode]
    return mixture(matrix, players_for(sides, mode), chosen["beta"], effect["alpha"] if alpha is None else alpha,
                   elo, shift=chosen["shift"])


def tune_nll(rows, fitted, mode):
    losses = [-log(mixture(p, players_for(sides, mode), fitted["beta"], shift=fitted["shift"])[tuple(g["goals"])])
              for g, sides, p, _ in rows]
    return float(np.mean(losses))


def select_effect(training, tuning, model):
    grid = []
    for prior in RULES["strength_prior_shots"]:
        fit_rows, tune_rows = fixtures(training, model, prior), fixtures(tuning, model, prior)
        fitted = fit(fit_rows, "joint")
        grid.append(fitted | dict(prior=prior, nll=tune_nll(tune_rows, fitted, "joint")))
    chosen = min(grid, key=lambda item: item["nll"])
    fit_rows, tune_rows = fixtures(training, model, chosen["prior"]), fixtures(tuning, model, chosen["prior"])
    variants = {"joint": chosen}
    for mode in MODES[:-1]:
        fitted = fit(fit_rows, mode)
        variants[mode] = fitted | dict(nll=tune_nll(tune_rows, fitted, mode))
    losses = defaultdict(list)
    for game, sides, p, elo in tune_rows:
        observed = np.eye(3)[regions(*game["goals"])]
        raw = region_mass(mixture(p, sides, chosen["beta"], shift=chosen["shift"]))
        adjusted = region_mass(mixture(p, sides, chosen["beta"], 1., elo, shift=chosen["shift"]))
        for alpha in RULES["elo_grid"]:
            losses[alpha].append(float(np.square((1-alpha)*raw+alpha*adjusted-observed).sum()))
    averages = {alpha: float(np.mean(values)) for alpha, values in losses.items()}
    return chosen | dict(grid=grid, variants=variants, alpha=min(averages, key=averages.get), alpha_brier=averages)
