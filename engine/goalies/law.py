from collections import defaultdict
from math import log

import numpy as np
from ice_engine.forecast.ice_time.law import allocate as allocate_clock

from services.releases import region_mass, regions, score_regions, tilt_score

from .base import RULES, SEED
from .learning import probabilities, relief_choices


# Корректируем вероятности счёта с сохранением условных распределений PERSONAL
def conditional_pairs(matrix, sides, beta, alpha, elo, *, top=False, shift=0.):
    home, away = np.ogrid[:matrix.shape[0], :matrix.shape[1]]
    if abs(matrix.sum()-1) > 1e-8 or np.any(matrix < 0):
        raise ValueError("PERSONAL score grid must be complete")
    for i, left in enumerate(sides[0]):
        for j, right in enumerate(sides[1]):
            mass = left["start"] * right["start"]
            if top:
                if (i, j) != tuple(np.argmax([p["start"] for p in group]) for group in sides):
                    continue
                mass = 1.
            if not mass:
                continue
            score = matrix * np.exp((shift+beta*right["strength"])*home + (shift+beta*left["strength"])*away)
            score /= score.sum()
            if alpha:
                score = tilt_score(score, alpha, elo).matrix
            yield i, j, mass, score


def mixture(matrix, sides, beta, alpha=0., elo=None, *, top=False, shift=0.):
    score = sum(m*p for _, _, m, p in conditional_pairs(matrix, sides, beta, alpha, elo, top=top, shift=shift))
    if abs(score.sum()-1) > 1e-8:
        raise ArithmeticError("Starter mixture lost mass")
    return score


def state_code(against, own):
    return 7*np.clip(against, 0, 7) + np.clip(against-own, -3, 3) + 3


# Оценка нагрузки вратарей, замен и времени игры с пустыми воротами
def workload(games, *, through=None):
    pools, deficits, controls = defaultdict(list), defaultdict(list), defaultdict(list)
    for game in games:
        if game["season"] > (RULES["starter_training_through"] if through is None else through):
            continue
        for i, side in enumerate(game["sides"]):
            if not side["complete"] or side["empty_goals"] is None or side["empty_clock"] == "MASKED":
                continue
            players = [p for p in side["players"] if p["played"]]
            first = next((p for p in players if p["start"]), None)
            if first is None or not players:
                continue
            empty, goals = side["empty_seconds"], side["empty_goals"]
            if goals and not empty:
                continue
            relief = 3600-empty-first["time"]
            goal_total = sum(p["against"] for p in players)
            save_total = sum(p["saves"] for p in players)
            # Сглаживаем долю событий по времени на льду.
            # Голы в пустые ворота исключаем
            fraction = relief/(3600-empty)
            share_g = (goal_total-first["against"] + 2*fraction)/(goal_total+2)
            share_s = (save_total-first["saves"] + 4*fraction)/(save_total+4)
            index = int(state_code(game["goals"][1-i], game["goals"][i]))
            # Возвращение вратаря проверяем по событиям до и после замены.
            # Первый бросок по воротам сменщика даёт верхнюю границу
            # времени первого выхода
            opening = first["time"]
            if relief > 0 and opening > 1 and side.get("return_observed"):
                opening = max(1, min(opening-1, side["relief_first_attempt"]))
            clock = side.get("skater_clock")
            deficit = clock["deficit"] if clock else -1
            pools[index].append([empty, goals, relief, share_g, share_s, opening, deficit])
            if deficit >= 0:
                deficits[index].append(deficit)
            for p in players:
                if game["shots"][1-i] and p["shots"] <= game["shots"][1-i]:
                    controls["start" if p["start"] else "relief"].append(
                        [p["time"], p["shots"]/game["shots"][1-i], (p["against"]+1.8)/(p["shots"]+20)])
    if not deficits or not controls["relief"]:
        raise ValueError("Missing complete training profiles")
    return {k: {str(key): rows for key, rows in v.items()}
            for k, v in (("profiles", pools), ("deficits", deficits), ("controls", controls))}


def closest_bucket(pool, key):
    return min(pool, key=lambda k: (abs(k//7-key//7)+abs(k%7-key%7), k))


def draw_load(pools, against, own, rng):
    code = state_code(against, own)
    profiles = np.empty((len(code), 7))
    history, deficits = pools["profiles"], pools["deficits"]
    for key in np.unique(code):
        selected = np.flatnonzero(code == key)
        bank = history[closest_bucket(history, int(key))]
        profiles[selected] = bank[rng.integers(len(bank), size=len(selected))]
        missing = selected[profiles[selected, -1] < 0]
        if len(missing):
            fallback = deficits[closest_bucket(deficits, int(key))]
            profiles[missing, -1] = fallback[rng.integers(len(fallback), size=len(missing))]
    return profiles.T


# Корректировка весов сценариев по счёту для каждой пары вратарей и исхода
def weights(matrix, scenarios, sides, effect, elo):
    goals = scenarios["goals"]
    idx = tuple(goals.T)
    frequencies = np.zeros_like(matrix)
    np.add.at(frequencies, idx, 1)
    area = score_regions(matrix)
    seen = frequencies > 0
    counts = frequencies[idx]
    by_starter = [np.zeros((len(s), len(goals))) for s in sides]
    exact = np.zeros_like(matrix)
    for i, j, mass, score in conditional_pairs(matrix, sides, effect["beta"], effect["alpha"], elo,
                                              shift=effect.get("shift", 0.)):
        exact += mass*score
        represented = region_mass(score*seen, area)
        if np.any(represented <= 0):
            raise ArithmeticError("Missing scenario outcome region")
        correction = region_mass(score, area)/represented
        w = mass * score[idx] * correction[area[idx]] / counts
        by_starter[0][i] += w
        by_starter[1][j] += w
    shared = by_starter[0].sum(axis=0)
    if not np.allclose(shared, by_starter[1].sum(axis=0), rtol=0, atol=1e-12):
        raise ArithmeticError("Inconsistent paired starter projections")
    empirical = np.zeros_like(matrix)
    np.add.at(empirical, idx, shared)
    if not np.allclose(region_mass(empirical), region_mass(exact), atol=1e-10, rtol=0):
        raise ArithmeticError("Outcome and score matrix disagree")
    return by_starter, shared, empirical, exact, float(exact[~seen].sum())


def extra_skater(data, i, empty, deficit, rng):
    # Сохраняем состав и доли времени на льду
    # с учётом длительности игры в меньшинстве
    named, anon = data[f"time{i}"], data[f"anonymous{i}"]
    values = np.column_stack((named, anon)).astype(np.int32)
    old = data[f"budget{i}"].astype(np.int32)
    if np.any(values.sum(axis=1) != old):
        raise ValueError("Input player time budget drift")
    regular_budget = 18000-deficit
    values, _ = allocate_clock(np.log(np.maximum(values, 1)), regular_budget, values > 0)
    rows = np.arange(len(values))
    choices = (values > 0) & (values+empty[:, None] <= 3600)
    slot = np.argmax(np.where(choices, rng.random(values.shape), -1), axis=1)
    values[rows, slot] += empty
    budget = regular_budget+empty
    if (not np.all(choices.any(axis=1)) or np.any(values < 0) or np.any(values > 3600)
            or np.any(values.sum(axis=1) != budget) or np.any(budget > 21600)
            or np.any((values > 0).sum(axis=1) > 18)):
        raise ArithmeticError("Extra-attacker allocation broke the time budget")
    return dict(time=values[:, :named.shape[1]], anonymous=values[:, named.shape[1]:], budget=budget,
                extra=slot, deficit=deficit, parent_budget=old)


def allocate(scenarios, i, roster, model, pools, rng):
    opponent_shots, opponent_goals = scenarios["sog"][:, 1-i], scenarios["goals"][:, 1-i]
    own = scenarios["goals"][:, i]
    empty, en, sub, p_goal, p_save, opening, deficit = draw_load(pools, opponent_goals, own, rng)
    empty = empty.astype(np.int32)
    en = np.minimum(en.astype(np.int32), opponent_goals)
    sub = sub.astype(np.int32)
    reserve_goals = rng.binomial(opponent_goals-en, np.where(sub > 0, p_goal, 0.))
    reserve_saves = rng.binomial(opponent_shots-opponent_goals, np.where(sub > 0, p_save, 0.))
    starter = dict(time=3600-empty-sub, against=opponent_goals-en-reserve_goals, saves=opponent_shots-opponent_goals-reserve_saves)
    relief = dict(time=sub, against=reserve_goals, saves=reserve_saves)
    for profile in (starter, relief):
        profile["shots"] = profile["saves"]+profile["against"]
        if (np.any(profile["time"] < 0) or np.any(profile["against"] < 0) or np.any(profile["saves"] < 0)
                or np.any((profile["time"] == 0) & (profile["shots"] > 0))):
            raise ArithmeticError("Invalid goalie support")
    if (np.any(starter["time"] <= 0) or np.any((empty == 0) & (en > 0))
            or not np.array_equal(starter["shots"]+relief["shots"]+en, opponent_shots)
            or not np.array_equal(starter["against"]+relief["against"]+en, opponent_goals)
            or not np.all(starter["time"]+relief["time"]+empty == 3600)):
        raise ArithmeticError("Goalie and team scenarios do not reconcile")
    replacement = np.full((len(roster), len(opponent_shots)), -1, dtype=np.int16)
    for j in range(len(roster)):
        ids, candidates = zip(*relief_choices(roster, j), strict=True)
        distribution = probabilities(candidates, model["relief"])
        replacement[j, sub > 0] = rng.choice(ids, size=int((sub > 0).sum()), p=distribution)
    opening = np.where(sub > 0, opening, starter["time"]).astype(np.int32)
    if np.any(opening < 1) or np.any(opening > starter["time"]):
        raise ArithmeticError("Invalid goalie stints")
    return dict(starter=starter, relief=relief, empty=empty, en=en, replacement=replacement, opening=opening,
                skaters=extra_skater(scenarios, i, empty, deficit.astype(np.int32), rng))


def goalie_components(side, weights, j):
    start = weights[j] if j < len(weights) else np.zeros(weights.shape[1])
    relief = np.sum(weights * (side["replacement"] == j), axis=0)
    return start, relief


# При усреднении по стартовым вратарям учитываем вероятность невыхода один раз
def goalie_marginal(side, w, j):
    start, relief = goalie_components(side, w, j)
    chances = np.r_[start, relief]
    p_start, participation = float(start.sum()), float(chances.sum())
    if not 0 <= p_start <= participation+1e-12 or participation > 1+1e-10:
        raise ArithmeticError("Inconsistent goalie participation")
    raw = {key: np.r_[side["starter"][key], side["relief"][key]] for key in side["starter"]}
    return raw, chances, p_start, min(1., participation)


# Связываем голы и сейвы с вратарём на льду или пустыми воротами
def assign_events(data, attack, path, rng):
    assigned = []
    for field in ("against", "saves"):
        is_goal = field == "against"
        authors = data[f"goals{attack}"]
        if not is_goal:
            authors = data[f"shots{attack}"]-authors
        n, width = authors.shape
        slots = np.column_stack((path["starter"][field], path["relief"][field],
                                 path["en"] if is_goal else np.zeros(n, int)))
        if not np.array_equal(authors.sum(axis=1), slots.sum(axis=1)):
            raise ValueError("Goalie attribution gap")
        author = np.repeat(np.arange(n*width), authors.ravel())
        owner = np.repeat(np.arange(n*3), slots.ravel())
        permutation = np.argsort(author//width + rng.random(len(author)))
        if not np.array_equal(author[permutation]//width, owner//3):
            raise ValueError("Attribution crossed a match scenario")
        assigned.append((owner//3, author[permutation]%width, owner%3))
    return assigned


def project(scenarios, gid, sides, model, pools, elo, *, shot_events=False):
    rng = np.random.default_rng([SEED, gid, int(scenarios["stream"])])
    w, common, empirical, exact, unseen = weights(scenarios["score"], scenarios, sides, model["effect"], elo)
    trajectories = []
    for i, group in enumerate(sides):
        if (not np.allclose([r["start"] for r in group], w[i].sum(axis=1), rtol=0, atol=1e-10)
                or abs(w[i].sum()-1.) > 1e-10):
            raise ArithmeticError("Starter normalization")
        if (np.any(scenarios[f"goals{i}"] > scenarios[f"shots{i}"])
                or not np.array_equal(scenarios[f"goals{i}"].sum(axis=1), scenarios["goals"][:, i])
                or not np.array_equal(scenarios[f"shots{i}"].sum(axis=1), scenarios["sog"][:, i])):
            raise ArithmeticError("Invalid PERSONAL attacking totals")
        trajectories.append(allocate(scenarios, i, group, model, pools, rng))
    # Если итоги совпали, распределяем каждый тип атакующих событий отдельно
    events = [assign_events(scenarios, i, trajectories[1-i], rng) for i in range(2)] if shot_events else None
    return dict(paths=trajectories, starter_weights=w, weights=common, score=empirical, exact=exact,
                unseen=unseen, events=events)
