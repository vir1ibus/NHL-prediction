from collections import defaultdict
from datetime import date
from math import log

import numpy as np

from services.releases import region_mass
from services.releases import regions
from .base import RULES, SEED
from .effect import score_variant
from .individual import CONDITIONS, eligible, evaluated, event_losses, law_for, player_laws
from .law import goalie_marginal, mixture


def pmf(values, weights, size=1):
    return np.bincount(values, weights=weights, minlength=size)


def score(p, truth):
    if not np.isclose(p.sum(), 1., rtol=0, atol=1e-8) or np.any(p < -1e-12):
        raise ArithmeticError("Invalid probability mass")
    cdf = np.cumsum(p)
    mass = p[truth] if truth < len(p) else 0.
    return dict(crps=float(np.square(cdf-(np.arange(len(p)) >= truth)).sum()+max(0, truth-len(p))),
                mode_mae=abs(int(np.argmax(p))-truth), median_mae=abs(int(np.searchsorted(cdf, .5))-truth),
                zero=int(mass <= 0), finite_nll=-log(mass) if mass > 0 else None)


def mean_rows(rows):
    return {key: float(np.mean(values)) for key, values in rows.items() if values}


def add(rows, prefix, metrics):
    for name, value in metrics.items():
        if value is not None:
            rows[prefix+"."+name].append(value)


def goalie_scores(game, rosters, data, joint, pools):
    stats = defaultdict(list)
    calibration, masks, zeros = [], [], []
    for group, side in zip(rosters, game["sides"], strict=True):
        pids = [r["id"] for r in group]
        starter = side["starter"]
        if starter:
            target = pids.index(starter) if starter in pids else len(group)-1
            for key in ("control", "uncalibrated", "start"):
                p = np.array([r[key] for r in group])
                add(stats, key, dict(brier=float(np.square(p-np.eye(len(p))[target]).sum()),
                                     nll=-log(p[target]), top1=int(p.argmax() == target),
                                     named_top1=int(pids[p.argmax()] == starter)))
                calibration.extend((key, float(v), int(k == target)) for k, v in enumerate(p))
            stats["coverage.starter"].append(int(starter in pids))
        stats["coverage.played"].extend(int(p["id"] in pids) for p in side["players"] if p["played"] == 1)

    forecasts = player_laws(game, rosters, data, joint, pools)
    for row in forecasts:
        i, player_id, observed = row["side"], row["pid"], row["actual"]
        j = next(j for j, p in enumerate(rosters[i]) if p["id"] == player_id)
        paths, w = joint["paths"][i], joint["starter_weights"][i]
        raw, chance, start, play = goalie_marginal(paths, w, j)
        active = observed["played"]
        if active is not None:
            stats["participation.brier"].append((active-play)**2)
            calibration.append(("participation", play, active))
            if observed["start"] is not None:
                stats["relief.brier"].append((int(active and not observed["start"])-(play-start))**2)
        if observed["shots"]:
            valid = raw["shots"] > 0
            if chance[valid].sum():
                rate = np.average(raw["saves"][valid]/raw["shots"][valid], weights=chance[valid])
                stats["save_fraction.mae"].append(abs(rate-observed["saves"]/observed["shots"]))
        if active == 1 and observed["against"] is not None and play:
            no_goal = chance[raw["against"] == 0].sum()/play
            stats["no_goal_if_played.brier"].append((no_goal-int(observed["against"] == 0))**2)
        for key in raw:
            truth = observed[key]
            if truth is None:
                continue
            masks.append((i, player_id, key, active, observed["start"]))
            for condition in CONDITIONS:
                if not eligible(observed, condition):
                    continue
                for name, laws in row["distributions"].items():
                    prefix = ("" if name == "joint" else "history.")+condition+"."+key
                    law = law_for(laws[key], condition)
                    if law is None:
                        stats[prefix+".undefined_count"].append(1)
                        zeros.append(dict(side=i, pid=player_id, target=key, fact=truth, model=name,
                                          condition=condition, reason="CONDITION_HAS_NO_SAMPLED_MASS"))
                        continue
                    values = score(law, evaluated(truth, key))
                    add(stats, prefix, values)
                    if values["zero"]:
                        zeros.append(dict(side=i, pid=player_id, target=key, fact=truth, model=name,
                                          condition=condition, reason="OBSERVATION_OUTSIDE_FINITE_SCENARIOS"))
    return stats, calibration, masks, forecasts, zeros


def compare(game, sides, data, joint, model, pools, elo, official):
    rows, calibration, masks, personal, zeros = goalie_scores(game, sides, data, joint, pools)
    effect = model["effect"]
    base, exact = data["score"], joint["exact"]
    average = mixture(base, sides, 0., effect["alpha"], elo)
    raw = score_variant(base, sides, effect, elo, "joint", alpha=0.)
    truth = tuple(game["goals"])
    outcome = np.eye(3)[regions(*truth)]
    predictions = {}
    models = [("base", base), ("average", average), ("no_elo", raw), ("joint", exact)]
    models.extend((k, score_variant(base, sides, effect, elo, k)) for k in ("global", "expected", "top"))
    for label, matrix in models:
        p = region_mass(matrix)
        predictions[label] = dict(hda=p.tolist(), score_mass=float(matrix[truth]))
        add(rows, label, dict(wdl_brier=float(np.square(p-outcome).sum()), draw_brier=float((p[1]-outcome[1])**2),
                              wdl_logloss=-log(p @ outcome), score_nll=-log(matrix[truth])))
        for i, goal in enumerate(truth):
            add(rows, label+".goals", score(matrix.sum(axis=1-i), goal))
    weights = joint["weights"]
    # Отдельно проверяем сетку для графика и аналитический расчёт
    # правдоподобия счёта
    display = joint["score"]
    display_mass = float(display[truth])
    predictions["display"] = dict(hda=region_mass(display).tolist(), score_mass=display_mass)
    add(rows, "display", dict(zero=int(display_mass == 0),
                              finite_nll=-log(display_mass) if display_mass > 0 else None))
    for i, goal in enumerate(truth):
        add(rows, "display.goals", score(display.sum(axis=1-i), goal))
    frequencies = np.zeros_like(base)
    idx = tuple(data["goals"].T)
    np.add.at(frequencies, idx, 1)
    represented = region_mass(base*(frequencies > 0))
    base_weights = base[idx] / frequencies[idx] * (region_mass(base)/represented)[regions(*idx)]
    for i in range(2):
        team_shots = game["shots"][i]
        if team_shots is not None:
            for name, w in (("base", base_weights), ("joint", weights)):
                add(rows, name+".sog", score(pmf(data["sog"][:, i], w), team_shots))
        for j, player_id in enumerate(data[f"ids{i}"]):
            actual = official.get((i, int(player_id)))
            if actual is None:
                continue
            goals = data[f"goals{i}"][:, j]
            for name, w in (("base", base_weights), ("joint", weights)):
                add(rows, name+".skater", score(pmf(goals, w), actual))
    events, n_events = event_losses(game, sides, data, joint, official)
    if events:
        for label, value in zip(("joint.event_brier", "independent.event_brier", "independent.event_impossible_mass"),
                                events, strict=True):
            rows[label].append(value)
    for key, values in list(rows.items()):
        if key.endswith(".zero"):
            rows[key+"_count"] = [int(sum(values))]
        if key.endswith(".undefined_count"):
            rows[key] = [sum(values)]
    return dict(gid=game["gid"], day=game["day"], season=game["season"], losses=mean_rows(rows),
                n={k: len(v) for k, v in rows.items() if k.endswith(".crps")} | {"joint.event_brier": n_events},
                calibration=calibration, masks=masks, unseen=joint["unseen"], scenarios=len(weights),
                predictions=predictions, observed_score=truth), personal, zeros


def paired(records, control, candidate, days):
    blocks = defaultdict(lambda: defaultdict(list))
    for row in records:
        values = row["losses"]
        if control in values and candidate in values:
            year = row["season"]
            block = (date.fromisoformat(row["day"])-date(year, 9, 1)).days//days
            blocks[year][block].append(values[control]-values[candidate])
    if not blocks:
        return dict(days=days, control=control, candidate=candidate, games=0, gain=None, low=None, high=None)
    rng = np.random.default_rng(SEED)
    total = np.zeros(RULES["bootstrap"])
    n = np.zeros_like(total)
    gains = []
    for season in sorted(blocks):
        group = list(blocks[season].values())
        counts = np.array([len(v) for v in group])
        sums = np.array([sum(v) for v in group])
        gains.extend(x for v in group for x in v)
        indices = rng.integers(len(group), size=(len(total), len(group)))
        total += sums[indices].sum(axis=1)
        n += counts[indices].sum(axis=1)
    low, high = np.quantile(total/n, [.025, .975])
    return dict(days=days, control=control, candidate=candidate, games=len(gains),
                gain=float(np.mean(gains)), low=float(low), high=float(high))


def aggregate(records):
    metrics, calibration = [], []
    for season in ("all", *RULES["test_seasons"]):
        subset = [r for r in records if season == "all" or r["season"] == season]
        keys = sorted({k for row in subset for k in row["losses"]})
        for k in keys:
            values = [r["losses"][k] for r in subset if k in r["losses"]]
            metrics.append(dict(season=season, metric=k, matches=len(values),
                                value=float(sum(values) if k.endswith("_count") else np.mean(values))))
        bins = defaultdict(list)
        for row in subset:
            for key, probability, truth in row["calibration"]:
                bins[key, min(9, int(probability*10))].append((probability, truth))
        for (key, number), bucket in sorted(bins.items()):
            p, y = np.mean(bucket, axis=0)
            calibration.append(dict(season=season, model=key, lower=number/10, n=len(bucket),
                                    probability=float(p), observed=float(y)))
    controls = ("wdl_logloss", "score_nll", "draw_brier", "goals.crps", "goals.mode_mae", "sog.crps",
                "sog.mode_mae", "skater.crps", "skater.mode_mae")
    comparisons = [("base."+k, "joint."+k) for k in ("wdl_brier", *controls)]
    comparisons.extend([(control+"."+k, "start."+k) for control in ("control", "uncalibrated") for k in ("brier", "nll")])
    comparisons.append(("independent.event_brier", "joint.event_brier"))
    for variant in ("top", "average", "no_elo", "global", "expected"):
        comparisons.extend((variant+"."+k, "joint."+k) for k in ("wdl_brier", "score_nll", "goals.crps"))
    comparisons.extend((f"history.{case}.{target}.{metric}", f"{case}.{target}.{metric}")
                       for case in CONDITIONS for target in ("time", "shots", "saves", "against")
                       for metric in ("crps", "mode_mae", "median_mae"))
    intervals = [paired(records, a, b, d) for a, b in comparisons for d in RULES["block_days"]]
    guards = {"base."+k for k in controls} | {"control.nll"}
    failed = sorted({r["candidate"] for r in intervals if r["control"] in guards and
                     (not r["games"] or r["gain"] < -1e-10)})
    primary = [r for r in intervals if r["control"] == "base.wdl_brier"]
    passed = all(r["games"] and r["gain"] >= .001 and r["low"] > 0 for r in primary) and not failed
    return metrics, calibration, intervals, dict(passed=bool(passed), weaker_or_missing=failed, primary=primary)
