from collections import Counter
from datetime import date, timedelta
from functools import partial
from math import isfinite

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, gammaln, logsumexp

from ice_engine.core.files import digest

from . import contract as c
from .law import poisson_log, quadrature
from .parent import check


def eligible(records, cutoff, target, allowed_roles=c.FIT_SPLITS):
    for row in records:
        frame = row["frame"]
        if frame["day"] >= cutoff or frame["split"] not in allowed_roles:
            continue
        for side, (sog, goals) in zip(frame["sides"], row["values"], strict=True):
            if sog is None or target == c.GOALS and (goals is None or sog == 0):
                continue
            yield [frame["day"], frame["id"], frame["split"], side["team"], side["opponent"],
                   side["home"], side["x"], sog, goals if target == c.GOALS else None]


def design(side_rows, teams, center, scale, used):
    n = len(side_rows)
    names = {t: i for i, t in enumerate(teams)}
    k = len(teams)
    matrix = np.zeros((n, 2+2*k+len(used)))
    matrix[:, 0] = 1.
    matrix[:, 1] = [r[2] for r in side_rows]
    for i, (team, opponent, _, _) in enumerate(side_rows):
        if team in names:
            matrix[i, 2+names[team]] = 1.
        if opponent in names:
            matrix[i, 2+k+names[opponent]] = 1.
    if used:
        a = np.asarray([r[3] for r in side_rows], dtype=float)[:, used]
        matrix[:, 2+2*k:] = np.where(np.isfinite(a), (a-center)/scale, 0.)
    return matrix


def _regression_objective(x, goals, w, y, b):
    eta = x @ b
    # Ограничиваем шаг, а не итоговые вероятности
    if np.max(np.abs(eta)) > 200.:
        return np.inf, np.zeros_like(b)
    if goals:
        loss = np.sum(w * np.logaddexp(0., eta)-y*eta)
        deriv = w*expit(eta)-y
    else:
        mean = np.exp(eta)
        loss = np.sum(mean-y*eta)
        deriv = mean-y
    penalty = b[1:]
    grad = x.T @ deriv
    grad[1:] += c.L2*penalty
    return loss+.5*c.L2*(penalty @ penalty), grad


def regression(rows, cutoff, target, *, allowed_roles=c.FIT_SPLITS):
    check(all(r[0] < cutoff and r[2] in allowed_roles for r in rows), "T7_POST_CUTOFF_TRAINING_ROW")
    goals = target == c.GOALS
    w = np.array([r[-2] for r in rows], dtype=float) if goals else np.ones(len(rows))
    y = np.array([r[-1] if goals else r[-2] for r in rows], dtype=float)
    clubs = sorted({v for r in rows for v in r[3:5]})
    reference = "BOS" if "BOS" in clubs else clubs[0] if clubs else None
    teams = [t for t in clubs if t != reference]
    prefix = digest(rows)
    prior = (float(y.sum())+1)/(float(w.sum())+2) if w.sum() else c.TRAIN_POLICY["cold_conversion"]
    meta = dict(target=target, cutoff=cutoff, train_rows=len(rows), train_matches=len({r[1] for r in rows}),
                first_source=rows[0][0] if rows else None, max_source=rows[-1][0] if rows else None,
                source_keys_sha256=prefix, split_counts=dict(Counter(r[2] for r in rows)),
                reference=reference, teams=teams, total_attempts=int(w.sum()) if goals else None,
                successes=int(y.sum()) if goals else None, L2=c.L2, attempts=[])
    if len(rows) < c.MIN_REG or not y.sum() or goals and y.sum() == w.sum():
        return meta | dict(status="GLOBAL_CONVERSION" if goals else c.BASE, pi=prior if goals else None,
                           reason="INSUFFICIENT_OR_DEGENERATE_TRAINING")
    raw = np.asarray([r[6] for r in rows], dtype=float)
    present = np.isfinite(raw)
    center = np.where(present, raw, 0.).sum(axis=0)/np.maximum(1, present.sum(axis=0))
    filled = np.where(present, raw, center)
    scale = np.std(filled, axis=0)
    scale[scale < 1e-12] = 1.
    start = np.log(prior/(1-prior)) if goals else np.log(y.mean())
    for reduced in (False, True):
        used = [] if reduced else list(range(len(c.FEATURES)))
        x = design([r[3:7] for r in rows], teams, center[used], scale[used], used)
        initial = np.zeros(x.shape[1])
        initial[0] = start

        objective = partial(_regression_objective, x, goals, w, y)

        opt = minimize(objective, initial, jac=True, method="L-BFGS-B",
                       options={k: c.TRAIN_POLICY[k] for k in ("ftol", "gtol", "maxiter")})
        valid = bool(opt.success and isfinite(opt.fun) and np.isfinite(opt.x).all())
        meta["attempts"].append(dict(reduced=reduced, success=valid, iterations=int(opt.nit),
                                     reason=str(opt.message), optimum=float(opt.fun) if isfinite(opt.fun) else None))
        if valid:
            return meta | dict(status="TEAM_EFFECTS" if reduced else "FULL", coefficients=opt.x.tolist(),
                               feature_columns=used, center=center[used].tolist(), scale=scale[used].tolist())
    return meta | dict(status=c.BASE, reason="FULL_AND_REDUCED_OPTIMIZATION_FAILED")


def predict(frame, shot_fit, goal_fit, control):
    key = (frame["day"], frame["id"])
    for fit in (shot_fit, goal_fit):
        check(fit["cutoff"] <= frame["day"] and (fit["max_source"] is None or fit["max_source"] < fit["cutoff"]),
              f"T7_FUTURE_FIT. {key}")
    sides = [[v[k] for k in ("team", "opponent", "home", "x")] for v in frame["sides"]]
    if control:
        check((control["day"], control["split"], control["season"], control["teams"]) ==
              (frame["day"], frame["split"], frame["season"], [v[0] for v in sides])
              and control["feature"] == frame["source_sha256"]
              and control["channel"] == c.CHANNEL and control["scope"] == c.SCOPE,
              f"T7_PREGAME_CONTROL_KEY_CHANGED. {key}")
    use_baseline = any(f["status"] == c.BASE for f in (shot_fit, goal_fit))
    if use_baseline:
        check(control is not None, "T7_REQUIRED_WARMUP_BASELINE_MISSING")
        mu, pi = control["laws"][c.BASE]
    else:
        params = []
        for f, transform in ((shot_fit, np.exp), (goal_fit, expit)):
            if f["status"] == "GLOBAL_CONVERSION":
                params.append([f["pi"]]*2)
                continue
            x = design(sides, f["teams"], np.array(f["center"]), np.array(f["scale"]), f["feature_columns"])
            params.append(transform(x @ f["coefficients"]).tolist())
        mu, pi = params
    check(all(isfinite(v) and v > 0 for v in mu) and all(isfinite(v) and 0 <= v <= 1 for v in pi),
          "T7_NONFINITE_REGRESSION_FORECAST")
    return dict(id=frame["id"], day=frame["day"], split=frame["split"], season=frame["season"],
                teams=[v[0] for v in sides], cutoff=shot_fit["cutoff"], feature=frame["features_sha256"],
                feature_source=frame["source_sha256"], max_history_day=frame["max_source_day"],
                mean_id=digest(shot_fit), conversion_id=digest(goal_fit),
                mean_status=shot_fit["status"], conversion_status=goal_fit["status"],
                status=c.BASE if use_baseline else c.REG, mu=mu, pi=pi,
                controls=control["laws"] if control else {},
                historical_controls_id=control["id"] if control else None,
                score_scales=control["scales"] if control else None)


def factor_rows(issued, past, cutoff, *, allowed_roles=c.FIT_SPLITS):
    lower = (date.fromisoformat(cutoff)-timedelta(days=c.LOOKBACK)).isoformat()
    rows = []
    for row in past:
        frame = row["frame"]
        game_id, day = frame["id"], frame["day"]
        prediction = issued.get(game_id)
        shots = [x[0] for x in row["values"]]
        if not lower <= day < cutoff or prediction is None or None in shots:
            continue
        check(prediction["day"] == day and prediction["split"] == frame["split"]
              and prediction["cutoff"] <= day and frame["split"] in allowed_roles
              and prediction["teams"] == [v["team"] for v in frame["sides"]],
              f"T7_FACTOR_IN_SAMPLE_PREDICTION. {game_id}")
        rows.append(dict(id=game_id, date=day, fit_cutoff=prediction["cutoff"], split=frame["split"],
                         mean_id=prediction["mean_id"], status=prediction["status"],
                         mean=prediction["mu"], shots=shots))
    return lower, rows


def dispersion(rows, lower, cutoff, levels=c.FACTOR_GRID):
    check(all(lower <= r["date"] < cutoff and r["fit_cutoff"] <= r["date"] for r in rows),
          "T7_OUTSIDE_FACTOR_WINDOW")
    summary = dict(cutoff=cutoff, lower_inclusive=lower, matches=len(rows),
                   max_source=rows[-1]["date"] if rows else None, first_source=rows[0]["date"] if rows else None,
                   sequential_sha256=digest(rows), split_counts=dict(Counter(r["split"] for r in rows)),
                   b0_fallback_cases=sum(r["status"] == c.BASE for r in rows), ref_nodes=c.CALIBRATION_NODES)
    if len(rows) < c.MIN_FACTOR:
        return summary | dict(sigma=(0., 0.), reason="INSUFFICIENT_PAST_PAIRS", candidates=[])
    y = np.array([r["shots"] for r in rows])
    mu = np.array([r["mean"] for r in rows])
    fallback = np.array([r["status"] == c.BASE for r in rows])
    saved = float(-poisson_log(y[fallback], mu[fallback]).sum())
    y, mu = y[~fallback], mu[~fallback]
    values = []
    if len(y):
        # Выносим слагаемые, которые не зависят от компонента
        base = (y*np.log(mu)-gammaln(y+1)).sum(axis=1)
        for sig in levels:
            w, f = quadrature(*sig, c.CALIBRATION_NODES)
            layer = y @ np.log(f).T - mu @ f.T
            loss = saved - float((base+logsumexp(layer+np.log(w), axis=1)).sum())
            values.append((list(sig), loss/len(rows)))
    else:
        values = [(list(sig), saved/len(rows)) for sig in levels]
    best = min(n for _, n in values)
    sigma, loss = min((v for v in values if v[1] <= best+c.TIE), key=lambda v: (sum(x*x for x in v[0]), v[0]))
    return summary | dict(sigma=sigma, nll=loss, reason="TRAILING_PREDICTIVE_NLL", candidates=values,
                          upper_grid_boundary=max(sigma) == max(c.SCALE))
