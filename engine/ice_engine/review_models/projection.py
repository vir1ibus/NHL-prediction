from functools import partial

import numpy as np

from ice_engine.forecast.score.conditional import wdl
from ice_engine.forecast.versions import PlayerGoals as allocation
from ice_engine.source_archive.api import counts

from . import shots as personal_shots
from .named import named_vector
from .sampling import NAMED_NAMESPACE, NAMED_SEED, sample_personal
from .team import SamplingBudget, ScoreConditional

MODELS = ("SHOTS_60_TAIL", "TEAM_SCORE_CONDITIONAL", "SHOTS_60_TEAM_CONDITIONAL")


def _vector_score(vector, keys, kernels, log_volume):
    if len(vector) != 2:
        raise ValueError("A full shot vector needs both sides")
    x = [counts(v, len(k)) for v, k in zip(vector, keys, strict=True)]
    totals = tuple(map(sum, x))
    if max(totals) > 160:
        raise ValueError("The requested shot vector exceeds the query limit")
    value = log_volume(totals)
    if value is None:
        return dict(status="NUMERICALLY_UNCERTAIN", reason="OUTSIDE_POSITIVE_SHOT_GRID")
    for s, n, kernel in zip(x, totals, kernels, strict=True):
        result = kernel.conditional(s, n)
        if result["status"] == "ZERO_PROBABILITY":
            return dict(status="STRUCTURAL_ZERO", probability=0., nll=None)
        if result["status"] != "OK":
            return dict(status=result["status"], reason=result.get("reason"))
        value += result["log_probability"]
    if not np.isfinite(value):
        return dict(status="NUMERICALLY_UNCERTAIN", reason="UNRESOLVED_SHOT_VOLUME")
    return dict(status="OK", log_probability=float(value), nll=float(-value))


def _sample_projections(n, g, sides, players, stream, source, named):
    for i, side in enumerate(sides):
        if (not np.array_equal(side["shots"].sum(axis=1), n[:, i]) or
                not np.array_equal(side["goals"].sum(axis=1), g[:, i]) or
                np.any(side["goals"] > side["shots"]) or
                not np.array_equal(side["time"].sum(axis=1) + side["anonymous"].sum(axis=1), side["budget"])):
            raise ArithmeticError("Candidate physical scenario totals do not close")
        for j, row in enumerate(players[i]):
            row["goals_pmf_empirical"] = (np.bincount(side["goals"][:, j]) / len(n)).tolist()
            if j < side["time"].shape[1]:
                seconds = side["time"][:, j]
                active = seconds > 0
                row["regulation_time_empirical"] = dict(trials=len(seconds), active_trials=int(active.sum()),
                    participation=float(active.mean()), mean_seconds=float(seconds.mean()),
                    mean_seconds_when_active=float(seconds[active].mean()) if active.any() else None)
    events = []
    if all(k is not None for k in named):
        h, a = (s["goals"][:, j] >= 1 for s, j in zip(sides, named, strict=True))
        for event, indicator in (("BOTH_NAMED_SCORE", h & a), ("HOME_NAMED_SCORES_AND_WINS", h & (g[:, 0] > g[:, 1]))):
            events.append(dict(event=event, player_keys=[players[i][j]["key"] for i, j in enumerate(named)],
                               hits=int(indicator.sum()), trials=len(n), probability=float(indicator.mean())))
    return dict(status="SAMPLED", accuracy="EMPIRICAL", scenarios=len(n), stream=stream,
                random_source=source, events=events, team_sog=n.tolist(), team_goals=g.tolist(),
                sides=[{k: v.tolist() for k, v in side.items()} for side in sides])


def _frozen_log_volume(forecast, n):
    return forecast.law.a.volume_logs(n)[1]


def _conditional_log_volume(volume, n):
    if any(x >= cap for x, cap in zip(n, volume.shape, strict=True)) or volume[n] <= 0:
        return None
    return float(np.log(volume[n]))


def project_game(card, model, *, shots=None, goals=None, scenarios=0, stream=0, shot_vector=None,
                 named_shots=None, named_goals=None):
    """Проверяем новую модель на архивной карточке PERSONAL до учёта
    результата. Для бросков и голов берём совместную вероятность.
    В сценариях и распределениях игроков используем одно и то же
    число бросков команды."""
    if card.method != "PERSONAL" or model not in MODELS:
        raise ValueError("A prepared PERSONAL card and a supported review model are required")
    if model != "TEAM_SCORE_CONDITIONAL" and card.game["date"] <= personal_shots.SELECTION_LAST:
        return dict(status="NOT_AVAILABLE", model=model, game_id=card.g, reason="PREFIX_SELECTED_AFTER_REQUESTED_GAME",
                    selection_last=personal_shots.SELECTION_LAST)
    if (shots is None) != (goals is None):
        raise ValueError("A joint point needs both shot and goal pairs")
    if (named_shots is None) != (named_goals is None) or (named_shots is not None and shots is None):
        raise ValueError("Named shot and goal vectors require both team totals")
    if shots is not None:
        shots, goals = counts(shots, 2), counts(goals, 2)
        if max(*shots, *goals) > 160:
            raise ValueError("The requested point exceeds the query limit")
    scenarios, stream = counts((scenarios, stream), 2)
    if scenarios > 256:
        raise ValueError("At most 256 physical samples per request")
    revised_team = model != "SHOTS_60_TAIL"
    revised_shots = model != "TEAM_SCORE_CONDITIONAL"
    candidate = None
    forecast, source = personal_shots.issue(card) if revised_shots else (card.f, {})
    if not revised_team:
        volume, score = card.team[:2]
        source.update(team_volume="A11_FROZEN", team_goals="PERSONAL", player_shots="DIRECT_60_PERSONAL_TAIL")
        log_volume = partial(_frozen_log_volume, forecast)
    else:
        candidate = ScoreConditional(card, forecast)
        volume, score = candidate.shots, candidate.goals
        source.update(team_joint="P_PERSONAL(G) * P_R4(N | G)",
                      player_shots="DIRECT_60_PERSONAL_TAIL" if revised_shots else "DIRECT_V2_FROZEN_GIVEN_N",
                      r4_alpha=candidate.r4.alpha, point_grid="ARCHIVED_FINITE_INTEGRATION")
        log_volume = partial(_conditional_log_volume, volume)
    kernels = forecast.law.kernels()
    shot_pmfs, mean_error = [], []
    for i, kernel in enumerate(kernels):
        p, mean, error = kernel.marginals(volume.sum(axis=1-i))
        shot_pmfs.append([dict(key=k, residual=j >= len(card.keys[i])-4, shots_pmf=p[:, j].tolist(),
                               mean_shots=float(mean[j])) for j, k in enumerate(card.keys[i])])
        mean_error.append(float(error))
    team = dict(shots_pair=volume.tolist(), score_pair=score.tolist(), regulation_outcomes=wdl(score),
                team_sog_pmf=[volume.sum(axis=i).tolist() for i in (1, 0)],
                team_goals_pmf=[score.sum(axis=i).tolist() for i in (1, 0)])
    team["shots_pair_accuracy"] = ("FINITE_GRID_APPROXIMATION" if revised_team else "ARCHIVED_VOLUME_WITH_TAIL_BOUND")
    team["score_pair_accuracy"] = "FROZEN_PERSONAL_WITH_PARENT_ERROR"
    if shots is not None:
        point = candidate.point(shots, goals) if revised_team else card.joint_point(shots, goals)
        team["joint_point"] = dict(point, shots=list(shots), goals=list(goals))
    sampling = dict(status="NOT_REQUESTED", scenarios=0,
                    empirical_outputs=["PLAYER_GOALS", "PARTICIPATION", "REGULATION_TIME", "JOINT_EVENTS"])
    if scenarios:
        if not revised_team:
            n, g, sides = sample_personal(forecast, card.rate, scenarios, stream)
            rng = dict(method="PERSONAL_INDEPENDENT_NAMED_V1", seed=allocation.r6.SEED, version=allocation.DRAW_VERSION,
                       named_seed=NAMED_SEED, named_namespace=NAMED_NAMESPACE)
        else:
            rng = dict(method="R4_SCORE_RATIO_REJECTION_AND_PERSONAL_ALLOCATION", seed=20261202)
            try:
                n, g, sides = candidate.sample(card, scenarios, stream)
            except SamplingBudget as error:
                sampling = dict(status="NOT_COMPUTED", reason="REJECTION_WORK_LIMIT", scenarios=0, requested=scenarios,
                                proposals_used=error.args[0], proposal_budget=error.args[1], stream=stream)
        if sampling["status"] != "NOT_COMPUTED":
            named = [next((j for j, p in enumerate(side["players"]) if p["free"]), None) for side in card.rate["sides"]]
            sampling = _sample_projections(n, g, sides, shot_pmfs, stream, rng, named)
    quality = dict(scope="REGULATION", evidence="RETROSPECTIVE_RESEARCH",
                   independent_evaluation="NOT_EVALUATED", known_outcome_used=False,
                   known_outcome_used_scope="PER_GAME_PREDICTION_INPUTS_ONLY",
                   retrospective_model_selection=True, candidate_design="AFTER_ARCHIVED_RESULTS_WERE_AVAILABLE",
                   evaluation_role="RETROSPECTIVE_OUTER" if card.game["section"] == "RETROSPECTIVE_OUTER"
                                   else "DEVELOPMENT_REPLAY",
                   calendar_section=card.game["section"], player_shot_closure_error=mean_error,
                   team_shot_mass=float(volume.sum()), score_mass=float(score.sum()),
                   frozen_parent_volume_tail_bound=card.team[2], frozen_parent_score_error=card.team[4])
    if candidate is not None:
        quality.update(r4_parent_mass_error=candidate.r4.mass_error, max_finite_score_weight=candidate.max_weight,
                       revised_volume_and_derived_player_shots="FINITE_GRID_APPROXIMATION",
                       revised_volume_absolute_error_bound=None)
    if revised_team and revised_shots:
        quality["combined_player_benchmark"] = "RETROSPECTIVE_OUTER_NAMED_SHOTS"
        quality["combined_player_evaluation_file"] = "docs/reviews/optimization_2026-12-02/combined_model_all.json"
    result = dict(status="OK", model=model, game_id=card.g, coordinate_sha256=card.game["coordinate"],
                  source=source, quality=quality, team=team, players=shot_pmfs, sampling=sampling)
    if shot_vector is not None:
        result["full_shot_vector"] = _vector_score(shot_vector, card.keys, kernels, log_volume)
        result["full_shot_vector"]["accuracy"] = ("FINITE_GRID_APPROXIMATION" if revised_team else
                                                   "FROZEN_VOLUME_AND_CONDITIONAL_COUNT_COEFFICIENTS")
    if named_shots is not None:
        result["named_joint_vector"] = named_vector(card, kernels, shots, goals, named_shots, named_goals,
                                                    team["joint_point"])
    return result
