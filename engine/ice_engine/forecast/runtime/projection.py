from contextlib import ExitStack
from functools import cached_property
from math import exp, expm1, isfinite, log, log1p

import numpy as np

from ice_engine.core.files import digest
from ice_engine.core.state import inside
from ice_engine.forecast.counts import scenarios as a11_scenarios
from ice_engine.forecast.ice_time.projection import residuals
from ice_engine.forecast.personal.law import Allocation
from ice_engine.forecast.personal.law import assemble
from ice_engine.forecast.runtime import contract as c, engine
from ice_engine.forecast.score import draw as draw_events
from ice_engine.forecast.score import draw as draw_random
from ice_engine.forecast.score import goals as anchor_contract
from ice_engine.forecast.score import mixture as predictions
from ice_engine.forecast.score import scenarios
from ice_engine.forecast.score.conditional import event_estimate, wdl
from ice_engine.forecast.score.draw import ConditionalDraw
from ice_engine.forecast.score.draw import load_array
from ice_engine.forecast.score.team import hashed_array
from ice_engine.forecast.versions import DrawCalibration as draw_contract, PlayerGoals as allocation_contract
from ice_engine.individual.storage import read_game
from ice_engine.review_models.sampling import NAMED_NAMESPACE, NAMED_SEED, sample_personal
from ice_engine.source_archive import api

BUDGET = c.r11.r10.BUDGET
B = c.r11.r10.B
PROJECTION_VERSION = "personal.frozen-projection.v2"


def bounded(value, error, *, structural=False, mode="ANALYTIC_BOUNDED", exact_log=None):
    if structural:
        return dict(status="STRUCTURAL_ZERO", probability=0., lower=0., upper=0., log_probability=None,
                    nll=None, nll_status="POSITIVE_INFINITY", accuracy=mode)
    lower, upper = max(0., value - error), min(1., value + error)
    if value <= 0. or lower == 0.:
        return dict(status="NUMERICALLY_UNCERTAIN", probability=None, lower=lower, upper=upper,
                    point_estimate=value, log_probability=None, nll=None, nll_status="NUMERICALLY_UNCERTAIN", accuracy=mode)
    log_value = log(value) if exact_log is None else exact_log
    return dict(status="OK", probability=value, lower=lower, upper=upper, log_probability=log_value,
                nll=-log_value, nll_status="OK", accuracy=mode)


def _quantile(cum, p, q):
    j = int(np.searchsorted(cum, q))
    return j if j < len(p) else None


def _threshold_value(maximum, p, trials, tail, k):
    if k == 0:
        return dict(status="OK", probability=1., lower=1., upper=1.)
    if maximum is not None and k > maximum:
        return bounded(0., 0., structural=True)
    p0 = float(p[k:].sum())
    if trials is None:
        return bounded(min(1., p0), tail)
    # Отсутствие события в выборке не исключает его в следующих матчах
    upper = min(1., p0 + (3. / trials if p0 == 0. else 2. * np.sqrt(p0 * (1.-p0) / trials)))
    return dict(status="OK_APPROXIMATE" if p0 else "NUMERICALLY_UNCERTAIN",
                probability=p0 if p0 else None, point_estimate=p0, upper=upper,
                uncertainty="EMPIRICAL_RESOLUTION", scenarios=trials)


def pmf(probabilities, *, detail=True, tail=0., moment_bound=None, unit="COUNT", trials=None,
        condition="UNCONDITIONAL", threshold=None, maximum=None):
    mass_values = np.asarray(probabilities)
    mass = float(mass_values.sum())
    c.require(mass_values.ndim == 1 and len(mass_values) > 0 and np.all(np.isfinite(mass_values)) and np.all(mass_values >= 0.) and
              abs(mass - 1.) <= max(1e-8, tail + 1e-12), "SERVING_PMF_MASS")
    cum = np.cumsum(mass_values)
    mode = int(np.argmax(mass_values))
    best = float(mass_values[mode])
    runner_up = float(np.partition(mass_values, -2)[-2]) if len(mass_values) > 1 else 0.
    # Точность по выборке не гарантирует аналитических границ вероятности
    mode_tol = tail if trials is None else 1. / np.sqrt(trials)
    mode_ambiguous = (best - runner_up <= 2 * mode_tol or best <= tail) and mode_tol > 0.

    thresholds = (1, 2, 3) if unit != "REGULATION_SECONDS" else (300, 600, 900, 1200)
    if threshold is not None:
        thresholds = sorted({*thresholds, threshold})
    result = dict(status="OK_APPROXIMATE" if trials else "OK",
        mean=float(np.arange(len(mass_values)) @ mass_values), median=_quantile(cum, mass_values, .5), mode=None if mode_ambiguous else mode,
        mode_status="NUMERICALLY_UNCERTAIN" if mode_ambiguous else "OK",
        central_intervals={str(n): [_quantile(cum, mass_values, (100-n)/200), _quantile(cum, mass_values, 1-(100-n)/200)] for n in (50, 80, 95)},
        thresholds={str(k): _threshold_value(maximum, mass_values, trials, tail, k) for k in thresholds},
        units=unit, condition=condition, axis="INTEGER_ASCENDING",
        mathematical_support=dict(minimum=1 if condition == "T>0" else 0, maximum=maximum),
        displayed_support=[0, len(mass_values)-1], displayed_mass=mass, tail_mass_upper=tail if not trials else None,
        tail_first_moment_upper=moment_bound, scenarios=trials,
        accuracy="SCENARIO_ESTIMATE" if trials else "ANALYTIC_BOUNDED")
    if detail:
        result.update(probabilities=mass_values.tolist(), cdf=cum.tolist())
    return result


def pair(values, tail, error, moment, target, limits=None):
    c.require(values.ndim == 2 and np.all(np.isfinite(values)) and np.all(values >= 0.) and
              abs(float(values.sum())-1.) <= 1e-8, "SERVING_PAIR_MASS")
    shape = values.shape if limits is None else tuple(min(m, k+1) for m, k in zip(values.shape, limits, strict=True))
    shown = values[:shape[0], :shape[1]]
    omitted = max(0., float(values.sum() - shown.sum()))
    return dict(units=target, condition="UNCONDITIONAL", axes=["HOME", "AWAY"],
        support="NONNEGATIVE_INTEGERS", displayed_shape=list(shape), probabilities=shown.tolist(),
        displayed_mass=float(shown.sum()), omitted_known_grid_mass=omitted,
        tail_mass_upper=omitted + tail, full_grid_tail_mass_upper=tail,
        absolute_probability_error=error, full_grid_tail_first_moment_upper=moment, accuracy="ANALYTIC_BOUNDED")


def counts(values, width):
    # Если игроки команды неизвестны, оставляем соответствующую ось пустой
    if values.shape[1] == 0:
        return np.empty((width, 0))
    return np.stack([np.bincount(column, minlength=width) / len(values) for column in values.T], axis=1)


def bind(project, task, *, compatibility=None):
    """До расчёта проекций проверяем, применимо ли основное
    предматчевое распределение."""
    with ExitStack() as stack:
        recipes, db = predictions.from_support(str(project), task["recipe"], task["support"], stack)
        g = task["game"]["game_id"]
        proof = read_game(db, "support", g)
        c.require(proof and (proof["date"], proof["coordinate"]) ==
                  (task["game"]["date"], task["game"]["coordinate"]), "RECIPE_COORDINATE_MISMATCH")
        f = recipes.forecast(proof, proof["side_proof"], c.LAWS["ANCHOR"], BUDGET, compatibility=compatibility)
    return proof, f


class Card:
    def __init__(self, project, game, task, method, version_info, producer, *, archive_ref=None,
                 computed=None, two_shots=None, compatibility=None):
        self.project, self.game, self.task, self.method = project, game, task, method
        self.g = game["game_id"]
        self.proof, self.f = bind(project, task, compatibility=compatibility)
        self.keys = self.f.keys
        c.require(self.proof["teams"] == game["teams"] and
            all(tuple(k[-4:]) == c.RESIDUALS for k in self.keys), "SERVING_CLUB_OR_ROSTER_CHANGED")
        self.rate = engine.addressed(inside(project, task["rates"]["file"]), "rates", self.g) if task["rates"] else None
        self.frozen_draw = engine.addressed(inside(project, task["draw"]["file"]), "issued", self.g) if task["draw"] else None
        self.record = None
        self.coefficient = B if method in ("PERSONAL", "DRAW") else 0.
        self.two_shots = two_shots
        law = c.LAWS[method]
        issued = self.f.law.issued
        last_fact = self.rate["latest_fact"] if self.rate and method == "PERSONAL" else issued["before"]
        c.require(last_fact < game["date"] and issued["before"] < game["date"] and issued["cutoff"] <= game["date"],
                  "SERVING_TIME_LEAK")
        if method in ("PERSONAL", "DRAW"):
            reference = computed or archive_ref
            self.record = engine.addressed(inside(project, reference["file"]), "personal", self.g)
            d, r = self.record, self.rate
            c.require(d and d["date"] == game["date"] and d["coordinate"] == game["coordinate"] and
                d["methods"][c.MODELS[method]] == law and d["keys"] == [list(k) for k in self.keys] and
                d["budget"] == BUDGET and not d["outcomes_used"] and digest(r) == d["rate_sha256"] and
                d["q_sha256"] == self.frozen_draw["q_sha256"] and d["team_goals_sha256"] == self.frozen_draw["goal_pair_sha256"],
                "PERSONAL_ARCHIVED_ADDRESS")
        coordinates = digest(self.keys)
        version = digest([game["game_id"], method, law, c.HISTORY, c.SCOPE, task["proof"], game["coordinate"],
                          coordinates, producer["implementation_version"], producer["numerical_execution_version"]])
        cutoff = dict(exclusive_match_date=game["date"], precision="DAY", publication_timestamp=None,
                      pregame_model_cutoff=issued["cutoff"], verified_historical_publication=False)
        self.meta = dict(game_id=self.g, teams=game["teams"], date=game["date"], season=game["season"],
            method=method, model=c.MODELS[method], law_version=law, forecast_version=version,
            parameter_version=producer["parameter_version"], implementation_version=producer["implementation_version"],
            numerical_execution_version=producer["numerical_execution_version"],
            serving_implementation_version=version_info, information_mode=c.HISTORY, stat_scope=c.SCOPE,
            cutoff=cutoff, pregame_cutoff=cutoff,
            last_history_fact_date=last_fact, input_sha256=task["proof"], coordinate_sha256=game["coordinate"],
            coordinate_keys_sha256=coordinates, known_outcome_used=False,
            operation="COMPUTE_PREPARED" if computed else "READ_ARCHIVED",
            provenance=dict(producer=producer, bank_sha256=(computed or archive_ref or task["support"])["sha256"],
                            model_input_hashes={k: task[k]["sha256"] for k in ("support", "draw", "rates") if task[k]}),
            capabilities=dict(team=True, named_players=True, time=True, observations_route=True, joint_scenarios=True,
                full_sog_vector_nll="SUPPORTED_IN_FROZEN_KERNEL", full_joint_personal_sog_goals_nll="NOT_IMPLEMENTED",
                user_roster_changes="USER_SCENARIO_NOT_SUPPORTED"),
            warnings=["HISTORICAL_PUBLICATION_TIME_UNVERIFIED", "REGULATION_ONLY", "INDEPENDENT_EVALUATION_NOT_EVALUATED"])

    @cached_property
    def draw(self):
        return ConditionalDraw(self.f)

    @cached_property
    def draw_given_shots(self):
        """Вероятность ничьей на конечной сетке
        при заданных бросках обеих команд."""
        bank = self.frozen_draw
        grid = load_array(bank["draw_given_n"])
        q = self.f.law.q
        c.require(grid.shape == q.shape and bank["b"] == self.coefficient and
                  hashed_array(q) == bank["q_sha256"] and
                  hashed_array(grid) == bank["draw_given_n_sha256"] == self.record["normalizer_sha256"],
                  "SERVING_DRAW_NORMALIZER_MISMATCH")
        return grid

    @cached_property
    def team(self):
        a = self.f.law.a
        q = self.f.law.q
        tail, moment = a.norm[1]["tail_mass"], a.norm[1]["tail_first_moment"]
        if self.method == "A11":
            goal = a.post_team_goals()[1]
            err = tail + abs(float(goal.sum())-1.) + np.finfo(float).eps * 512
        elif self.frozen_draw:
            d = self.frozen_draw
            goal = load_array(d["goal_pair"] if self.coefficient else d["anchor_goals"])
            c.require(np.array_equal(q, load_array(d["q"])) and hashed_array(q) == d["q_sha256"] and
                      (not self.coefficient or hashed_array(goal) == d["goal_pair_sha256"]), "TEAM_BANK_LAW_MISMATCH")
            err = d["check"]["probability_error" if self.coefficient else "probability_error_anchor"]
            original = d["wdl_draw" if self.coefficient else "wdl_anchor"]
            c.require(np.max(np.abs(np.asarray(tuple(wdl(goal).values()))-original)) <= 1e-8,
                      "SERVING_ARCHIVED_WDL")
        else:
            goal, _, proof = self.draw.prepare(0.)
            err = proof["probability_error"]
        return q, goal, float(tail), float(moment), float(err)

    def full_shot_nll(self, vector, coordinate_version):
        if coordinate_version != self.game["coordinate"]:
            raise c.ServingError("VERSION_MISMATCH", 409, reason="SHOT_VECTOR_COORDINATE_VERSION")
        if any(len(v) != len(k) or sum(v) > 160 for v,k in zip(vector,self.keys,strict=True)):
            raise c.ServingError("INVALID_ARGUMENT", 422, reason="SHOT_VECTOR_AXES_OR_QUERY_LIMIT")
        gamma = 0. if self.method == "A11" else 1.
        value = self.f.law.log_parts(vector, gamma)[2]
        if value == -np.inf:
            answer = bounded(0., 0., structural=True)
        else:
            c.require(isfinite(value) and value <= 1e-9, "SHOT_VECTOR_NLL_VALUE")
            answer = dict(status="OK", probability=exp(value) if value > -745 else None, log_probability=value,
                          nll=-value, nll_status="OK", accuracy="ANALYTIC_LOG_CONTRACTION_FLOAT64")
        return answer | dict(coordinate_keys=[list(k) for k in self.keys], units="NATURAL_LOG",
                             joint_personal_sog_goals_nll="NOT_IMPLEMENTED")

    def team_card(self, limits=None, score=(2, 1), four=None):
        q, goals, tail, moment, error = self.team
        h, a = score
        point = float(goals[h, a]) if h < goals.shape[0] and a < goals.shape[1] else 0.
        fixed = ((0, 0), (1, 2), (27, 31))
        queries = [(n, (min(2, n[0]), min(1, n[1]))) for n in fixed] if four is None else [four]
        return dict(team_sog=[pmf(q.sum(axis=i), tail=tail, moment_bound=moment) for i in (1, 0)],
            team_goals=[pmf(goals.sum(axis=i), tail=error) for i in (1, 0)],
            shots_pair=pair(q, tail, tail, moment, "TEAM_SOG", limits),
            score_pair=pair(goals, tail, error, moment, "TEAM_GOALS", limits),
            regulation_outcomes=dict(probabilities=wdl(goals), order=["home_win", "draw", "away_win"],
                                     accuracy="ANALYTIC_BOUNDED", absolute_probability_error=error),
            exact_score=dict(home=h, away=a, **bounded(point, error)),
            team_joint_sog_goals=dict(support="0<=GOALS<=SOG_ON_EACH_SIDE", axes=["HOME_SOG", "AWAY_SOG", "HOME_GOALS", "AWAY_GOALS"],
                probabilities=[dict(shots=list(n), goals=list(g), **self.joint_point(n, g)) for n, g in queries]))

    def joint_point(self, n, g):
        n, g = api.counts(n, 2), api.counts(g, 2)
        if any(y > x for x, y in zip(n, g, strict=True)):
            return bounded(0., 0., structural=True)
        value = self.f.law.a.joint_team(n, g)[1]
        if not isfinite(value):
            return bounded(0., self.team[4])
        if self.coefficient:
            q = self.f.law.q
            within_grid = all(k < limit for k, limit in zip(n, q.shape, strict=True)) and q[n] > 0.
            d = float(self.draw_given_shots[n]) if within_grid else float(np.trace(self.f.team.pair(n)))
            value = value + self.coefficient * (g[0] == g[1]) - log1p(expm1(self.coefficient) * d)
        # Вероятность ячейки считаем напрямую в логарифмической шкале.
        # На неё не влияет масса за сетками отдельных распределений
        p = exp(value)
        if p == 0.:
            return dict(status="OK_LOG_ONLY", probability=None, log_probability=value, nll=-value,
                        nll_status="OK", accuracy="ANALYTIC_LOG_CONTRACTION_FLOAT64")
        error = p * np.expm1(c.r11.r10.TOL["log_probability"])
        return bounded(p, float(error), mode="ANALYTIC_LOG_CONTRACTION_FLOAT64", exact_log=value)

    @cached_property
    def base_draw(self):
        if self.method == "A11":
            n, _, sides, proposals = a11_scenarios.mix(self.f.law, (), 0., BUDGET, 0)
            return n, np.column_stack([s.goals.sum(axis=1) for s in sides]), sides, proposals
        z = self.f.draw(BUDGET, 0, marginal=self.method == "ANCHOR")
        return z.volume, z.goal_volume, z.sides, z

    @cached_property
    def projected_goals(self):
        if self.method in ("PERSONAL", "DRAW"):
            return self.retained_goal_distributions()
        n, g, sides, draw = self.base_draw
        goals = [counts(side.goals, int(g[:, i].max())+1) for i, side in enumerate(sides)]
        if self.method == "ANCHOR":
            goals = [np.asarray(p) for p in draw.goal_pmfs]
        else:
            for i, p in enumerate(goals):
                result = self.f.law.named()[i][1]
                width = max(len(p), len(result))
                goals[i] = p = np.pad(p, ((0, width-len(p)), (0, 0)))
                p[:, :-4] = np.pad(result, ((0, width-len(result)), (0, 0)))
        return goals, g.mean(axis=0).tolist(), None

    def retained_goal_distributions(self):
        d = self.record
        index = c.r11.r7.METHODS.index(c.MODELS[self.method])
        histogram = [np.zeros((n+1, 4), dtype=np.int64) for n in d["grid_caps"]]
        block_mu = []
        width = BUDGET // 8
        for block in d["blocks"]:
            seed, rng = draw_random.initialize(c.r11.r10.SEED, c.LAWS["PERSONAL"], self.g, block["stream"], block["block"])
            x = scenarios.measure_pregame(self.f, width, seed)
            goals, proposals = draw_random.new_totals(self.f.team, x.n, x.old_m, B, rng)
            c.require(seed == block["seed"] and hashed_array(x.n) == block["volume_sha256"] and
                hashed_array(goals) == block["team_goals_sha256"] and list(x.roster_signatures) == block["roster_sha256"] and
                proposals == block["draw_proposals"], "RESIDUAL_PROJECTION_RANDOM_STREAM_MISMATCH")
            for i, (s, pi) in enumerate(zip(x.shots, x.conversions, strict=True)):
                a, _ = scenarios.allocate_checked(s, pi, goals[:, i], x.goal_rng.random(s.shape), marginal=False)
                residual_histogram = a[:, -4:]
                c.require(hashed_array(residual_histogram) == block["residual_sha256"][i] and
                          hashed_array(s) == block["shot_sha256"][i], "RESIDUAL_PROJECTION_SOURCE_MISMATCH")
                hist = histogram[i]
                for j, v in enumerate(residual_histogram.T):
                    hist[:, j] += np.bincount(v, minlength=len(hist))
            block_mu.append(goals.mean(axis=0))
        means = np.asarray(block_mu)
        pmfs = []
        for i, residual_histogram in enumerate(histogram):
            named = assemble(d, i).mean(axis=(0, 1))[index]
            k = max(len(named), int(np.flatnonzero(residual_histogram.sum(axis=1))[-1])+1)
            pmfs.append(np.column_stack([np.pad(named, ((0, k-len(named)), (0, 0))), residual_histogram[:k] / (2*BUDGET)]))
        return pmfs, means.mean(axis=0).tolist(), (means.std(axis=0, ddof=1)*6/np.sqrt(len(means))).tolist()

    @cached_property
    def shots(self):
        if self.method != "A11":
            return [d[0] for d in self.f.law.direct_marginals()]
        q = self.f.law
        result = []
        for i, (p, _goals, _tail) in enumerate(q.named()):
            other = residuals(q.a, i, range(4))[:, :, 1]
            width = max(len(p), len(other))
            result.append(np.column_stack([np.pad(x, ((0, width-len(x)), (0, 0))) for x in (p, other)]))
        return result

    @cached_property
    def seconds(self):
        n, goals, sides, _ = self.base_draw
        for i, side in enumerate(sides):
            side.validate(n[:, i])
            c.require(np.array_equal(side.goals.sum(axis=1), goals[:, i]), "SERVING_BASE_STATE_GOAL_SUM")
        if self.method == "A11":
            unpacked = [self.f.law.a.time(i, list(range(len(k)-4))) for i, k in enumerate(self.keys)]
            return [(p[:, :, 1], mass[:, 1], None) for p, mass, _ in unpacked]
        result = []
        for side in sides:
            unconditional = counts(side.time, 3601)
            p = unconditional.copy()
            mass = np.count_nonzero(side.time, axis=0) / len(side.time)
            p[0, :] = 0.
            p = np.divide(p, mass, out=np.zeros_like(p), where=mass > 0.)
            result.append((p, mass, BUDGET))
        return result

    def row(self, side, j, *, detail=False, thresholds=(None, None, None)):
        keys = self.keys[side]
        player = keys[j]
        residual = type(player) is str
        _, _, tail, _, _ = self.team
        block_trials = 2 * BUDGET if self.record else BUDGET
        pm_goal = self.projected_goals[0][side][:, j]
        shot = pmf(self.shots[side][:, j], detail=detail, tail=tail,
                   moment_bound=1e-7, threshold=thresholds[0], unit="SOG")
        goal = pmf(pm_goal, detail=detail, tail=tail if self.method == "A11" else 0.,
                   trials=None if self.method == "A11" and not residual else block_trials,
                   threshold=thresholds[1], unit="GOALS")
        result = dict(side=("HOME", "AWAY")[side], club=self.game["teams"][side],
                      player_id=None if residual else player, residual_category=player if residual else None,
                      shots=shot, goals=goal, time=None, role=None, participation=None)
        if not residual:
            if self.rate:
                r = self.rate["sides"][side]["players"][j]
                result.update(role=r["role"], role_source=r["role_source"],
                              prior_club=r["prior_club"], prior_club_date=r["prior_club_date"])
            t, active, trials = self.seconds[side]
            value = float(active[j])
            c.require(-1e-10 <= value <= 1.+1e-10, "TIME_PARTICIPATION_MASS_OUTSIDE_RANGE")
            p_plays = min(1., max(0., value))
            time = dict(status="OK_APPROXIMATE" if trials else "OK", unit="REGULATION_SECONDS",
                        condition="T>0", participation=p_plays)
            if p_plays:
                unconditional = t[:, j] * p_plays
                unconditional[0] = 1. - p_plays
                # Вероятность участия оцениваем по доле сценариев с T > 0
                positive_trials = round(trials * p_plays) if trials is not None else None
                time.update(conditional=pmf(t[:, j], detail=detail, unit="REGULATION_SECONDS", trials=positive_trials,
                                    condition="T>0", threshold=thresholds[2], maximum=3600),
                    unconditional=pmf(unconditional, detail=detail, unit="REGULATION_SECONDS",
                        trials=trials, threshold=thresholds[2], maximum=3600))
            else:
                time.update(status="NUMERICALLY_UNCERTAIN" if trials else "NOT_ESTIMABLE", conditional=None,
                            unconditional=None if trials else pmf([1.], detail=detail, unit="REGULATION_SECONDS",
                                threshold=thresholds[2], maximum=0),
                            reason="POSITIVE_TIME_MASS_NOT_ESTABLISHED")
            result.update(time=time, participation=dict(probability=p_plays, condition="T>0",
                accuracy="SCENARIO_ESTIMATE" if trials else "ANALYTIC_BOUNDED",
                fact_calibration="NOT_EVALUATED", scenarios=trials))
        return result

    def common_summary(self):
        q, g, tail, _, _ = self.team
        pmfs, goal_sample, six_se = self.projected_goals
        sag = []
        for i in (0, 1):
            p, y = self.shots[i], pmfs[i]
            s_mu = float(np.arange(len(p)) @ p.sum(axis=1))
            g_mu = float(np.arange(len(y)) @ y.sum(axis=1))
            q_mu = float(np.arange(q.shape[i]) @ q.sum(axis=1-i))
            y_mu = float(np.arange(g.shape[i]) @ g.sum(axis=1-i))
            c.require(abs(s_mu-q_mu) <= 1e-6, "NAMED_RESIDUAL_SOG_DO_NOT_SUM")
            if six_se is not None:
                c.require(abs(g_mu-goal_sample[i]) <= 1e-8 and abs(g_mu-y_mu) <= six_se[i]+1e-7,
                          "NAMED_RESIDUAL_GOALS_DO_NOT_SUM_IN_SCOPE")
            sag.append(dict(side=("HOME", "AWAY")[i], named_and_residual_sog=s_mu, team_sog=q_mu,
                            named_and_residual_goals=g_mu, analytical_team_goals=y_mu,
                            common_sample_team_goals=goal_sample[i], empirical_six_block_se=six_se[i] if six_se else None,
                            goal_mean_gap=g_mu-y_mu, representation="PARTITION_OF_EXPECTATIONS_ON_COMMON_LAW",
                            sum_of_modes_and_medians=False, volume_tail_mass_upper=tail))
        return sag

    def _player_event(self, i, player, metric, threshold):
        return dict(participant="PLAYER", side=("HOME", "AWAY")[i], player_id=player,
                    team=self.game["teams"][i], metric=metric, operator="GE", threshold=threshold)

    def _home_event(self, metric, threshold):
        return dict(participant="TEAM", side="HOME", team=self.game["teams"][0],
                    metric=metric, operator="GE", threshold=threshold)

    def joint_events(self):
        names = predictions.first_names(self.f)
        if any(j is None for j in names):
            return [dict(event_id=k, probability=None, status="NO_FORECAST_SUPPORT") for k in c.EVENTS]
        ph, pa = [keys[j] for keys, j in zip(self.keys, names, strict=True)]
        predicates = [
            [self._player_event(0, ph, "SOG", 3), self._home_event("GOALS", 2)],
            [self._player_event(0, ph, "SOG", 2), self._player_event(1, pa, "SOG", 2)],
            [self._player_event(0, ph, "GOALS", 1), self._player_event(1, pa, "GOALS", 1)],
            [self._player_event(0, ph, "GOALS", 1), self._home_event("GOALS_HOME_MINUS_AWAY", 0) | {"operator": "GT"}],
        ]
        ns = "R3.REGULAR_P1_P3.PREGAME_FIRST_NAMED.1"
        official = [
            [self.g, c.SCOPE, ns, c.EVENTS[0], [[0, "player", ph], [0, "team", self.game["teams"][0]]],
                [["SOG", ">=", 3], ["GOALS", ">=", 2]]],
            [self.g, c.SCOPE, ns, c.EVENTS[1], [[0, "player", ph], [1, "player", pa]], [["SOG", ">=", 2], ["SOG", ">=", 2]]],
            [self.g, c.EVENTS[2], [ph, pa], [1, 1]],
            [self.g, c.EVENTS[3], [ph], [1, "HOME_WIN_REG"]],
        ]
        entries = [dict(event_id=k, conditions=p, stat_scope=c.SCOPE, conjunction="ALL",
                        definition_source="R4_R6_REGISTERED" if i < 2 else "R7_REGISTERED",
                        definition_key=official[i], definition_sha256=digest(official[i]))
                   for i, (k, p) in enumerate(zip(c.EVENTS, predicates, strict=True))]
        estimates = [None] * 4
        if self.method != "A11":
            high = draw_events.hybrid(self.draw, B)[c.MODELS["DRAW" if self.coefficient else "ANCHOR"]]
            estimates[0] = bounded(high["probability"], high["error"]) | {"product": high["product"]}
            if self.two_shots is not None:
                estimates[1] = (dict(status="OK_APPROXIMATE", accuracy="R3_FROZEN_SHOT_EVENT",
                                     uncertainty="INHERITED_EMPIRICAL") | self.two_shots)
        if self.record:
            ix = c.r11.r7.METHODS.index(c.MODELS[self.method])
            vals = np.asarray([q["compound"][ix] for q in self.record["blocks"]])
            mean = vals.mean(axis=0)
            for i, product in enumerate((mean[2]*mean[3], mean[2]*mean[4])):
                radius = float(2.13145*vals[:, i].std(ddof=1)/np.sqrt(len(vals)))
                estimates[i+2] = dict(probability=float(mean[i]) if mean[i] else None, point_estimate=float(mean[i]),
                    status="OK_APPROXIMATE" if mean[i] else "NUMERICALLY_UNCERTAIN", product=float(product),
                    accuracy="R7_CONDITIONAL_PMF_COMMON_BLOCKS", scenarios=2*BUDGET,
                    interval_95_empirical=[max(0., float(mean[i])-radius),
                        min(1., float(mean[i])+max(radius, (3./(2*BUDGET) if not mean[i] else 0.)))])
        if any(x is None for x in estimates):
            _, g, sides, _ = self.base_draw
            h, a = (side.shots[:, j] for side, j in zip(sides, names, strict=True))
            hg, ag = (side.goals[:, j] > 0 for side, j in zip(sides, names, strict=True))
            for i, (x, y) in enumerate(((h >= 3, g[:, 0] >= 2), (h >= 2, a >= 2), (hg, ag), (hg, g[:, 0] > g[:, 1]))):
                if estimates[i] is None:
                    estimates[i] = event_estimate(x, y) | dict(accuracy="SCENARIO_ESTIMATE")
        for result, e in zip(entries, estimates, strict=True):
            product = e.pop("product", None)
            result.update(e, independent_marginal_product=dict(probability=product, status="DIAGNOSTIC_CONTROL"))
        return entries

    def reconciliation(self):
        direct = self.f.law.direct
        shot = self.team[0]
        return dict(team_source=dict(method="A11", law_version=c.LAWS["A11"], lambda_volume=0.85,
                    meaning="Геометрическое согласование двух источников командного объёма.",
                    reconciled_pair=pair(shot, self.team[2], self.team[2], self.team[3], "TEAM_SOG", (38, 38))),
            direct_personal_source=dict(method="DIRECT_V2", law_version=c.LAWS["DIRECT_V2"],
                gamma_conditional_sog=0. if self.method == "A11" else 1.,
                meaning="Вес условного закона распределения бросков при заданном командном объёме.",
                keys=direct["keys"], shots_classes=direct["classes"], support=["0", "1", "2", "3+"],
                geometric_tail_q=direct["q"], source_feature_sha256=direct["features"]),
            layers=[dict(layer="TEAM_VOLUME", weight=0.85), dict(layer="SHOTS_AND_CLOCK"),
                dict(layer="CONDITIONAL_GOALS"), dict(layer="CONDITIONAL_DRAW", b=self.coefficient),
                dict(layer="NAMED_GOAL_ALLOCATION", tau=150 if self.method == "PERSONAL" else None)],
            reconciled_players_route=f"/api/games/{self.g}/players",
            branch_masses=[.90, .095, .005], coordinate_sha256=self.game["coordinate"])

    def sample(self, size, stream, *, sampler="archived"):
        if sampler not in ("archived", "corrected") or (sampler == "corrected" and self.method != "PERSONAL"):
            raise c.ServingError("INVALID_ARGUMENT", 422, argument="sampler", method=self.method)
        accuracy = "SAMPLES_FROM_FROZEN_JOINT_LAW"
        if self.method == "A11" or (self.method == "ANCHOR" and self.f.fallback):
            n, _, sides, _ = a11_scenarios.mix(self.f.law, (), 0., size, stream)
            g = np.column_stack([s.goals.sum(axis=1) for s in sides])
            seed = a11_scenarios.c.SEED
            source = dict(sampler="A11", spawned_children=4)
        elif self.method == "ANCHOR":
            z = self.f.draw(size, stream)
            n, g, sides = z.volume, z.goal_volume, z.sides
            seed = anchor_contract.NUMERICAL["seed"]
            source = dict(sampler="ANCHOR", spawned_children=6)
        else:
            seed = draw_contract.SEED
            version = allocation_contract.DRAW_VERSION
            source = dict(sampler="SHARED_DRAW", spawned_children=2, block=0, shared_draw_version=version,
                          anchor_root_seed=anchor_contract.NUMERICAL["seed"])
            if sampler == "corrected":
                n, g, arrays = sample_personal(self.f, self.rate, size, stream, draw_law=self.draw)
                sides = [a11_scenarios.Side(**data) for data in arrays]
                source.update(sampler_version="PERSONAL_INDEPENDENT_NAMED_V1", named_seed=NAMED_SEED,
                              named_namespace=NAMED_NAMESPACE)
                accuracy = "SAMPLES_WITH_INDEPENDENT_NAMED_GOAL_ALLOCATION"
            else:
                result = Allocation(self.draw, self.rate, c.MODELS[self.method], c.LAWS[self.method], self.record).sample(size, stream)
                n, g, sides = result["volume"], result["team_goals"], result["sides"]
                if self.method == "PERSONAL":
                    source["sampler_version"] = "ARCHIVED_PERSONAL_REUSED_ALLOCATION_UNIFORMS"
                    accuracy = "ARCHIVED_PERSONAL_SCENARIO_REPLAY"
            anchor_stream, _ = draw_random.initialize(seed, version, self.g, stream, 0)
            source["anchor_stream_uint64"] = str(anchor_stream)
        for i, s in enumerate(sides):
            s.validate(n[:, i])
            c.require(np.array_equal(s.goals.sum(axis=1), g[:, i]), "SCENARIO_TEAM_GOALS_DO_NOT_SUM")
        source.update(seed_sequence="numpy.random.SeedSequence", game_id=self.g, stream=stream)
        return dict(scenarios=size, stream=stream, seed=seed, random_source=source, team_sog=n.tolist(),
                    team_goals=g.tolist(), coordinate_keys=[list(k) for k in self.keys],
                    sides=[{k: getattr(s, k).tolist() for k in ("shots", "goals", "time", "anonymous", "budget", "state")}
                        for s in sides], scope=c.SCOPE, accuracy=accuracy)
