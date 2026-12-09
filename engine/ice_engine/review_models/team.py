import numpy as np
from ice_engine.forecast.versions import GoalMixture as mixture
from ice_engine.forecast.score import scenarios
from ice_engine.forecast.score.team import Team, prefix
from ice_engine.forecast.versions import PlayerGoals as allocation
from ice_engine.forecast.personal.forecast import roster_inputs
from ice_engine.forecast.personal.law import allocate_retaining_residual


class SamplingBudget(Exception):
    """Превышен лимит вычислений для выборки с отбраковкой."""


def score_ratio_point(r4, target_grid, target_error, n, g, original=None):
    if any(y > x for x, y in zip(n, g, strict=True)):
        return dict(status="STRUCTURAL_ZERO", probability=0., nll=None)
    if any(x >= cap for x, cap in zip(n, r4.q.shape, strict=True)):
        return dict(status="NUMERICALLY_UNCERTAIN", reason="OUTSIDE_INTEGRATED_SHOT_GRID")
    old = r4.joint(n, g) if original is None else original
    if old["status"] != "OK":
        return dict(status=old["status"], reason=old.get("reason", "R4_POINT_UNRESOLVED"))
    target, base = float(target_grid[g]), float(r4.goals[g])
    if target <= target_error or base <= r4.mass_error:
        return dict(status="NUMERICALLY_UNCERTAIN", reason="UNRESOLVED_SCORE_MASS")
    value = float(old["log_probability"] + np.log(target) - np.log(base))
    error = float(old["numerical_error"] - np.log1p(-target_error / target) - np.log1p(-r4.mass_error / base))
    if error > mixture.NUMERICAL["full_joint_nll_abs"]:
        return dict(status="NUMERICALLY_UNCERTAIN", reason="COMBINED_LOG_PROBABILITY_ERROR",
                    probability=None, nll=None, nll_estimate=-value, nll_absolute_error=error,
                    nll_interval=[max(0., -value - error), -value + error])
    return dict(status="OK", probability=float(np.exp(value)), log_probability=value, nll=-value,
                nll_absolute_error=error, accuracy="FINITE_GRID_SCORE_RATIO_AND_R4_CONTRACTION")


class ScoreConditional:
    def __init__(self, card, forecast=None):
        self.r4 = r4 = Team(forecast if forecast is not None else card.f)
        self.goals = np.asarray(card.team[1])
        self.goal_error = card.team[4]
        if self.goals.shape != r4.goals.shape or np.any((self.goals > 0) & (r4.goals <= 0)):
            raise ArithmeticError("The replacement score law is outside the R4 score support")
        self.weight = np.divide(self.goals, r4.goals, out=np.zeros_like(self.goals), where=r4.goals > 0)
        # Для каждого скрытого состояния суммируем по голам, сохраняя N
        home, away = r4.old.finite
        original = np.zeros_like(r4.q)
        for w, h, a in zip(r4.old.weights, home, away, strict=True):
            original += w * (h @ self.weight @ a.T)
        original *= card.f.law.a.ratio[1]
        feasible = r4.q / r4.z * prefix(r4.p0 * self.weight)
        self.shots = (1 - r4.alpha) * original + r4.alpha * feasible
        self.max_weight = float(self.weight.max())
        if (not np.isfinite(self.shots).all() or np.any(self.shots < 0) or
                abs(self.shots.sum() - self.goals.sum()) > 1e-9):
            raise ArithmeticError("Reweighted team marginals do not close")

    def point(self, n, g):
        return score_ratio_point(self.r4, self.goals, self.goal_error, n, g)

    def sample(self, card, size, stream):
        # Принимаем сценарий R4 с вероятностью, пропорциональной отношению
        # P_PERSONAL(G)/P_R4(G). Это сохраняет P_R4(N, roster, clock, X
        # G)
        rng = np.random.default_rng(np.random.SeedSequence([20261202, card.g, stream]))
        options, _, _ = roster_inputs(card.f, card.rate)
        index = allocation.METHODS.index(allocation.PERSONAL)
        records = []
        remaining = size
        budget = max(256, 32 * size)
        used = 0
        while remaining:
            available = budget - used
            if available <= 0 or remaining * self.max_weight > 2 * available:
                raise SamplingBudget(used, budget)
            count = min(available, 512, max(8, int(np.ceil(remaining * self.max_weight))))
            used += count
            proposal_stream = int(rng.integers(2**63))
            draw, _, _, _ = scenarios.full_scenarios(self.r4, count, proposal_stream)
            n, g = draw.volume, draw.goal_volume
            # В архиве счёт рассчитан на конечной сетке N. Вероятность за её
            # пределами показываем отдельно, чтобы крайние значения
            # не попали в последнюю обычную ячейку
            inside = (n < self.shots.shape).all(axis=1) & (g < self.goals.shape).all(axis=1)
            candidates = np.flatnonzero(inside)
            gh, ga = g[candidates].T
            chosen = candidates[rng.random(len(candidates))*self.max_weight < self.weight[gh, ga]][:remaining]
            if not len(chosen):
                continue
            sides = []
            for i, side in enumerate(draw.sides):
                values = {k: getattr(side, k)[chosen] for k in ("shots", "goals", "time", "anonymous", "budget", "state")}
                values["goals"] = allocate_retaining_residual(
                    values["shots"], draw.conversion[i][chosen], values["goals"], options[i][index],
                    rng.random(values["shots"].shape))
                sides.append(values)
            records.append((n[chosen], g[chosen], sides))
            remaining -= len(chosen)
        n, g, sides = zip(*records, strict=True)
        sides = [{k: np.concatenate([batch[i][k] for batch in sides]) for k in sides[0][i]} for i in (0, 1)]
        return np.concatenate(n), np.concatenate(g), sides
