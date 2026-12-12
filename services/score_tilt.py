from dataclasses import dataclass
from functools import partial
from math import isfinite

import numpy as np

from ice_engine.ratings import OUTCOMES

# Расчёт вероятностей исходов для вратарей и архивных прогнозов
RULE = "conditional-elo-outcome-tilt-v1"
MASS_TOL = 1e-8
ROUNDING = 64 * np.finfo(float).eps
MAX_FACTOR = 16.


def regions(home, away):
    return np.where(home > away, 0, np.where(home == away, 1, 2))


def score_regions(matrix):
    home, away = np.ogrid[:matrix.shape[0], :matrix.shape[1]]
    return regions(home, away)


def region_mass(matrix, area=None):
    area = score_regions(matrix) if area is None else area
    return np.bincount(area.ravel(), weights=matrix.ravel(), minlength=3)


def probabilities(matrix):
    return dict(zip(OUTCOMES, map(float, region_mass(matrix)), strict=True))


@dataclass(frozen=True)
class ScoreTilt:
    matrix: np.ndarray
    factors: tuple
    base: tuple
    requested_alpha: float
    alpha: float
    q_elo: float | None
    reason: str
    error: float

    def diagnostics(self):
        return {"rule": RULE, "requested_alpha": self.requested_alpha, "effective_alpha": self.alpha,
                "q_elo": self.q_elo, "reason": self.reason, "factors_hda": list(self.factors),
                "base_hda": list(self.base), "target_hda": list(map(float, region_mass(self.matrix))),
                "absolute_error_upper": self.error}


def conditional_elo(elo):
    if not isinstance(elo, dict):
        return None
    home, away = (elo.get(k) for k in ("home_win", "away_win"))
    if any(type(x) not in (int, float) or not isfinite(x) or not 0 < x < 1 for x in (home, away)):
        return None
    q = home / (home + away)
    return q if 0 < q < 1 else None


def _skipped_tilt(p, base, alpha, q_elo, error, reason):
    return ScoreTilt(p, (1., 1., 1.), base, alpha, 0., q_elo, reason, error)


def tilt_score(matrix, alpha, q_elo, *, error=0., unavailable=None):
    """Меняем вероятности побед команд. Вероятность ничьей
    и P(состояние | счёт) сохраняем."""
    score_matrix = np.asarray(matrix, dtype=float)
    if (score_matrix.ndim != 2 or not score_matrix.size or np.any(~np.isfinite(score_matrix)) or np.any(score_matrix < 0)
            or abs(float(score_matrix.sum()) - 1.) > MASS_TOL):
        raise ValueError("FULL_DRAW_SCORE_MATRIX_REQUIRED")
    if type(alpha) not in (int, float) or not 0 <= alpha <= 1 or not isfinite(error) or error < 0:
        raise ValueError("INVALID_ELO_WEIGHT_OR_ERROR")
    area = score_regions(score_matrix)
    home_mass, draw_mass, away_mass = base = tuple(map(float, region_mass(score_matrix, area)))
    valid = type(q_elo) in (float, int) and isfinite(q_elo) and 0 < q_elo < 1
    q_elo = float(q_elo) if valid else None

    skip = partial(_skipped_tilt, score_matrix, base, alpha, q_elo, error)

    if alpha == 0:
        return skip("POLICY_ALPHA_ZERO")
    if not valid or unavailable:
        return skip(unavailable or "ELO_UNAVAILABLE_OR_INVALID")
    error_bound = max(error, ROUNDING)
    if min(home_mass, away_mass, 1. - draw_mass) <= 8 * error_bound:
        return skip("NUMERICALLY_UNRELIABLE_OUTCOME_MASS")
    q = (1. - alpha) * home_mass / (home_mass + away_mass) + alpha * q_elo
    factors = ((1. - draw_mass) * q / home_mass, 1., (1. - draw_mass) * (1. - q) / away_mass)
    if min(factors) <= 0 or max(factors) > MAX_FACTOR or any(not isfinite(x) for x in factors):
        return skip("NUMERICALLY_UNRELIABLE_WEIGHTS")
    corrected = score_matrix * np.asarray(factors)[area]
    if abs(float(corrected.sum()) - 1.) > MASS_TOL or np.any((score_matrix > 0) != (corrected > 0)):
        return skip("NUMERICALLY_UNRELIABLE_SUPPORT")
    # Оцениваем границы коэффициентов победы при ошибке вероятности
    # не более u для каждой области
    q_error = (1. - alpha) * (3 * error_bound / (home_mass + away_mass - 2 * error_bound)) + ROUNDING
    target_error = error_bound + (1. - draw_mass + error_bound) * q_error + ROUNDING
    weight_error = max((target_error + factors[0] * error_bound) / (home_mass - error_bound),
                       (target_error + factors[2] * error_bound) / (away_mass - error_bound))
    return ScoreTilt(corrected, factors, base, alpha, alpha, q_elo, "APPLIED",
                     max(factors) * error + weight_error + ROUNDING)


# Восстанавливаем вероятность выбранного сочетания бросков и голов
