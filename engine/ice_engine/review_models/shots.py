from copy import copy
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.special import expit, logit
from ice_engine.core.files import read_json
from ice_engine.forecast.counts.coefficients import Role, product
from ice_engine.forecast.direct.model import Predictor
from ice_engine.forecast.direct.joint import ProductLaw
from ice_engine.forecast.runtime.engine import addressed
from ice_engine.forecast.runtime.registry import Sources

PREFIX = 60
TAIL = (0.1362670140366924, 0.40709867582930553)
TAIL_FIT_LAST = "2023-04-14"
SELECTION_LAST = "2024-04-18"
EVIDENCE = "models/training/direct/2026-11-29_a42dc6ed968248ba8fafdc6a4142653e/evidence"
MANIFESTS = {
    "direct_fit_manifest": "d0cfee8eac816d999865ae50763fd3dfe4f23d60775aa0768005eb06f8a5f9e7",
    "direct_forecast_manifest": "194045f784a7e649ce311c5975019f91cbc216cf7e56cdb698c6aeab8f064aff",
    "feature_manifest": "1ab57cd8510a0f254584d1797777ece08634a29f576d3b20955b32c81cf3d77d",
}


@lru_cache(maxsize=4)
def _sources(root):
    return Sources(root)


@lru_cache(maxsize=12)
def _manifest(path, identity):
    return read_json(path)


@lru_cache(maxsize=4)
def _classifier(path, identity):
    fit = addressed(path, "fit", 0)
    tree = fit["tree"]
    if fit["variant"] != "DIRECT_V2" or len(tree["trees"]) != 120:
        raise ValueError("Unexpected direct classifier")
    return Predictor(dict(tree, trees=tree["trees"][:PREFIX])), fit["training_season"], fit["max_day"]


@dataclass
class GeometricTails:
    p: np.ndarray
    q: np.ndarray

    def pmf(self, cap):
        values = np.arange(cap + 1)
        out = self.p[:, np.minimum(values, 3)].copy()
        out[:, 3:] *= self.q[:, None] * (1.-self.q[:, None])**(values[3:] - 3)
        return out.T


class PlayerProduct(ProductLaw):
    """Меняем множители игроков при прежних ограничениях состава.
    При фиксированной сумме сокращаются общий экспоненциальный
    множитель и множитель при нуле. Полиномы затронутых ролей
    пересчитываем и при расширении диапазона."""
    def __init__(self, base, classes, tail_q):
        self.base, self.pmf_model = base, GeometricTails(classes, tail_q)
        self.residual_means = base.residual_means
        self.geometry, self.cap, self.tilt = base.geometry, base.cap, base.tilt
        old = base.pmf_model
        if (classes.shape != old.p.shape or tail_q.shape != (len(classes),) or
                not np.all((tail_q > 0) & (tail_q < 1)) or not np.all(classes > 0) or
                not np.allclose(classes.sum(axis=1), 1., atol=2e-14, rtol=0)):
            raise ValueError("Invalid named shot factors")
        self.zero = base.zero.copy()
        self.zero[:len(classes)] = np.log(classes[:, 0])
        self.kernels = base.kernels.copy()
        levels = np.arange(self.cap + 1)
        # Корректируем множители в логарифмической шкале. Умножение
        # на архивный коэффициент сохраняет нулевую вероятность гола
        # для игроков, которые не могли забить
        delta = np.log(classes / old.p)[:, np.minimum(levels, 3)]
        delta -= np.log(classes[:, :1] / old.p[:, :1])
        if self.cap >= 3:
            delta[:, 3:] += (np.log(tail_q / old.q)[:, None] +
                             (np.log1p(-tail_q) - old.log_r)[:, None] * (levels[3:] - 3))
        self.kernels[:len(classes)] *= np.exp(delta)
        self.f, self.d, self.a, self.r = (
            Role(role.indices, self.kernels, role.step, role.mass.shape[0] - 1)
            for role in (base.f, base.d, base.a, base.r)
        )
        self.extra = np.asarray([product(a, self.r.mass[0]) for a in self.a.mass])
        self.cells = base.cells
        self.pairs = np.stack([product(self.f.mass[f], self.d.mass[d]) for f, d, _ in self.cells])
        self.pair = np.zeros_like(base.pair)
        for (_, _, permitted), weight in zip(self.cells, self.pairs, strict=True):
            self.pair[permitted] += weight
        self.mass = sum(product(a, b) for a, b in zip(self.pair, self.extra, strict=True))
        if not np.all(np.isfinite(self.mass)) or np.any(self.mass <= 0):
            raise ArithmeticError("Unresolved feasible shot coefficients")
        self.all_totals_proven = base.all_totals_proven

    def extended(self, n):
        return self if n <= self.cap else PlayerProduct(self.base.extended(n), self.pmf_model.p, self.pmf_model.q)


def issue(card):
    if card.game["date"] <= SELECTION_LAST:
        raise ValueError("PREFIX_SELECTED_AFTER_REQUESTED_GAME")
    sources = _sources(card.project)
    manifest = {
        name: _manifest(*sources.address(dict(file=f"{EVIDENCE}/{name}.json", sha256=sha)))
        for name, sha in MANIFESTS.items()
    }
    game = card.game
    season, day = game["season"], game["date"]
    key, month = f"{season}/DIRECT_V2", day[:7]
    fit = manifest["direct_fit_manifest"][key]
    features = manifest["feature_manifest"][str(season)][month]
    issued = manifest["direct_forecast_manifest"][key][month]
    if (issued["descriptor"]["trained"] != fit["sha256"] or
            issued["descriptor"]["features"] != features["sha256"] or
            issued["sha256"] != card.task["recipe"]["direct"]["sha256"]):
        raise ValueError("Pregame DIRECT source hash mismatch")
    classifier, training_season, fit_last = _classifier(*sources.address(fit))
    path, _ = sources.address(features)
    features_row = addressed(path, "features", card.g)
    if not features_row:
        raise ValueError("Missing prepared feature row")
    keys = [[s, player] for s, player, _ in features_row["features"]]
    direct = card.f.law.direct
    if (features_row["game_id"] != card.g or features_row["coordinate"] != game["coordinate"] or
            features_row["date"] != day or features_row["teams"] != game["teams"] or
            keys != direct["keys"] or len({tuple(k) for k in keys}) != len(keys) or
            training_season != season - 1 or max(TAIL_FIT_LAST, fit_last) >= day or
            max(features_row["cutoffs"].values()) > day):
        raise ValueError("Direct shot source coordinate or cutoff mismatch")
    classes = classifier.predict([values for _, _, values in features_row["features"]])
    tail_q = expit(-TAIL[0] - TAIL[1] * logit(classes[:, 3]))
    sides = np.array([side for side, _ in keys])
    law = copy(card.f.law)
    law._kernels = [PlayerProduct(base, classes[sides == i], tail_q[sides == i])
                    for i, base in enumerate(card.f.law.kernels())]
    law.direct = dict(direct, classes=classes.tolist(), tail_q=tail_q.tolist(), tree_rounds=PREFIX)
    forecast = copy(card.f)
    forecast.law = law
    forecast._shots = forecast._estimate = None
    source = dict(tree_rounds=PREFIX, tail_coefficients=list(TAIL), tail_fit_last=TAIL_FIT_LAST,
                  tree_fit_last=fit_last, prefix_selection_last=SELECTION_LAST,
                  fit_sha256=fit["sha256"], features_sha256=features["sha256"],
                  keys=keys, classes=classes.tolist(), tail_q=tail_q.tolist())
    return forecast, source
