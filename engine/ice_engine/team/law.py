from dataclasses import dataclass
from functools import lru_cache
from math import ceil, isfinite, sqrt
from operator import index
import numpy as np
from scipy.special import gammaln, logsumexp, pdtr, pdtrc, xlogy
from .contract import EXACT, GOALS, GRID_TAIL, IND, MASS, MIX, SOG


def integers(values, length):
    try:
        counts = tuple(index(v) for v in values)
    except TypeError as error:
        raise ValueError("Expected integer count coordinates") from error
    if len(counts) != length or any(v < 0 for v in counts):
        raise ValueError("Wrong count dimension or negative count")
    return counts


def poisson_log(n, mean):
    return xlogy(n, mean) - mean - gammaln(np.asarray(n, dtype=float) + 1)


def bounded_grid(weights, rate, minimum_k):
    mean = float(weights @ rate)
    variance = mean+float(weights @ np.square(rate-mean))
    k = max(1, minimum_k, ceil(mean+12*sqrt(variance)))
    while float(weights @ (rate*pdtrc(k-1, rate))) > GRID_TAIL:
        k = ceil(k*1.2)+1
    return k, mean, variance


@lru_cache(maxsize=64)
def quadrature(a, d, degree):
    if not all(isfinite(s) and s >= 0 for s in (a, d)) or degree < 1:
        raise ValueError("Invalid Gaussian quadrature")
    u, w = np.polynomial.hermite.hermgauss(degree)
    u, w = np.sqrt(2) * u, w / np.sqrt(np.pi)
    ua, wa = (u * a, w) if a else (np.zeros(1), np.ones(1))
    ud, wd = (u * d, w) if d else (np.zeros(1), np.ones(1))
    weights = (wa[:, None] * wd).ravel()
    weights /= weights.sum()
    log_home = (ua[:, None] + ud).ravel()
    log_away = (ua[:, None] - ud).ravel()
    z = np.column_stack((log_home, log_away))
    factors = np.exp(z - logsumexp(z, b=weights[:, None], axis=0))
    weights.setflags(write=False)
    factors.setflags(write=False)
    return weights, factors


@dataclass(frozen=True)
class TeamLaw:
    weights: np.ndarray
    rates: np.ndarray
    pi: np.ndarray
    independent: bool = False

    def __post_init__(self):
        for name in ("weights", "rates", "pi"):
            value = np.array(getattr(self, name), dtype=float, copy=True)
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        w, r, p = self.weights, self.rates, self.pi
        if (w.ndim != 1 or not len(w) or r.shape != (len(w), 2) or p.shape != (2,)
                or not all(np.isfinite(x).all() for x in (w, r, p)) or np.any(w <= 0)
                or abs(w.sum()-1) > EXACT or np.any(r <= 0) or np.any((p < 0) | (p > 1))):
            raise ValueError("Invalid saved team parameters")

    @classmethod
    def from_means(cls, mu, pi, sigma=(0., 0.), degree=7, independent=False):
        w, f = quadrature(*sigma, degree)
        return cls(w, np.asarray(mu) * f, pi, independent)

    @property
    def mu(self):
        return self.weights @ self.rates

    def intensities(self, target):
        if target == SOG:
            return self.rates
        if target == GOALS:
            return self.rates * self.pi
        raise ValueError(f"Unsupported count {target}")

    def log_reduce(self, terms):
        logw = np.log(self.weights)
        if self.independent:
            return float(logsumexp(logw[:, None]+terms, axis=0).sum())
        return float(logsumexp(logw+terms.sum(axis=1)))

    def log_pT_N(self, n_h, n_a):
        return self.log_reduce(poisson_log(integers((n_h, n_a), 2), self.rates))

    def log_pT_G(self, g_h, g_a):
        return self.log_reduce(poisson_log(integers((g_h, g_a), 2), self.rates*self.pi))

    def log_joint(self, n_h, n_a, g_h, g_a):
        n, g = integers((n_h, n_a), 2), integers((g_h, g_a), 2)
        if any(b > a for a, b in zip(n, g)):
            return -np.inf
        return self.log_pT_N(*n) + self.log_G_given_N(*n, *g)

    def log_G_given_N(self, n_h, n_a, g_h, g_a):
        n = np.asarray(integers((n_h, n_a), 2), dtype=float)
        g = np.asarray(integers((g_h, g_a), 2), dtype=float)
        if np.any(g > n):
            return -np.inf
        return float(np.sum(gammaln(n+1)-gammaln(g+1)-gammaln(n-g+1)
                            + xlogy(g,self.pi)+xlogy(n-g,1-self.pi)))

    def sample(self, rng, size, return_components=False):
        indices = rng.choice(len(self.weights), size=(size, 2) if self.independent else size, p=self.weights)
        rates = self.rates[indices, np.arange(2)] if self.independent else self.rates[indices]
        shots = rng.poisson(rates)
        goals = rng.binomial(shots, self.pi)
        values = np.column_stack((shots, goals))
        return (values, indices) if return_components else values

    def marginal(self, target, side, minimum_k=0):
        side = {"HOME": 0, "AWAY": 1}.get(side, side)
        if side not in (0, 1):
            raise ValueError("Expected HOME or AWAY")
        w, rate = self.weights, self.intensities(target)[:, side]
        k, mu, variance = bounded_grid(w, rate, minimum_k)
        first, tail = float(w @ (rate*pdtrc(k-1, rate))), float(w @ pdtrc(k, rate))
        pm = np.zeros(k+1)
        small = rate <= 600
        weighted = w[small]*np.exp(-rate[small])
        factors = rate[small]
        pm[0] = weighted.sum()
        for j in range(1, k+1):
            weighted *= factors/j
            pm[j] = weighted.sum()
        if not small.all():
            idx = np.arange(k+1)
            pm += w[~small] @ np.exp(poisson_log(idx, rate[~small, None]))
        if abs(pm.sum()+tail-1.) > MASS or first > GRID_TAIL:
            raise ArithmeticError("Team marginal mass or first moment outside tolerance")
        return pm[:, None], np.array([tail]), np.array([first]), np.array([mu]), np.array([variance])

    def pmf_grid(self, target, caps=None):
        rates = self.intensities(target)
        if caps is None:
            caps = tuple(bounded_grid(self.weights, rates[:, i], 0)[0] for i in range(2))
        caps = integers(caps, 2)
        pm = [np.exp(poisson_log(np.arange(k+1), rates[:, [i]])) for i, k in enumerate(caps)]
        joint = np.outer(self.weights @ pm[0], self.weights @ pm[1]) if self.independent else (
            pm[0].T * self.weights) @ pm[1]
        retained = pdtr(np.array(caps), rates)
        missed = pdtrc(np.array(caps), rates)
        if self.independent:
            p, q = self.weights @ missed
            tail = p + (1-p)*q
        else:
            tail = float(self.weights @ (missed[:, 0] + retained[:, 0]*missed[:, 1]))
        survival = np.where(np.array(caps) == 0, 1., pdtrc(np.maximum(0, np.array(caps)-1), rates))
        first = self.weights @ (rates*survival)
        if abs(joint.sum()+tail-1) > MASS:
            raise ArithmeticError("Team grid normalization outside tolerance")
        return joint, dict(caps=caps, tail_mass=float(tail), marginal_tail_first_moment=first.tolist())

    def tail_diagnostics(self, target, caps=None):
        return self.pmf_grid(target, caps)[1]

    def covariance(self, target):
        x = self.intensities(target)
        centered = x - self.weights @ x
        return 0. if self.independent else float(self.weights @ np.prod(centered, axis=1))


def forecast_law(record, method, kernel=None):
    if method in (MIX, IND) and record["status"] != "B0_TEAM":
        if kernel:
            return TeamLaw(kernel["weights"], np.asarray(kernel["factors"])*record["mu"], record["pi"], method == IND)
        return TeamLaw.from_means(record["mu"], record["pi"], record["sigma"], record["degree"], method == IND)
    mu, pi = record["controls"].get(method, (record["mu"], record["pi"]))
    return TeamLaw.from_means(mu, pi)
