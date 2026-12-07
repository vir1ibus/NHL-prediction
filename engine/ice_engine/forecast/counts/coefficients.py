from math import isfinite
import numpy as np
from scipy.special import gammaln, xlogy
from ice_engine.forecast.allocation.counts import categorical
from ice_engine.forecast.allocation.geometry import ANON, DEFENCE, FORBIDDEN, FORWARDS, FREE
from ice_engine.source_archive import api


def product(a, b):
    return np.convolve(a, b)[:len(a)]


def backward(adjoint, coefficients):
    return np.correlate(adjoint, coefficients, "full")[len(coefficients) - 1:]


class Role:
    """Количество занятых мест и бросков для позиций одного типа."""

    def __init__(self, indices, kernels, occupancy, seats):
        self.indices = indices
        self.kernels = kernels[indices]
        self.step = int(occupancy)
        length = kernels.shape[1]
        self.prefix = np.zeros((len(indices) + 1, seats + 1, length))
        self.prefix[0, 0, 0] = 1.
        for i, kernel in enumerate(self.kernels):
            self.prefix[i + 1] = self.prefix[i]
            positive = kernel.copy()
            positive[0] = 0.
            if np.any(positive):
                for used in range(min(seats + 1 - self.step, i + 1) if self.step else 1):
                    self.prefix[i + 1, used + self.step] += product(self.prefix[i, used], positive)

    @property
    def mass(self):
        return self.prefix[-1]

    def marginals(self, adjoint, dest):
        for i in range(len(self.indices) - 1, -1, -1):
            prefix = self.prefix[i]
            kernel = self.kernels[i]
            out = dest[:, self.indices[i]]
            out[0] = np.sum(prefix * adjoint)
            if not np.any(kernel[1:]):
                continue
            positive = kernel.copy()
            positive[0] = 0.
            previous = adjoint.copy()
            for used in range(min(len(prefix) - self.step, i + 1) if self.step else 1):
                future = adjoint[used + self.step]
                out[1:] += kernel[1:] * backward(future, prefix[used])[1:]
                previous[used] += backward(future, positive)
            adjoint = previous

    def sample(self, totals, used, rng, result):
        remaining, occupied = totals.copy(), used.copy()
        values = np.arange(int(totals.max(initial=0)) + 1)
        for i in range(len(self.indices) - 1, -1, -1):
            kernel = self.kernels[i]
            if not np.any(kernel[1:]):
                continue
            left = remaining[:, None] - values
            prev = occupied[:, None] - self.step
            w = self.prefix[i, np.maximum(prev, 0), np.maximum(left, 0)] * kernel[values]
            w *= (left >= 0) & (prev >= 0)
            w[:, 0] = self.prefix[i, occupied, remaining]
            k = categorical(w, rng)
            result[:, self.indices[i]] = k
            remaining -= k
            occupied -= self.step * (k > 0)
        if np.any(remaining) or np.any(occupied):
            raise ArithmeticError("SHOT_COUNTS_COUNT_BACKWARD_CONSERVATION")


class Powered:
    def __init__(self, shares, geometry, nu, cap):
        self.shares = np.asarray(shares, dtype=float)
        self.geometry, self.nu, self.cap = geometry, float(nu), int(cap)
        if (self.shares.shape != (len(geometry.keys),) or not isfinite(nu) or nu <= 0 or cap < 0
                or not np.all(self.shares >= 0) or abs(self.shares.sum() - 1.) > 1e-13):
            raise ValueError("SHOT_COUNTS_INVALID_COUNT_PARAMETERS")
        codes = np.asarray(geometry.codes)
        self.scale = max(16., .62 * cap)
        k = np.arange(cap + 1)
        kernels = np.exp(nu * (xlogy(k, self.scale * self.shares[:, None]) - gammaln(k + 1)))
        kernels[codes == FORBIDDEN, 1:] = 0.
        sizes = geometry.allowed.shape
        self.f = Role(np.flatnonzero(codes == FORWARDS), kernels, True, sizes[0] - 1)
        self.d = Role(np.flatnonzero(codes == DEFENCE), kernels, True, sizes[1] - 1)
        self.a = Role(np.flatnonzero(codes == ANON), kernels, True, 1)
        self.r = Role(np.flatnonzero((codes == FREE) | (codes == FORBIDDEN)), kernels, False, 0)
        cells, pairs = [], []
        self.extra = np.array([product(a, self.r.mass[0]) for a in self.a.mass])
        self.pair = np.zeros((2, cap + 1))
        for f, d in np.argwhere(geometry.allowed.any(axis=2)):
            a = self.f.mass[f]
            b = self.d.mass[d]
            if np.any(a) and np.any(b):
                c = product(a, b)
                if np.any(c):
                    permitted = geometry.allowed[f, d]
                    self.pair[permitted] += c
                    cells.append((f, d, permitted))
                    pairs.append(c)
        self.cells = cells
        self.pairs = np.asarray(pairs)
        self.mass = sum(product(a, b) for a, b in zip(self.pair, self.extra, strict=True))
        if self.mass[0] != 1. or not np.all(np.isfinite(self.mass)):
            raise ArithmeticError("SHOT_COUNTS_COUNT_COEFFICIENT_SCALE")

    def extended(self, n):
        return self if n <= self.cap else Powered(self.shares, self.geometry, self.nu, n)

    def log_normalizer(self, n):
        """Логарифм суммы мультиномиальных вероятностей,
        возведённых в степень nu. Вероятности безусловные."""
        n, = api.counts((n,), 1)
        obj = self.extended(n)
        mass = obj.mass[n]
        if mass <= 0.:
            return -np.inf
        return float(np.log(mass) + self.nu * (gammaln(n + 1.) - n * np.log(obj.scale)))

    def conditional(self, vector, n):
        try:
            n, = api.counts((n,), 1)
            v = api.counts(vector, len(self.shares))
        except api.InvalidArgument as err:
            return api.result("INVALID_ARGUMENT", reason=str(err))
        if sum(v) != n:
            return api.result("INVALID_ARGUMENT", reason="Count sum disagrees with volume")
        z = self.log_normalizer(n)
        if not isfinite(z):
            return api.result("UNDEFINED_CONDITIONAL", reason="No feasible positive coefficient")
        if not self.geometry.permits(v, n):
            return api.result("ZERO_PROBABILITY", -np.inf, "Infeasible positive authors")
        raw = self.nu * (gammaln(n + 1.) + np.sum(xlogy(v, self.shares) - gammaln(np.asarray(v) + 1.)))
        return api.log_result(lambda: float(raw - z))

    def marginals(self, q):
        q = np.asarray(q, dtype=float)
        good = self.mass > 0
        if q.shape != self.mass.shape or not np.all(q >= 0) or abs(q.sum() - 1.) > 1e-10:
            raise ValueError("SHOT_COUNTS_BAD_VOLUME_MARGINAL")
        if np.any(q[~good]):
            raise ArithmeticError("SHOT_COUNTS_UNDEFINED_CONDITIONAL_VOLUME")
        w = np.divide(q, self.mass, out=np.zeros_like(q), where=good)
        if not np.all(np.isfinite(w)):
            raise ArithmeticError("SHOT_COUNTS_NUMERICAL_ERROR_COEFFICIENTS")
        fa, da = np.zeros_like(self.f.mass), np.zeros_like(self.d.mass)
        aa, ra = np.zeros_like(self.a.mass), np.zeros_like(self.r.mass)
        pd = np.array([backward(w, e) for e in self.extra])
        for f, d, allowed in self.cells:
            adj = pd[allowed].sum(axis=0)
            fa[f] += backward(adj, self.d.mass[d])
            da[d] += backward(adj, self.f.mass[f])
        for a in range(2):
            adj = backward(w, self.pair[a])
            aa[a] = backward(adj, self.r.mass[0])
            ra[0] += backward(adj, self.a.mass[a])
        p = np.zeros((len(q), len(self.geometry.keys)))
        for role, adj in zip((self.f, self.d, self.a, self.r), (fa, da, aa, ra), strict=True):
            role.marginals(adj, p)
        counts = np.arange(len(q))
        means = counts @ p
        error = max(float(np.max(np.abs(p.sum(axis=0) - 1.))), abs(float(means.sum() - q @ counts)))
        if error > 1e-8 or not np.all(np.isfinite(p)) or np.any(p < 0.):
            raise ArithmeticError(f"SHOT_COUNTS_COUNT_MARGINAL_CONSERVATION {error}")
        return p, means, error

    def sample(self, totals, rng):
        n = np.array(totals, dtype=int)
        if n.ndim != 1 or np.any(n < 0):
            raise ValueError("SHOT_COUNTS_BAD_SAMPLE_VOLUME")
        result = np.zeros((len(n), len(self.geometry.keys)), dtype=np.int32)
        if not len(n):
            return result
        cap = int(n.max())
        if cap > self.cap:
            return self.extended(cap).sample(n, rng)
        ix = np.arange(cap + 1)
        cells = [(a, i, f, d) for i, (f, d, allowed) in enumerate(self.cells) for a in range(2) if allowed[a]]
        for begin in range(0, len(n), 256):
            end = min(begin + 256, len(n))
            sub = n[begin:end]
            rest = sub[:, None] - ix
            pos = np.maximum(rest, 0)
            mass = np.column_stack([
                (self.pairs[j, ix] * self.extra[a, pos] * (rest >= 0)).sum(axis=1)
                for a, j, _, _ in cells
            ])
            a, j, f, d = np.asarray(cells)[categorical(mass, rng)].T
            nd = categorical(self.pairs[j[:, None], ix] * self.extra[a[:, None], pos] * (rest >= 0), rng)
            nr = sub - nd
            diff = nd[:, None] - ix
            nf = categorical(self.f.mass[f[:, None], ix] *
                             self.d.mass[d[:, None], np.maximum(diff, 0)] * (diff >= 0), rng)
            diff = nr[:, None] - ix
            na = categorical(self.a.mass[a[:, None], ix] *
                             self.r.mass[0, np.maximum(diff, 0)] * (diff >= 0), rng)
            for role, count, used in ((self.f, nf, f), (self.d, nd - nf, d),
                                     (self.a, na, a), (self.r, nr - na, np.zeros_like(a))):
                role.sample(count, used, rng, result[begin:end])
        return result
