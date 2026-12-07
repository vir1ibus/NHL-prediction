from dataclasses import dataclass
from math import comb
import numpy as np
from ice_engine.forecast.counts.volume import log_poisson
from ice_engine.team.parent import check
from ice_engine.forecast.allocation.counts import categorical


class RoleCompatibility:
    def __init__(self, original, required, quotas):
        self.required = required
        log_named = original.named
        log_a = original.slots[-1] if original.anonymous else 0.
        max_weight = max(float(log_named.max(initial=-np.inf)), float(log_a))
        self.weights = np.exp(log_named - max_weight)
        self.anonymous = original.anonymous
        anon = np.exp(log_a - max_weight)
        k = np.arange(quotas + 1)
        length = len(required)
        self.count = required.sum(axis=1)
        self.free = (~required) * self.weights
        self.prefix = np.zeros((len(self.weights) + 1, length, len(k)))
        self.prefix[0, :, 0] = 1.
        for i, z in enumerate(self.free.T):
            self.prefix[i + 1] = self.prefix[i]
            self.prefix[i + 1, :, 1:] += z[:, None] * self.prefix[i, :, :-1]
        w_req = np.prod(np.where(required, self.weights, 1.), axis=1)
        den = np.exp(original.prefix[-1, :quotas + 1] - max_weight * k)
        check(np.all(den > 0) and np.all(np.isfinite(den)), "T10R1_INVALID_ROSTER_COEFFICIENT")
        size = min(quotas, original.anonymous)
        aa = np.arange(size + 1)
        index = k[None, :, None] - self.count[:, None, None] - aa[None, None, :]
        coeff = np.asarray([comb(original.anonymous, int(a)) * anon ** a for a in aa])
        self.t = self.prefix[-1][np.arange(length)[:, None, None], np.maximum(index, 0)] * coeff
        self.t *= (index >= 0) * (w_req[:, None, None] / den[None, :, None])
        self.none = self.t[:, :, 0]
        self.some = self.t[:, :, 1:].sum(axis=2)
        self.all = self.none + self.some

    def sample_optional(self, quota, anon, rng):
        left = quota - anon - self.count
        keep = self.required.copy()
        idx = np.arange(len(keep))
        for i in range(len(self.weights) - 1, -1, -1):
            where = (left > 0) & ~keep[:, i]
            if not np.any(where):
                continue
            r = idx[where]
            den = self.prefix[i + 1, r, left[r]]
            select = self.free[r, i] * self.prefix[i, r, left[r] - 1] / den
            use = r[rng.random(len(r)) < np.clip(select, 0., 1.)]
            keep[use, i] = True
            left[use] -= 1
        check(np.all(left == 0), "T10R1_INCOMPLETE_REVERSE_ROSTER")
        return keep


def compatible(side, s):
    x = np.asarray(s)
    named = x[:, :side.named_count] > 0
    supported = np.zeros(side.named_count, dtype=bool)
    subsets = []
    for j, r in enumerate(side.roles):
        supported[r.indices] = True
        subsets.append(RoleCompatibility(r, named[:, r.indices], int(side.quotas[:, j].max())))
    check(not np.any(named[:, ~supported]) and not np.any(x[:, -3:][:, side.rare_shots == 0.] > 0),
          "T10R1_REVERSE_ROSTER_FORBIDDEN_COORDINATE")
    first, second = subsets
    hf, hd = side.quotas.T
    require_anon = x[:, -4] > 0
    r0 = first.all[:, hf] * second.all[:, hd]
    r1 = first.some[:, hf] * second.all[:, hd] + first.none[:, hf] * second.some[:, hd]
    mass = np.where(require_anon[:, None], r1, r0)
    n = x.sum(axis=1)
    p = log_poisson(side.s, n[:, None])
    state = np.exp(p - p.max(axis=1, keepdims=True)) * side.weights * mass
    check(np.all(state.sum(axis=1) > 0.), "T10R1_L_UNDEFINED_ON_F")
    return state, subsets, require_anon


@dataclass
class Draw:
    shots: np.ndarray
    goals: np.ndarray
    seconds: np.ndarray
    anonymous_seconds: tuple
    active: np.ndarray
    budgets: np.ndarray
    state: np.ndarray
    compatible_mass: np.ndarray


def sample(side, shots, rng, *, compatibility=None):
    x = np.asarray(shots, dtype=np.int32)
    state, (F, D), required_anon = (compatibility or compatible)(side, x)
    k = categorical(state, rng)
    qty = side.quotas[k]
    f, d = qty.T
    row = np.arange(len(x))
    a = F.t[row, f].copy()
    a[:, 0] *= np.where(required_anon, D.some[row, d], D.all[row, d])
    a[:, 1:] *= D.all[row, d, None]
    nf = categorical(a, rng)
    aa = D.t[row, d].copy()
    aa[:, 0] *= ~(required_anon & (nf == 0))
    nd = categorical(aa, rng)
    active = np.zeros((len(x), side.named_count), dtype=bool)
    anon = []
    for i, (r, take, law) in enumerate(zip(side.roles, (nf, nd), (F, D), strict=True)):
        active[:, r.indices] = law.sample_optional(qty[:, i], take, rng)
        order = np.argsort(np.argsort(rng.random((len(x), r.anonymous)), axis=1), axis=1)
        anon.append(order < take[:, None])
    occupied = np.column_stack([active, *anon])
    capacity = qty.sum(axis=1)
    budget = side.budget[k]
    length, remainder = np.divmod(budget, np.maximum(capacity, 1))
    order = np.argsort(np.argsort(np.where(occupied, rng.random(occupied.shape), 2.), axis=1), axis=1)
    T = occupied * length[:, None] + (order < remainder[:, None])
    named_T = T[:, :side.named_count]
    free_T = np.split(T[:, side.named_count:], [side.roles[0].anonymous], axis=1)
    pconversion = np.asarray([side.pi[v[2]] for v in side.named])
    goal = np.zeros_like(x)
    goal[:, :side.named_count] = rng.binomial(x[:, :side.named_count], pconversion)
    goal[:, -3:] = rng.binomial(x[:, -3:], side.rare_pi)
    anonymous_shot_rates = side.shots[k] * np.column_stack((nf, nd))
    other_rate = anonymous_shot_rates.sum(axis=1)
    other_goal = anonymous_shot_rates @ side.pi
    conversion = np.divide(other_goal, other_rate, out=np.zeros_like(other_goal), where=other_rate > 0)
    # Если интенсивность бросков p0 для неизвестного игрока равна нулю,
    # по ней нельзя оценить вероятность реализации
    check(not np.any(required_anon & (other_rate <= 0)), "T10R1_L_GOAL_CONVERSION_UNDEFINED")
    goal[:, -4] = rng.binomial(x[:, -4], np.clip(conversion, 0., 1.))
    check(np.all(T.sum(axis=1) == budget) and np.all((T[occupied] > 0) & (T[occupied] <= 3600))
          and np.all(occupied.sum(axis=1) == capacity) and np.all(capacity <= 18)
          and np.all(goal <= x) and not np.any((x[:, :side.named_count] > 0) & ~active)
          and not np.any(required_anon & (nf + nd == 0)), "T10R1_REVERSE_ROSTER_CONSERVATION")
    return Draw(x, goal, named_T, tuple(free_T), active, budget, k, state.sum(axis=1))
