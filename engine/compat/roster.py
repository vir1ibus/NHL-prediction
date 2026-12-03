from math import comb

import numpy as np
from numba import njit

from ice_engine.forecast.runtime import roster_prior as candidate
from ice_engine.forecast.allocation import roster
from ice_engine.team.parent import check


@njit(cache=True)
def cpu_tables(free, normalizers, required_count, anonymous_terms):
    rows = len(free)
    quotas = normalizers.shape[1]
    prefix = candidate.prefix_table(free, quotas - 1)
    table = np.empty((rows, quotas, len(anonymous_terms)))
    for row in range(rows):
        for quota in range(quotas):
            for anonymous, weight in enumerate(anonymous_terms):
                index = quota - required_count[row] - anonymous
                term = prefix[-1, row, max(index, 0)] * weight
                table[row, quota, anonymous] = term * ((index >= 0) * normalizers[row, quota])
    return prefix, table


class CpuRole(roster.RoleCompatibility):
    def __init__(self, original, required, quota):
        self.required = required
        self.anonymous = original.anonymous
        log_named = original.named
        log_anonymous = original.slots[-1] if self.anonymous else 0.
        scale = max(float(log_named.max(initial=-np.inf)), float(log_anonymous))
        self.weights = np.exp(log_named - scale)
        self.count = required.sum(axis=1)
        self.free = (~required) * self.weights
        required_weight = np.prod(np.where(required, self.weights, 1.), axis=1)
        denominator = np.exp(original.prefix[-1, :quota + 1] - scale * np.arange(quota + 1))
        check(np.all(denominator > 0) and np.all(np.isfinite(denominator)),
              "T10R1_INVALID_ROSTER_COEFFICIENT")
        anonymous_weight = np.exp(log_anonymous - scale)
        terms = np.asarray([comb(self.anonymous, int(a)) * anonymous_weight ** a
                            for a in np.arange(min(quota, self.anonymous) + 1)])
        normalizers = required_weight[:, None] / denominator[None, :]
        self.prefix, self.t = cpu_tables(self.free, normalizers, self.count, terms)
        self.none = self.t[:, :, 0]
        self.some = self.t[:, :, 1:].sum(axis=2)
        self.all = self.none + self.some


# Отдельный кэш вероятностей состава для каждого матча
def cpu_compatibility():
    return candidate.GamePrior(reduce_buffers=True, role_type=CpuRole).compatible
