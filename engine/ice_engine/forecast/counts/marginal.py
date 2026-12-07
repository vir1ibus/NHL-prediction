import numpy as np
from ice_engine.individual.lineup import Side as ReserveSide
from ice_engine.team.parent import check
from ice_engine.forecast.counts import volume as c
from ice_engine.forecast.counts.volume import poisson_matrix, source_parts


def shift_columns(r, cap):
    """Для каждого y берём r(y+u), за пределами D подставляем ноль."""
    size, methods = r.shape
    padded = np.pad(r, ((0, cap), (0, 0)))
    return np.column_stack([padded[y:y + size] for y in range(cap + 1)])


def poisson_recurrence(rates, cap):
    if rates.max(initial=0.) > 600:
        return poisson_matrix(rates, cap)
    rows = np.empty((cap + 1, len(rates)))
    rows[0] = np.exp(-rates)
    for n in range(1, cap + 1):
        rows[n] = rows[n - 1] * rates / n
    return rows.T


def contract_counts(x, total, r, cap):
    """Умножаем Pois(y;x) на скорректированную вероятность
    оставшегося числа событий."""
    slack = np.maximum(0., total - x)
    mix = poisson_recurrence(slack, len(r) - 1) @ shift_columns(r, cap)
    return poisson_recurrence(x, cap)[:, :, None] * mix.reshape(len(x), cap + 1, r.shape[1])


def named_counts(side, ps, r, cap, which, npeople):
    width = r.shape[1]
    pm = np.zeros((cap + 1, npeople, width))
    eff = side.weights[:, None] * (ps @ r)
    influence = side.weights[:, None] * ((ps * np.arange(len(r))) @ r)
    influence = np.divide(influence, side.s[:, None], out=np.zeros_like(influence), where=side.s[:, None] > 0)
    rates = side.shots if which == c.SOG else side.goals
    if isinstance(side, ReserveSide):
        means = np.zeros((npeople, width))
        for i, role in enumerate(side.roles):
            ix = role.indices
            probs = contract_counts(rates[:, i], side.s, r, cap) * side.weights[:, None, None]
            inc = side.inclusion[:, ix]
            pm[:, ix, :] = np.einsum("kym,kj->yjm", probs, inc, optimize=True)
            pm[0, ix] += (1. - inc).T @ eff
            means[ix] = inc.T @ (rates[:, i, None] * influence)
    else:
        rates = rates[:, :npeople]
        means = rates.T @ influence
        # При заданном составе матрицы разрежены.
        # При нулевой интенсивности возможен только ноль
        coord, state = np.nonzero(rates.T)
        if len(state):
            active = contract_counts(rates[state, coord], side.s[state], r, cap)
            active *= side.weights[state, None, None]
            occupied, starts = np.unique(coord, return_index=True)
            pm[:, occupied] = np.add.reduceat(active, starts, axis=0).transpose(1, 0, 2)
        pm[0] += (rates == 0).T @ eff
    return pm, means


def state_goal_joint(side, nk, gk):
    """Для выбранной ветви и команды строки задают броски S,
    столбцы — голы G."""
    pg = poisson_matrix(side.g, gk)
    misses = poisson_matrix(np.maximum(0., side.s - side.g), nk)
    table = ((pg * side.weights[:, None]).T @ misses)
    out = np.zeros((nk + 1, gk + 1))
    for g in range(gk + 1):
        if g <= nk:
            out[g:, g] = table[g, :nk + 1 - g]
    return out


def named_max(parts, which):
    rates = "shots" if which == c.SOG else "goals"
    arrays = [getattr(s, rates) if isinstance(s, ReserveSide) else getattr(s, rates)[:, :-4]
              for _, sides in parts for s in sides]
    return max(float(a.max(initial=0.)) for a in arrays)


def source_goal_max(parts):
    return max(float(s.g.max(initial=0)) for _, sides in parts for s in sides)


def small_cap(mu, max_cap):
    return min(max_cap, max(7, int(np.ceil(mu + 7 * np.sqrt(mu + 1)))))


class Projections:
    def __init__(self, p0, g, methods):
        self.p0 = p0
        self.g = g
        self.methods = methods
        self.parts = source_parts(p0)
        # Для одинаковых распределений используем одну проекцию,
        # в том числе на границах
        self.stamps = list(dict.fromkeys((f if 0 < w < 1 else "geo", w) for f, w in methods.values()))
        self.index = {m:self.stamps.index((f if 0 < w < 1 else "geo", w)) for m, (f, w) in methods.items()}
        self.q = np.stack([g.distribution(f, w) for f, w in self.stamps])
        check(np.all(self.q[:, g.a == 0] == 0), "T9_FULL_PROJECTION_INCOMPATIBLE_SUPPORT")
        self.ratio = np.divide(self.q, g.a, out=np.zeros_like(self.q), where=g.a > 0)
        check(np.all(np.isfinite(self.ratio)), "T9_UNSTABLE_PROJECTION_RATIO")
        self.state = []
        for mass, sides in self.parts:
            pm = [poisson_matrix(s.s, k) for s, k in zip(sides, g.caps, strict=True)]
            team = [s.weights @ p for s, p in zip(sides, pm, strict=True)]
            r = [mass * (self.ratio @ team[1]).T, mass * (team[0] @ self.ratio).T]
            self.state.append(tuple(zip(sides, pm, r, strict=True)))
        self.tail = 0.
        self.ambiguous_modes = 0

    def personals(self, target):
        sizes = [len(x) - 4 for x in self.p0.keys]
        cap = small_cap(named_max(self.parts, target), max(self.g.caps))
        while True:
            out = []
            for i, size in enumerate(sizes):
                pm, means = (sum(v) for v in zip(*(named_counts(*sides[i], cap, target, size) for sides in self.state), strict=True))
                tail = np.maximum(0., means - np.einsum("k,kjm->jm", np.arange(cap + 1), pm))
                error = float(tail.max(initial=0.))
                out.append((pm, means, error))
            if all(v[2] <= c.MARGINAL_TOL for v in out) or cap >= max(self.g.caps):
                check(max(v[2] for v in out) <= 1e-7, "T9_PERSONAL_MOMENT_TAIL_UNRESOLVED")
                self.tail = max(self.tail, *(v[2] for v in out))
                return out
            cap = min(max(self.g.caps), cap + 8)

    def team_goals(self):
        """Для голов с учётом бросков берём ту же ветвь
        и то же прореживание, что и в p0."""
        cap = small_cap(source_goal_max(self.parts), max(self.g.caps))
        while True:
            projected = np.zeros((len(self.stamps), cap + 1, cap + 1))
            for mass, sides in self.parts:
                h, a = (state_goal_joint(side, n, cap) for side, n in zip(sides, self.g.caps, strict=True))
                projected += mass * (h.T @ self.ratio @ a)
            # Первый момент суммы за сеткой ограничиваем сверху произведением
            # пропущенной вероятности на наибольшее сохранённое N_home + N_away
            err = float(np.maximum(0., 1. - projected.sum(axis=(1, 2))).max()) * sum(self.g.caps)
            if err <= c.MARGINAL_TOL or cap >= max(self.g.caps):
                check(err <= 1e-7, "T9_TEAM_GOAL_MOMENT_TAIL_UNRESOLVED")
                self.tail = max(self.tail, err)
                return projected
            cap = min(max(self.g.caps), cap + 8)

    def latents(self):
        return [[side.weights[:, None] * (ps @ r) for side, ps, r in s] for s in self.state]

    def time(self, i, original, facts, cap=3600):
        distributions = self.latents()
        width = len(self.stamps)
        shots_budget = np.zeros((len(self.parts), width))
        fixed = self.state[0][i][0]
        check(len(original.fixed) == len(fixed.weights)
              and np.array_equal(original.handles, fixed.handles), "T9_TIME_STATE_ORIENTATION_CHANGED")
        old = distributions[0][i]
        reserve_states = [row[i][0] for row in self.state[1:]]
        q = [s.quotas.sum(axis=1) for s in reserve_states]
        lengths = [np.divmod(s.budget, np.maximum(1, n)) for s, n in zip(reserve_states, q)]
        budgets = [original.budgets, *(s.budget for s in reserve_states)]
        for k, b in enumerate(budgets):
            shots_budget[k] = b @ distributions[k][i]
        results, keys = [], []
        pcount = len(facts)
        for j in range(pcount):
            fact = facts[j]
            if fact[3] is None or not np.any(original.fixed[:, j] > 0):
                continue
            support = reserve_states[0].time_atoms(j)
            if not np.any((support[0] > 0) & (support[1] > 0)):
                continue
            possible = np.zeros((cap + 1, width))
            np.add.at(possible, original.fixed[:, j], old)
            for k, (s, n, (base, remainder)) in enumerate(zip(reserve_states, q, lengths, strict=True), start=1):
                active = distributions[k][i] * s.inclusion[:, j, None]
                b = remainder[:, None] / np.maximum(1, n[:, None])
                np.add.at(possible, base, active * (1. - b))
                np.add.at(possible, np.minimum(cap, base + 1), active * b)
            positive = possible[1:].sum(axis=0)
            check(np.all(positive > 0.), "T9_POSITIVE_TIME_SUPPORT_CHANGED")
            possible[0] = 0.
            possible /= positive
            mean = np.arange(cap + 1) @ possible
            results.append((possible, mean, fact[3]))
            keys.append(j)
        return results, keys, shots_budget.sum(axis=0)
