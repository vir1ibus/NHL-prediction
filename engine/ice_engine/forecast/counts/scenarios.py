from dataclasses import dataclass

import numpy as np

from ice_engine.forecast.allocation.counts import categorical
from ice_engine.forecast.allocation.roster import sample as reverse_roster
from ice_engine.forecast.counts import shape as c
from ice_engine.forecast.counts import volume
from ice_engine.forecast.ice_time import contract as cc
from ice_engine.forecast.ice_time.law import allocate
from ice_engine.individual.lineup import Side as ReserveSide
from ice_engine.team.parent import check


def _empty_counts(size, n):
    return np.zeros((size, n), dtype=np.int32)


@dataclass
class Side:
    shots: np.ndarray
    goals: np.ndarray
    time: np.ndarray
    anonymous: np.ndarray
    budget: np.ndarray
    state: np.ndarray
    old_time: np.ndarray | None = None

    @classmethod
    def empty(cls, size, keys, *, repair=False):
        return cls(_empty_counts(size, keys), _empty_counts(size, keys), _empty_counts(size, keys - 4), _empty_counts(size, 18), np.zeros(size, dtype=np.int32),
                   _empty_counts(size, 2), _empty_counts(size, keys - 4) if repair else None)

    def validate(self, n):
        named = self.time.shape[1]
        check(np.array_equal(self.shots.sum(axis=1), n) and np.all(self.shots >= 0) and np.all(self.goals >= 0)
              and np.all(self.goals <= self.shots) and np.all(self.time >= 0) and np.all(self.anonymous >= 0)
              and np.all(self.time <= 3600) and np.all(self.anonymous <= 3600)
              and np.array_equal(self.time.sum(axis=1) + self.anonymous.sum(axis=1), self.budget)
              and np.all((self.time > 0).sum(axis=1) + (self.anonymous > 0).sum(axis=1) <= 18)
              and not np.any((self.time == 0) & (self.shots[:, :named] > 0))
              and not np.any((self.anonymous.sum(axis=1) == 0) & (self.shots[:, -4] > 0)),
              "SHOT_COUNTS_DRAW_CONSERVATION")


def pairs(game, rng, size):
    return volume.sample_volume(game.a.pairs, game.a.grid, "geo", cc.VOLUME, rng, size)


def state_draw(weights, rng, totals, side):
    logw = volume.log_poisson(side.s, totals[:, None]) + np.log(weights)
    return categorical(np.exp(logw - logw.max(axis=1, keepdims=True)), rng)


def source(game, rng, size, n=None):
    """Если n не задано, выбираем полные сценарии из p0_A11
    без дополнительных весов."""
    part = game.a.parts
    groups = np.asarray([m for m, _ in part])
    if n is None:
        group = rng.choice(len(groups), size, p=groups)
    else:
        columns = []
        for j, ((mass, sides), marginals) in enumerate(zip(part, game.a.team, strict=True)):
            if np.any(n >= np.array([len(v) for v in marginals])):
                w = [np.exp(volume.log_poisson(s.s, n[:, i, None])) @ s.weights for i, s in enumerate(sides)]
                columns.append(mass * w[0] * w[1])
            else:
                columns.append(mass * marginals[0][n[:, 0]] * marginals[1][n[:, 1]])
        group = categorical(np.column_stack(columns), rng)
    result = tuple(Side.empty(size, len(keys)) for keys in game.keys)
    for j, (_, models) in enumerate(part):
        rows = np.flatnonzero(group == j)
        if not len(rows):
            continue
        for i, (model, dest) in enumerate(zip(models, result, strict=True)):
            totals = None if n is None else n[rows, i]
            idx = (rng.choice(len(model.weights), len(rows), p=model.weights) if n is None else
                   state_draw(model.weights, rng, totals, model))
            dest.state[rows, 0], dest.state[rows, 1] = j, idx
            if isinstance(model, ReserveSide):
                for t, (atom, row) in enumerate(zip(idx, rows, strict=True)):
                    drawn = model.sample(atom, rng, None if totals is None else totals[t])
                    dest.shots[row] = drawn["S"]
                    dest.goals[row] = drawn["G"]
                    dest.budget[row] = drawn["budget"]
                    names = {k: x for x, k in enumerate(game.keys[i][:-4])}
                    k = 0
                    for slot, seconds in zip(drawn["slots"], drawn["T"], strict=True):
                        if slot["player"] is None:
                            dest.anonymous[row, k] = seconds
                            k += 1
                        else:
                            dest.time[row, names[slot["player"]]] = seconds
                continue
            t = game.a.source.clock[i]
            lam = model.shots[idx]
            den = lam.sum(axis=1, keepdims=True)
            if totals is None:
                shots = rng.poisson(lam)
            else:
                check(not np.any((totals > 0) & (den[:, 0] <= 0)), "SHOT_COUNTS_IMPOSSIBLE_SOURCE_HIDDEN_STATE")
                p = np.divide(lam, den, out=np.zeros_like(lam), where=den > 0.)
                p[den[:, 0] <= 0, -1] = 1.
                shots = rng.multinomial(totals, p)
            goal = np.divide(model.goals[idx], lam, out=np.zeros_like(lam), where=lam > 0.)
            dest.shots[rows] = shots
            dest.goals[rows] = rng.binomial(shots, np.clip(goal, 0., 1.))
            dest.time[rows] = t.named[j, idx]
            anon = t.internal[j, idx]
            if anon.shape[1] <= 18:
                dest.anonymous[rows, :anon.shape[1]] = anon
            else:
                order = np.argsort(anon == 0, axis=1, kind="stable")[:, :18]
                dest.anonymous[rows] = np.take_along_axis(anon, order, axis=1)
            dest.budget[rows] = t.budgets[idx]
    if n is None:
        n = np.column_stack([s.shots.sum(axis=1) for s in result])
    for i, side in enumerate(result):
        side.validate(n[:, i])
    return result, n


def errors_for(fitted):
    errors = fitted["errors"]
    pool = errors["pooled"]
    return {role: x if len(x) >= cc.ROLE_MIN else pool for role, x in errors["roles"].items()}


def repair(issued, fitted, draw, rng):
    named = draw.seconds.shape[1]
    mask = np.column_stack((draw.active, *(a > 0 for a in draw.anonymous_seconds)))
    roles = issued["roles"] + ["F"] * draw.anonymous_seconds[0].shape[1] + ["D"] * draw.anonymous_seconds[1].shape[1]
    mu = (issued["mu"][:named] + [issued["mu"][named]] * draw.anonymous_seconds[0].shape[1] +
          [issued["mu"][named + 1]] * draw.anonymous_seconds[1].shape[1])
    bank = errors_for(fitted)
    if not all(len(v) for v in bank.values()) or any(v is None for v in mu):
        old = np.column_stack((draw.seconds, *draw.anonymous_seconds))
        return old, "HISTORY_FALLBACK"
    scores = np.column_stack([value + rng.choice(bank[role], size=len(mask))
                              for value, role in zip(mu, roles, strict=True)]) if roles else np.zeros(mask.shape)
    t, _ = allocate(scores, draw.budgets, mask)
    return t, "OK"


def feasible(game, kernels, n, roster_rng, clock_rng):
    answer = []
    history = []
    for i, (k, doc) in enumerate(zip(kernels, game.flex["sides"], strict=True)):
        s = ReserveSide(doc)
        result = Side.empty(len(n), len(s.keys), repair=True)
        shots = k.sample(n[:, i], roster_rng)
        for offset in range(0, len(n), 512):
            batch_slice = slice(offset, offset + 512)
            sampled = reverse_roster(s, shots[batch_slice], roster_rng)
            t, status = repair(game.issued["sides"][i], game.fitted, sampled, clock_rng)
            if status not in history:
                history.append(status)
            r = s.named_count
            result.shots[batch_slice] = sampled.shots
            result.goals[batch_slice] = sampled.goals
            result.time[batch_slice] = t[:, :r]
            result.old_time[batch_slice] = sampled.seconds
            result.budget[batch_slice] = sampled.budgets
            result.state[batch_slice, 0] = 2
            result.state[batch_slice, 1] = sampled.state
            anon = t[:, r:]
            order = np.argsort(anon == 0, axis=1, kind="stable")[:, :18]
            result.anonymous[batch_slice, :order.shape[1]] = np.take_along_axis(anon, order, axis=1)
            check(np.array_equal(result.time[batch_slice] > 0, sampled.active) and np.array_equal(
                result.anonymous[batch_slice].sum(axis=1) + result.time[batch_slice].sum(axis=1), sampled.budgets),
                "SHOT_COUNTS_T1_CHANGED_ROSTER_OR_BUDGET")
        result.validate(n[:, i])
        answer.append(result)
    return answer, history


def mix(game, kernels, gamma, size, stream):
    rng, a_rng, f_rng, clock_rng = (np.random.default_rng(seq) for seq in
        np.random.SeedSequence([c.SEED, game.id, stream]).spawn(4))
    n, proposals = pairs(game, rng, size)
    branch = rng.random(size) < gamma
    answer = tuple(Side.empty(size, len(keys)) for keys in game.keys)
    for selected, values in ((~branch, source(game, a_rng, int((~branch).sum()), n[~branch])[0] if np.any(~branch) else []),
                             (branch, feasible(game, kernels, n[branch], f_rng, clock_rng)[0] if np.any(branch) else [])):
        if not np.any(selected):
            continue
        for dest, row in zip(answer, values, strict=True):
            for attr in ("shots", "goals", "time", "anonymous", "budget", "state"):
                getattr(dest, attr)[selected] = getattr(row, attr)
    return n, branch, answer, proposals
