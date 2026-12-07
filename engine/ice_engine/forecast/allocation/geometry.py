from dataclasses import dataclass
import numpy as np
from ice_engine.source_archive import api, contract as source
from ice_engine.team.parent import check

FORBIDDEN, FREE, FORWARDS, DEFENCE, ANON = -1, 0, 1, 2, 3


@dataclass(frozen=True)
class Geometry:
    keys: tuple
    codes: tuple
    eligible: tuple
    anonymous: tuple
    quotas: tuple
    allowed: np.ndarray
    simple: bool
    capacity: int

    def permits(self, vector, totals=None):
        y = api.counts(vector, len(self.keys))
        if totals is not None and sum(y) != totals:
            return False
        occupied = [self.codes[i] for i, s in enumerate(y) if s]
        if FORBIDDEN in occupied:
            return False
        a, b, r = (occupied.count(k) for k in (FORWARDS, DEFENCE, ANON))
        return bool(a < self.allowed.shape[0] and b < self.allowed.shape[1] and self.allowed[a, b, r])

    def summary(self):
        return dict(rule="CAPACITY" if self.simple else "ROLE_QUOTA", capacity=self.capacity, eligible_F=self.eligible[0],
                    eligible_D=self.eligible[1], anon_F=self.anonymous[0], anon_D=self.anonymous[1],
                    supported_quota_pairs=len(self.quotas), supported_positive_patterns=int(self.allowed.sum()),
                    forbidden_named=sum(x == FORBIDDEN for x in self.codes[:-4]),
                    absent_residuals=[k for k, v in zip(self.keys[-3:], self.codes[-3:], strict=True) if v < 0])


def build(side, keys):
    named, roles = side["named"], side["roles"]
    check(len(roles) == 2 and [x[0] for x in side["rare"]] == list(source.RESIDUALS[1:]) and
          list(keys) == [p[0] for p in named] + list(source.RESIDUALS), "T10R1_GEOMETRY_COORDINATES")
    check(all(p[2] in (0, 1) and (p[3] is None or np.isfinite(p[3]) and p[3] > 0) for p in named),
          "T10R1_GEOMETRY_ROLE_SUPPORT")
    q = np.asarray(side["states"], dtype=float)
    check(q.ndim == 2 and q.shape[1] == 4 and len(q) > 0 and np.all(np.isfinite(q)) and
          np.all(q[:, 3] > 0) and abs(q[:, 3].sum() - 1.) < 1e-10 and
          np.all((q[:, :3] >= 0.) & (q[:, :3] == np.floor(q[:, :3]))), "T10R1_R2_STATE_MASS")
    count = q[:, 1:3].sum(axis=1)
    check(np.all((count <= 18) & (q[:, 0] >= count) & (q[:, 0] <= 3600 * count)), "T10R1_R2_MINUTES_SUPPORT")
    elig = tuple(sum(p[2] == i and p[3] is not None for p in named) for i in range(2))
    anon = tuple(r["anonymous_slots"] for r in roles)
    check(all(type(n) is int and n >= 0 for n in anon) and
          all(np.isfinite(r["weight"]) and r["weight"] > 0 and np.isfinite(r["rate"]) and r["rate"] >= 0. for r in roles),
          "T10R1_R2_OPTIONAL_SLOT_MASS")
    rare = np.array([row[1] for row in side["rare"]])
    check(np.all(np.isfinite(rare)) and np.all(rare >= 0.), "T10R1_R2_RESIDUAL_SUPPORT")
    total = rare.sum() + (q[:, 1:3] @ np.asarray([r["rate"] for r in roles])) * (
            np.divide(q[:, 0], count, out=np.zeros(len(count)), where=count > 0) / 3600.)
    # Допустимое состояние должно разрешать и нулевое, и положительное n
    # В этом архиве интенсивность бросков положительна для каждого состояния R2
    check(np.all(total > 0.), "FEASIBILITY_NOT_PROVEN_R2_VOLUME_DEPENDENT_SUPPORT")
    quotas = tuple(sorted(set(map(tuple, q[:, 1:3].astype(int).tolist()))))
    check(all(f <= elig[0] + anon[0] and d <= elig[1] + anon[1] for f, d in quotas),
          "FEASIBILITY_NOT_PROVEN_R2_QUOTA_EXCEEDS_AVAILABLE_SLOTS")
    max_seats = int(count.max())
    cap = tuple(min(k, max_seats) for k in elig)
    i, j = np.ogrid[:cap[0] + 1, :cap[1] + 1]
    allowed = np.zeros((cap[0] + 1, cap[1] + 1, 2), dtype=bool)
    for f, d in quotas:
        reach = (i <= f) & (j <= d)
        allowed[:, :, 0] |= reach
        allowed[:, :, 1] |= reach & (((i < f) & bool(anon[0])) | ((j < d) & bool(anon[1])))
    simple = np.array_equal(allowed[:, :, 0], i + j <= max_seats) and np.array_equal(allowed[:, :, 1], i + j + 1 <= max_seats)
    codes = tuple(FORBIDDEN if t[3] is None else t[2] + 1 for t in named) + (ANON,) + tuple(
        FREE if t > 0 else FORBIDDEN for t in rare)
    return Geometry(tuple(keys), codes, elig, anon, quotas, allowed, simple, max_seats)
