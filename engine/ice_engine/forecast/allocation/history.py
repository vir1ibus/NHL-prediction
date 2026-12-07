from collections import deque

from ice_engine.baselines.storage import unpacked
from ice_engine.core.files import digest
from ice_engine.forecast.allocation import distribution as c
from ice_engine.team.parent import check


class History:
    def __init__(self, saved=None):
        saved = saved or {}
        self.rows = {int(player_id):deque(items, maxlen=c.RATE_WINDOW) for player_id, items in saved.get("players", {}).items()}
        self.totals = {"F":[0, 0], "D":[0, 0], "U":[0, 0]}
        self.totals.update(saved.get("totals", {}))
        self.latest = saved.get("latest")
        self.last_role = {int(player_id):role for player_id, role in saved.get("last_role", {}).items()}

    def current(self):
        return dict(players={str(player_id):list(items) for player_id, items in self.rows.items()}, totals=self.totals,
                    latest=self.latest, last_role={str(k):v for k, v in self.last_role.items()})

    def advance(self, day, gid, pid, role, shots, seconds):
        check(self.latest is None or self.latest <= day, "T10_ROLE_HISTORY_DATES_WENT_BACKWARDS")
        use = role if role in ("F", "D") else self.last_role.get(pid, "U")
        if use != "U":
            self.last_role[pid] = use
        hist = self.rows.setdefault(pid, deque(maxlen=c.RATE_WINDOW))
        check(not hist or hist[-1][1] != gid, "T10_DUPLICATE_ROLE_TRAINING_PLAYER_MATCH")
        hist.append([day, gid, shots, seconds])
        x = self.totals[use]
        x[0] += shots
        x[1] += seconds
        self.latest = day

    def priors(self):
        shots = sum(x[0] for x in self.totals.values())
        seconds = sum(x[1] for x in self.totals.values())
        check(time_positive := shots > 0 and seconds > 0, "T10_NO_INITIAL_RELIABLE_ROLE_HISTORY")
        pooled = shots * 3600 / seconds
        return {k:(3600 * a / b if a > 0 and b > 0 else pooled) for k, (a, b) in self.totals.items()} | {"U":pooled}

    def estimate(self, pid, role, cutoff, priors):
        check(self.latest is not None and self.latest < cutoff, "T10_ROLE_FORECAST_HAS_CURRENT_OR_FUTURE_FACT")
        hist = list(self.rows.get(pid, ()))
        role = role if role in ("F", "D") else self.last_role.get(pid, "U")
        shots = sum(v[2] for v in hist)
        sec = sum(v[3] for v in hist)
        rate = (3600 * shots + c.PRIOR_SECONDS * priors[role]) / (sec + c.PRIOR_SECONDS)
        return dict(player=pid, role=role, rate=rate, count=len(hist), exposure_seconds=sec,
                    max_fact=hist[-1][0] if hist else None, historical_keys_sha256=digest(hist))


def checkpoint(db):
    sha, blob = db.execute("SELECT sha256,body FROM checkpoint").fetchone()
    return unpacked(blob, sha)
