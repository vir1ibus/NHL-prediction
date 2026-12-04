from collections import Counter, deque
from dataclasses import dataclass
from math import sqrt
from ice_engine.core.files import digest
from .contract import CHANNEL, INFORMATION, MODE, RESIDUALS, SCOPE, SETTINGS

WINDOW = SETTINGS["window"]
PRIOR = SETTINGS["prior_games"]
FLOOR = SETTINGS["positive_sog_floor"]
INPUT_SCHEMA = "coherent_verified_full_opportunities.v1"
FORECAST_SCHEMA = "nhl.baseline_forecast.1"
METHOD_VERSION = "fixed_window_baselines.1"


def prefix_start(model_version):
    return digest([CHANNEL, INPUT_SCHEMA, model_version, "no_earlier_observations"])


def advance_prefix(prefix, day, training_keys):
    return prefix if training_keys is None else digest([prefix, day, training_keys])


def smooth_average(window, mean):
    return (sum(window) + PRIOR * mean) / (len(window) + PRIOR)


def conversion(pairs, fallback):
    shots = sum(v[0] for v in pairs)
    goals = sum(v[1] for v in pairs)
    return (goals+1)/(shots+2) if shots > 0 else fallback


def freeze_time(history, group):
    """Сжатая точная форма смеси; квантили находятся на исходных секундах."""
    own = Counter(history)
    typical = Counter(group)
    prior_weight = PRIOR/len(group)
    mass = len(history)+PRIOR
    support = sorted(own.keys() | typical.keys())
    weights = [(own[t]+prior_weight*typical[t])/mass for t in support]
    probabilities = (0.025, 0.10, 0.25, 0.50, 0.75, 0.90, 0.975)
    accumulated, quantiles = 0, []
    for time, weight in zip(support, weights):
        accumulated += weight
        while len(quantiles) < len(probabilities) and accumulated + 1e-14 >= probabilities[len(quantiles)]:
            quantiles.append(time)
    return [support, weights, sum(t*p for t,p in zip(support, weights)), quantiles]


@dataclass(frozen=True)
class Frame:
    id: int
    day: str
    year: int
    split: str
    feature: str
    r2_max_source_day: str | None
    sides: list

    @classmethod
    def load(cls, entry):
        frame = cls(**entry)
        if len(frame.sides) != 2 or frame.sides[0][0] == frame.sides[1][0] or not frame.feature:
            raise ValueError("FORECAST_CALENDAR_OR_POOL_INVALID")
        if frame.r2_max_source_day is not None and not frame.r2_max_source_day < frame.day:
            raise ValueError("PREGAME_FEATURES_NOT_FROM_PAST")
        for _, pool_hash, members in frame.sides:
            ids = [p[0] for p in members]
            if ids != sorted(set(ids)) or pool_hash != digest(ids):
                raise ValueError("FORECAST_POOL_ORDER_OR_IDENTITY_INVALID")
        return frame

    def key(self):
        return digest([self.id, self.day, self.year, self.split, self.feature, self.r2_max_source_day, self.sides])


class History:
    def __init__(self, model_version, payload=None):
        self.model_version = model_version
        self.prefix = prefix_start(model_version)
        self.latest = None
        self.windows = {}
        self.sums = {}
        self.rows = Counter()
        if payload is not None:
            if payload["model_version"] != model_version:
                raise ValueError("FIT_VERSION_MISMATCH")
            self.prefix = payload["prefix"]
            self.latest = payload["latest"]
            self.windows = {k: deque(v, maxlen=WINDOW) for k, v in payload["windows"].items()}
            self.sums = payload["sums"]
            self.rows.update(payload["rows"])

    def seal(self):
        return dict(model_version=self.model_version, prefix=self.prefix, latest=self.latest,
                    windows={k: list(v) for k, v in self.windows.items()}, sums=self.sums, rows=dict(self.rows))

    def get(self, *key):
        return self.windows.get("/".join(map(str, key)), ())

    def keep(self, key, value):
        name = "/".join(map(str, key))
        self.windows.setdefault(name, deque(maxlen=WINDOW)).append(value)

    def accumulate(self, key, value):
        name = "/".join(map(str, key))
        count, total, square = self.sums.get(name, [0, 0, 0])
        self.sums[name] = [count+1, total+value, square+value*value]

    def past_mean(self, measure, role, cold):
        stats = self.sums.get(f"{measure}/{role}")
        if stats:
            return stats[1]/stats[0], "ROLE"
        stats = self.sums.get(f"{measure}/ALL")
        return (stats[1]/stats[0], "LEAGUE") if stats else (cold, "COLD")

    def mean_register(self, measure, role, value):
        self.accumulate((measure, role), value)
        self.accumulate((measure, "ALL"), value)

    def add(self, day, rows, expected=None):
        if self.latest is not None and day <= self.latest:
            raise ValueError("FIT_NOT_CHRONOLOGICAL")
        digests = []
        for game_id, training, split in rows:
            digests.append([game_id, digest(training), split])
            self.rows["matches"] += 1
            self.rows["candidate_opportunities"] += sum(len(v[4]) for v in training)
            for venue, (team, sog, goals, budget, players, residual_s, residual_g) in enumerate(training):
                opponent = training[1-venue][0]
                self.add_team(team, opponent, venue, sog, goals, budget, residual_s, residual_g)
                for player, role, shot, goal, seconds, played in players:
                    self.add_player(player, role, shot, goal, seconds, played)
        if not digests:
            return
        training_keys = digest(digests)
        if expected is not None and expected != training_keys:
            raise ValueError("FIT_DAILY_DEPENDENCY_CHANGED")
        self.prefix = advance_prefix(self.prefix, day, training_keys)
        self.latest = day

    def add_team(self, team, opponent, venue, shot, goal, budget, residual_s, residual_g):
        if shot is not None:
            self.rows["team_sog"] += 1
            self.mean_register("team_sog", venue, shot)
            for measure, club, side in (("for", team, venue), ("against", opponent, 1-venue)):
                self.keep((measure, club, side), shot)
                self.keep((measure, club, "ALL"), shot)
                if goal is not None:
                    self.keep((measure+"_goal", club, side), [shot, goal])
                    self.keep((measure+"_goal", club, "ALL"), [shot, goal])
            if goal is not None:
                self.rows["team_joint_sg"] += 1
                self.mean_register("team_conversion_shots", venue, shot)
                self.mean_register("team_conversion_goals", venue, goal)
                self.accumulate(("scale", "team_goals"), goal)
        if budget is not None:
            self.rows["team_protocol_reg"] += 1
            self.keep(("budget", team), budget)
            self.keep(("budget", "ALL"), budget)
        if residual_s is not None:
            self.rows["residual_sog"] += len(RESIDUALS)
            for i, name in enumerate(RESIDUALS):
                self.keep(("residual", team, name), residual_s[i])
                self.accumulate(("residual_mean", name), residual_s[i])
                if residual_g is not None:
                    self.keep(("residual_goal", team, name), [residual_s[i], residual_g[i]])
                    self.accumulate(("residual_past_s", name), residual_s[i])
                    self.accumulate(("residual_past_g", name), residual_g[i])

    def add_player(self, player, role, shot, goal, seconds, played):
        if seconds is not None and (not 0 < seconds <= 3600 or played != 1):
            raise ValueError("INVALID_CONDITIONAL_TOI_TRAINING")
        if played in (0, 1):
            self.rows["explicit_participation_labels"] += 1
            self.keep(("participation", player), played)
        if seconds is not None:
            self.rows["player_positive_reg_seconds"] += 1
            for key in (("seconds", player), ("seconds", role), ("seconds", "ALL")):
                self.keep(key, seconds)
            self.mean_register("typical_seconds", role, seconds)
        if shot is not None:
            self.rows["player_full_sog"] += 1
            self.keep(("player_sog", player), shot)
            self.mean_register("player_sog", role, shot)
            if seconds is not None:
                self.rows["player_matched_sog_seconds"] += 1
                self.keep(("rate", player), [shot, seconds])
                self.mean_register("rate_sog", role, shot)
                self.mean_register("rate_seconds", role, seconds)
            if goal is not None:
                self.rows["player_compatible_sg"] += 1
                self.keep(("player_goals", player), [shot, goal])
                self.mean_register("player_conversion_shots", role, shot)
                self.mean_register("player_conversion_goals", role, goal)
                self.accumulate(("scale", "player_goals"), goal)

    def grouped_conversion(self, label, group):
        for group_key in dict.fromkeys([group, "ALL"]):
            shots = self.sums.get(f"{label}_conversion_shots/{group_key}", [0, 0])[1]
            if shots:
                goals = self.sums[f"{label}_conversion_goals/{group_key}"][1]
                return (goals+1)/(shots+2), "GROUP" if group_key == group else "LEAGUE"
        return SETTINGS["cold_goal_conversion"], "COLD"

    def personal(self, player, role):
        typical, time_source = self.past_mean("typical_seconds", role, SETTINGS["cold_positive_seconds"][role])
        group_seconds = self.get("seconds", role) or self.get("seconds", "ALL") or [SETTINGS["cold_positive_seconds"][role]]
        own_seconds = self.get("seconds", player)
        positive_time = freeze_time(own_seconds, group_seconds)
        expected_seconds = SETTINGS["expected_time_scenario_weight"] * positive_time[2]
        group_sog, shot_source = self.past_mean("player_sog", role, SETTINGS["cold_personal_sog"][role])
        personal_sog = self.get("player_sog", player)
        b0 = max(FLOOR, smooth_average(personal_sog, group_sog))
        pi_prior, goal_source = self.grouped_conversion("player", role)
        conversion_past = self.get("player_goals", player)
        pi = conversion(conversion_past, pi_prior)
        group_shots, rate_source = self.past_mean("rate_sog", role, SETTINGS["cold_personal_sog"][role])
        group_seconds_mean, _ = self.past_mean("rate_seconds", role, typical)
        direct_rate = self.get("rate", player)
        ss = sum(r[0] for r in direct_rate)
        tt = sum(r[1] for r in direct_rate)
        pseudo = PRIOR * typical
        rate = (ss + pseudo * group_shots/group_seconds_mean) / (tt+pseudo)
        b1 = max(FLOOR, expected_seconds*rate)
        participation = self.get("participation", player)
        return [
            player, role, b0, pi, b1, positive_time, len(participation), sum(participation),
            [shot_source, goal_source, rate_source, time_source, len(personal_sog), len(direct_rate), len(own_seconds),
             len(conversion_past), rate*3600], expected_seconds,
        ]

    def team(self, team, opponent, venue):
        group, _ = self.past_mean("team_sog", venue, SETTINGS["cold_team_sog"])
        pieces, probabilities, bases = [], [], []
        for label, club, side in (("for", team, venue), ("against", opponent, 1-venue)):
            specific = self.get(label, club, side)
            overall = self.get(label, club, "ALL")
            chosen = specific or overall
            pieces.append(smooth_average(chosen, group))
            prior_pi, source = self.grouped_conversion("team", venue)
            pairs = self.get(label+"_goal", club, side) or self.get(label+"_goal", club, "ALL")
            probabilities.append(conversion(pairs, prior_pi))
            bases.append([label, "VENUE" if specific else "CLUB" if overall else "GROUP", len(chosen),
                          len(pairs), source])
        respective_weights = SETTINGS["team_weights"]
        return [max(FLOOR, sum(v*w for v,w in zip(pieces, respective_weights))),
                sum(v*w for v,w in zip(probabilities, respective_weights)), bases]

    def residuals(self, team):
        values = []
        for name in RESIDUALS:
            n, total = self.sums.get(f"residual_mean/{name}", [0, 0, 0])[:2]
            cold = SETTINGS["residual_cold_sog"][name]
            mean = (total+PRIOR*cold)/(n+PRIOR)
            own = self.get("residual", team, name)
            s = self.sums.get(f"residual_past_s/{name}", [0, 0])[1]
            g = self.sums.get(f"residual_past_g/{name}", [0, 0])[1]
            prior_pi = (g+1)/(s+2) if s else SETTINGS["cold_goal_conversion"]
            values.append([name, max(FLOOR, smooth_average(own, mean)),
                           conversion(self.get("residual_goal", team, name), prior_pi), len(own), n])
        return values

    def scales(self):
        result, reasons = {}, {}
        for kind, replacement in SETTINGS["joint_cold_scales"].items():
            stats = self.sums.get(f"{kind}/ALL") if kind.endswith("_sog") else self.sums.get(f"scale/{kind}")
            variance = stats[2]/stats[0]-(stats[1]/stats[0])**2 if stats else 0
            result[kind] = sqrt(variance) if variance > 0 else replacement
            reasons[kind] = "EARLIER_COMPLETE_HISTORY" if variance > 0 else "FIXED_POSITIVE_FALLBACK"
        return result, reasons

    def fit_id(self):
        return digest([METHOD_VERSION, self.model_version, self.prefix])

    def predict(self, frame):
        if self.latest is not None and self.latest >= frame.day:
            raise ValueError("FUTURE_HISTORY_IN_FORECAST")
        teams = []
        for venue, (team, pool_hash, members) in enumerate(frame.sides):
            opponent = frame.sides[1-venue][0]
            players = [self.personal(p, role) for p, role in members]
            residuals = self.residuals(team)
            shots = [x[2] for x in players] + [r[1] for r in residuals]
            conversion_prob = [x[3] for x in players] + [r[2] for r in residuals]
            total_s, total_g = sum(shots), sum(s*p for s,p in zip(shots, conversion_prob))
            budgets = freeze_time(self.get("budget", team), self.get("budget", "ALL") or [SETTINGS["cold_reg_budget"]])
            teams.append(dict(team=team, pool_sha256=pool_hash, players=players, residuals=residuals,
                              b0_team=self.team(team, opponent, venue), b0_bu=[total_s, total_g/total_s],
                              b0_time_team_budget=budgets))
        sha = forecast_key(frame, self.fit_id(), self.model_version)
        scales, scale_reasons = self.scales()
        return dict(schema=FORECAST_SCHEMA, game_id=frame.id, as_of_date=frame.day, history_cutoff_exclusive=frame.day,
                    max_history_date=self.latest, parent_feature_max_history_date=frame.r2_max_source_day, split=frame.split,
                    season=frame.year, fit_id=self.fit_id(), training_prefix_sha256=self.prefix, model_version=self.model_version,
                    forecast_id=sha, forecast_key_hash=sha, feature_version=frame.feature,
                    candidate_pool_version=digest([s[1] for s in frame.sides]), forecast_frame_sha256=frame.key(),
                    mode=MODE, information_mode=INFORMATION, target_channel=CHANNEL, stat_scope=SCOPE,
                    scenario_id=digest([FORECAST_SCHEMA, frame.id, sha]), teams=teams, common_joint_scales=scales,
                    scale_sources=scale_reasons,
                    participation=dict(status="NOT_ESTIMABLE", probability=None, unconditional_time_status="NOT_ESTIMABLE"))


def forecast_key(frame, fit_id, model_version):
    return digest([FORECAST_SCHEMA, frame.key(), fit_id, model_version, MODE])
