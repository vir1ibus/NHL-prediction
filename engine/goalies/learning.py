from collections import defaultdict, deque
from datetime import date
from functools import partial
from itertools import groupby
from math import log

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from .base import RULES

FEATURES = ("other", "last_start", "last_play", "back_to_back", "games_in_7", "starts_5", "starts_20",
            "played_20", "recent_seconds", "recent_shots", "rest_edge", "workload_edge", "road_share",
            "lagged_save_edge", "stale", "first_week", "opponent_goals_x_share", "moved", "published_member")
OTHER = 0
OTHER_RELIEF = -1


def ordinal(day):
    return date.fromisoformat(day).toordinal()


def decision_day(game):
    return game["day"]


def candidate_set(history, latest, performance, day, home, opponent_rate, *, club=None, opened=None, additions=None):
    recent = [row for row in history if 0 < day-row[0] <= 240][-20:]
    additions = additions or {}
    if opened and day-opened["day"] > RULES["dated_roster_days"]:
        opened = None
    ids = []
    for _, _, players, team in reversed(recent):
        for player_id in players:
            if not player_id or player_id in ids or player_id not in latest or latest[player_id][0] != team:
                continue
            if opened and player_id not in opened["ids"] and latest[player_id][1] <= opened["day"]:
                continue
            ids.append(player_id)
    if club:
        for player_id, row in additions.items():
            if row["club"] != club or latest[player_id][0] != club or player_id in ids:
                continue
            if 0 < day-row["day"] <= RULES["dated_roster_days"] and (
                    not opened or player_id in opened["ids"] or row["day"] > opened["day"]):
                ids.append(player_id)
    ids = ids[:3]
    prior = [r for r in recent if day-r[0] <= 7]
    back = int(bool(recent) and day - recent[-1][0] == 1)
    rows = []
    for player_id in [*ids, 0]:
        last_start = next((r[0] for r in reversed(recent) if r[1] == player_id), None)
        last_play = next((r[0] for r in reversed(recent) if player_id in r[2]), None)
        starts = sum(r[1] == player_id for r in recent)
        n_shots, n_goals = performance.get(player_id, (0., 0.))
        source = additions.get(player_id)
        if source and (source["club"] != club or day-source["day"] > RULES["dated_roster_days"]):
            source = None
        rows.append(dict(id=player_id, name=latest[player_id][2] if player_id else "Другой стартующий",
                         confirmed=date.fromordinal(latest[player_id][1]).isoformat() if player_id else None,
                         rest=day-last_play if last_play else 241, last_start=day-last_start if last_start else 241,
                         starts=starts, starts5=sum(r[1] == player_id for r in recent[-5:]),
                         appearances=sum(player_id in r[2] for r in recent),
                         seconds=sum(r[2][player_id][0] or 0 for r in prior if player_id in r[2]),
                         shots=sum(r[2][player_id][1] or 0 for r in prior if player_id in r[2]),
                         exposure=n_shots, allowed=n_goals, moved=int(bool(player_id) and latest[player_id][3]),
                         roster_source={k: source[k] for k in ("date","kind","source","sha256")} if source else None))
    rest_min = min(r["rest"] for r in rows)
    max_load = max(r["seconds"] for r in rows)
    for r in rows:
        other = int(r["id"] == 0)
        share = r["starts"]/max(1, len(recent))
        r["features"] = [other, log(min(r["last_start"], 60)), log(min(r["rest"], 60)),
                         int(back and r["rest"] == 1), len(prior)*share, r["starts5"]/5, share,
                         r["appearances"]/max(1, len(recent)), r["seconds"]/7200, r["shots"]/60,
                         min(r["rest"]-rest_min, 5)/5, (max_load-r["seconds"])/7200, int(not home)*share,
                         (r["exposure"]*.09-r["allowed"])/(r["exposure"]+500)*100, int(r["rest"] > 28),
                         int(len(recent) < 3)*other, (opponent_rate-3)*share, r["moved"], int(bool(r["roster_source"]))]
        r["frequency"] = (r["starts"] + (.5 if other else 1.)) * (.36 if r["rest"] == 1 else 1.)
    return rows


class History:
    def __init__(self, dated=()):
        self.teams = defaultdict(lambda: deque(maxlen=20))
        self.offense = defaultdict(lambda: deque(maxlen=20))
        self.latest = {}
        self.performance = {}
        self.announcements = deque(dated)
        self.opening = {}
        self.additions = {}

    def apply_announcements(self, day):
        while self.announcements and ordinal(self.announcements[0]["date"]) < day:
            row = self.announcements.popleft()
            when, team = ordinal(row["date"]), row["club"]
            if row["kind"] == "SNAPSHOT":
                self.opening[team] = dict(day=when, ids={player_id for player_id, _ in row["players"]})
            for player_id, latin in row["players"]:
                previous = self.latest.get(player_id)
                if previous and previous[1] > when:
                    continue
                moved = previous is not None and previous[0] != team
                self.latest[player_id] = team, when, latin, moved
                self.additions[player_id] = row | {"day": when}

    def roster(self, history, team, opponent, day, home):
        goals = self.offense[opponent]
        rate = (sum(goals)+15)/(len(goals)+5)
        return candidate_set(history, self.latest, self.performance, day, home, rate,
                             club=team, opened=self.opening.get(team), additions=self.additions)

    def forecast(self, clubs, day):
        self.apply_announcements(day)
        return [self.roster(self.teams[team], team, clubs[1-i], day, i == 0) for i, team in enumerate(clubs)]

    def update(self, game):
        day = ordinal(game["day"])
        for i, (team, side) in enumerate(zip(game["clubs"], game["sides"], strict=True)):
            players = {}
            for p in sorted(side["players"], key=lambda r: (r["id"] != side["starter"], r["id"])):
                if p["played"] != 1:
                    continue
                player_id = p["id"]
                previous = self.latest.get(player_id)
                moved = previous is not None and previous[0] != team
                self.latest[player_id] = team, day, p["name"], moved
                players[player_id] = (p["time"], p["shots"])
                if p["shots"] is not None:
                    shots, goals = self.performance.get(player_id, (0., 0.))
                    self.performance[player_id] = .98*shots+p["shots"], .98*goals+p["against"]
            self.teams[team].append((day, side["starter"], players, team))
            self.offense[team].append(game["goals"][i])


def replay(games, dated=()):
    state, slates = History(dated), {}
    last = None
    for day, by_day in groupby(games, key=decision_day):
        if last and day <= last:
            raise ValueError("Non-monotone goalie history")
        today = list(by_day)
        for game in today:
            slates[game["gid"]] = state.forecast(game["clubs"], ordinal(day))
        for game in today:
            state.update(game)
        last = day
    return slates, state


def starter_index(roster, pid):
    return next((j for j, r in enumerate(roster) if r["id"] == pid), len(roster)-1)


def relief_choices(roster, starter):
    """Разделяем запасного и неизвестного стартового вратаря."""
    alternate = roster[-1] | dict(id=OTHER_RELIEF, name="Другой сменщик")
    named = [(j, player) for j, player in enumerate(roster[:-1]) if j != starter]
    return named + [(len(roster), alternate)]


def rank_examples(games, slates, relief):
    for g in games:
        for side, roster in zip(g["sides"], slates[g["gid"]], strict=True):
            if not side["starter"]:
                continue
            player_id = side["starter"]
            if relief:
                subs = [r["id"] for r in side["players"] if r["played"] == 1 and r["id"] != player_id]
                if len(subs) != 1:
                    continue
                roster = [p for _, p in relief_choices(roster, starter_index(roster, player_id))]
                player_id = subs[0]
            if len(roster) < 2:
                continue
            index = starter_index(roster, player_id)
            yield [r["features"] for r in roster], index


def _choice_objective(flat, pad, y, penalty, weights):
    p = softmax((flat @ weights).reshape(pad.shape) + pad, axis=1)
    loss = -np.log(p[y == 1]).sum() + .5*penalty*(weights @ weights)
    gradient = (p-y).ravel() @ flat + penalty*weights
    return loss, gradient


def fit_choice(examples, penalty):
    data = list(examples)
    x = np.zeros((len(data), 4, len(FEATURES)))
    pad = np.full((len(data), 4), -np.inf)
    y = np.zeros_like(pad)
    for j, (rows, outcome) in enumerate(data):
        x[j, :len(rows)] = rows
        pad[j, :len(rows)] = 0
        y[j, outcome] = 1
    flat = x.reshape((-1, x.shape[-1]))

    objective = partial(_choice_objective, flat, pad, y, penalty)

    fitted = minimize(objective, np.zeros(len(FEATURES)), jac=True, method="L-BFGS-B", options={"maxiter": 300})
    if not fitted.success:
        raise ArithmeticError(fitted.message)
    return dict(parameters=fitted.x.tolist(), penalty=penalty, training_groups=len(data))


def probabilities(roster, model=None):
    if model is None:
        base = np.array([r["frequency"] for r in roster])
        return base/base.sum()
    return softmax((np.asarray([r["features"] for r in roster]) @ model["parameters"])/model.get("temperature", 1.))


def train(games, slates):
    training = [g for g in games if g["season"] <= RULES["starter_training_through"]]
    tuning = [g for g in games if RULES["effect_fit"][1] <= g["day"] < RULES["tune_end_exclusive"]]
    result = dict(features=FEATURES)
    for key, relief in (("start", False), ("relief", True)):
        data = list(rank_examples(training, slates, relief))
        check = list(rank_examples(tuning, slates, relief))
        models = []
        for l2 in (1., 20.):
            model = fit_choice(data, l2)
            loss = [-log(softmax(np.array(x) @ model["parameters"])[j]) for x, j in check]
            models.append(model | dict(tune_logloss=float(np.mean(loss))))
        result[key] = min(models, key=lambda m: m["tune_logloss"])
        result[key+"_grid"] = models
    before = [g for g in games if g["season"] == 2023 and g["day"] < RULES["effect_fit"][1]]
    targets = list(rank_examples(before, slates, False))
    scores = [np.asarray(rows) @ result["start"]["parameters"] for rows, _ in targets]
    curve = {temp: float(np.mean([-log(softmax(values/temp)[target]) for values, (_, target) in zip(scores, targets)]))
             for temp in RULES["starter_temperature"]}
    result["start"] |= dict(temperature=min(curve, key=curve.get), calibration_groups=len(targets),
                            temperature_nll=curve)
    return result


def starter_forecast(slate, model, prior):
    sides = []
    for group in slate:
        predicted = probabilities(group, model["start"])
        uncalibrated = probabilities(group, model["start"] | {"temperature": 1.})
        baseline = probabilities(group)
        exposure = sum(p["exposure"] for p in group)
        allowed = sum(p["allowed"] for p in group)
        team_rate = (allowed + .09*prior)/(exposure+prior)
        side = []
        for j, row in enumerate(group):
            skill = (row["allowed"] + .09*prior)/(row["exposure"]+prior)
            side.append(row | dict(start=float(predicted[j]), uncalibrated=float(uncalibrated[j]), control=float(baseline[j]),
                                   strength=float((skill-team_rate)*30)))
        sides.append(side)
    return sides


def projected_starts(state, fixtures, model, prior, seed):
    """Учитываем старты и нагрузку в промежуточных матчах
    по смоделированному календарю."""
    rng = np.random.default_rng(seed)
    samples = 128
    paths = {}
    result = {}
    for game in sorted(fixtures, key=lambda g: (g["day"], g["gid"])):
        day = ordinal(game["day"])
        slates = state.forecast(game["clubs"], day)
        predicted = starter_forecast(slates, model, prior)
        for i, team in enumerate(game["clubs"]):
            histories = paths.setdefault(team, [deque(state.teams[team], maxlen=20) for _ in range(samples)])
            total = {row["id"]: 0. for row in predicted[i]}
            for history in histories:
                roster = state.roster(history, team, game["clubs"][1-i], day, i == 0)
                probs = probabilities(roster, model["start"])
                for p, r in zip(probs, roster, strict=True):
                    total[r["id"] if r["id"] in total else 0] += float(p)/samples
                starter = roster[rng.choice(len(roster), p=probs)]["id"]
                # Нагрузку выбираем по истории до промежуточного матча
                loads = [r[2][r[1]] for r in history if r[1] in r[2] and r[2][r[1]][0]]
                load = loads[rng.integers(len(loads))] if loads else (3600, 30)
                history.append((day, starter, {starter: load} if starter else {}, team))
            for row in predicted[i]:
                row["start"] = total[row["id"]]
        result[game["gid"]] = predicted
    return result
