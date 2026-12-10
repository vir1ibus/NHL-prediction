import numpy as np

from .base import SEED
from .law import goalie_components

METRICS = ("time", "shots", "saves", "against")
CONDITIONS = ("all", "played", "starter", "reserve")


def observation(side, player):
    observed = next((p for p in side["players"] if p["id"] == player), None)
    if observed is not None:
        return {key: observed[key] for key in (*METRICS, "played", "start")}
    if side["complete"] or player in side.get("dnp", []):
        return dict.fromkeys((*METRICS, "played", "start"), 0)
    return dict.fromkeys((*METRICS, "played", "start"))


def control_roles(opposing_shots, pools, gid, side):
    rng = np.random.default_rng([SEED, gid, side, 4461])
    profiles = []
    for role in ("start", "relief"):
        bank = pools["controls"][role]
        time, shot_share, conversion = bank[rng.integers(len(bank), size=len(opposing_shots))].T
        shots = rng.binomial(opposing_shots, shot_share)
        goals = rng.binomial(shots, conversion)
        profiles.append(dict(time=time.astype(int), shots=shots, saves=shots-goals, against=goals))
    return profiles


def evaluated(value, key):
    return (value+59)//60 if key == "time" else value


def atoms(values, weights, key):
    result = np.bincount(evaluated(values, key), weights=weights)
    positive = np.flatnonzero(result)
    return result[:positive[-1]+1].tolist() if len(positive) else []


def player_laws(game, rosters, data, joint, pools):
    output = []
    for i, roster in enumerate(rosters):
        side, paths, weights = game["sides"][i], joint["paths"][i], joint["starter_weights"][i]
        control = control_roles(data["sog"][:, 1-i], pools, game["gid"], i)
        for j, p in enumerate(roster):
            player_id = p["id"]
            if not player_id:
                continue
            actual = observation(side, player_id)
            start, relief = goalie_components(paths, weights, j)
            forecasts = {}
            for name, (starter, reserve) in (("joint", (paths["starter"], paths["relief"])), ("control", control)):
                forecasts[name] = {key: [atoms(starter[key], start, key), atoms(reserve[key], relief, key)]
                                   for key in METRICS}
            output.append(dict(side=i, pid=player_id, actual=actual, start=float(start.sum()), relief=float(relief.sum()),
                               distributions=forecasts))
    return output


def law_for(atoms_pair, condition):
    start, relief = (np.array(vector, dtype=float) for vector in atoms_pair)
    if condition == "starter":
        mass = start
    elif condition == "reserve":
        mass = relief
    else:
        mass = np.zeros(max(len(start), len(relief), 1))
        mass[:len(start)] += start
        mass[:len(relief)] += relief
        if condition == "all":
            mass[0] += max(0., 1-mass.sum())
    return mass/mass.sum() if mass.sum() else None


def eligible(actual, condition):
    if condition == "all":
        return True
    if actual["played"] != 1:
        return False
    return condition == "played" or actual["start"] == int(condition == "starter")


def save_events(game, rosters, joint):
    """Безусловная вероятность 25 и более сейвов за один сценарий
    для указанных вратарей."""
    events = [[], []]
    for i, group in enumerate(rosters):
        w, paths = joint["starter_weights"][i], joint["paths"][i]
        for j, player in enumerate(group):
            player_id = player["id"]
            if not player_id:
                continue
            actual = observation(game["sides"][i], player_id)["saves"]
            if actual is None:
                continue
            start, relief = goalie_components(paths, w, j)
            mass = start*(paths["starter"]["saves"] >= 25) + relief*(paths["relief"]["saves"] >= 25)
            events[i].append((player_id, mass, int(actual >= 25)))
    return events


def event_losses(game, sides, data, joint, official):
    by_side = save_events(game, sides, joint)
    sums = np.zeros(3)
    n = 0
    weights = joint["weights"]
    for i, entries in enumerate(by_side[::-1]):
        if not entries:
            continue
        players = [(j, int(official[i, player_id] > 0)) for j, player_id in enumerate(data[f"ids{i}"]) if (i, player_id) in official]
        if not players:
            continue
        columns, actual = zip(*players, strict=True)
        goals = data[f"goals{i}"][:, columns] > 0
        shots_below = weights[data["sog"][:, i] < 25].sum()
        named_probabilities = weights @ goals
        for _, goalie, saved in entries:
            outcome = np.array(actual) * saved
            coherent = goalie @ goals
            independent = goalie.sum()*named_probabilities
            sums += [np.square(coherent-outcome).sum(), np.square(independent-outcome).sum(),
                     goalie.sum()*shots_below*len(players)]
            n += len(players)
    return [(float(v)/n) for v in sums] if n else None, n
