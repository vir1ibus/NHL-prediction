import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "engine")]

from engine.goalies import WORK
from engine.goalies.base import RULES
from engine.goalies.law import goalie_marginal, weights
from engine.goalies.projections import parameters, read_projection, stored_card
from ice_engine.core.files import read_json
from services.results import lookup
from services.score_tilt import region_mass, regions


def evaluate(game, sides, paths, starter_weights, score):
    goals = tuple(game["goals"])
    stats = defaultdict(list)
    stats["brier"].append(np.square(region_mass(score) - np.eye(3)[regions(*goals)]).sum())
    stats["score_nll"].append(-np.log(score[goals]))
    actual = {(p["side"], p["player_id"]): p for p in game["detail"]["goalies"]}
    for i, group in enumerate(sides):
        for j, player in enumerate(group):
            observed = actual.get((("HOME", "AWAY")[i], player["id"]))
            if not observed or observed["played"] is None:
                continue
            raw, mass, _, play = goalie_marginal(paths[i], starter_weights[i], j)
            stats["participation_brier"].append((play - observed["played"]) ** 2)
            if not observed["played"] or not play:
                continue
            for key in ("against", "saves", "shots"):
                if observed[key] is None:
                    continue
                law = np.bincount(raw[key].astype(int), weights=mass / play)
                stats[key].append(abs(int(law.argmax()) - observed[key]))
                stats[key + "_mean"].append(abs(law @ np.arange(len(law)) - observed[key]))
    return stats


def compare():
    index = read_json(ROOT / WORK / "active.json")
    folder = ROOT / WORK / "releases" / index["freeze"]
    model, _ = parameters(folder)
    paired = defaultdict(list)
    skipped = []
    for key in sorted(index["releases"]):
        game_id = int(key)
        if game_id // 1_000_000 not in RULES["test_seasons"]:
            continue
        game = lookup(ROOT, game_id, details=True)
        card = stored_card(ROOT, folder, game_id)
        if (not game or game["source"] != "MONEYPUCK_TEAMS" or card["elo"] is None
                or card["clubs"] != [game["home"], game["away"]] or card["day"] != game["date"]):
            skipped.append(game_id)
            continue
        data, base = read_projection(ROOT, folder, card)
        # Меняем только веса сценариев
        w, _, _, raw, _ = weights(data["score"], data, card["sides"], model["effect"] | {"alpha": 0.}, None)
        left = evaluate(game, card["sides"], base["paths"], base["starter_weights"], base["exact"])
        right = evaluate(game, card["sides"], base["paths"], w, raw)
        for name, scores in left.items():
            if len(scores) == len(right[name]):
                paired[name].append((np.mean(scores), np.mean(right[name])))
    report = {}
    for name, pairs in paired.items():
        a, b = np.asarray(pairs).T
        report[name] = dict(games=len(pairs), with_elo=a.mean(), without_elo=b.mean(), delta=(b-a).mean())
    return dict(model=index["freeze"], alpha=model["effect"]["alpha"], skipped=skipped, metrics=report)


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2, allow_nan=False))
