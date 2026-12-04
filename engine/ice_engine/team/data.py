from datetime import date

from ice_engine.core.files import digest
from ice_engine.features.history import TEAM_FIELDS

from . import contract as c
from .parent import check

INDICES = tuple(TEAM_FIELDS.index(v) for v in c.HISTORY_STATS)


def _rest_days(day, previous):
    return min(14, max(0, (date.fromisoformat(day)-date.fromisoformat(previous)).days-1)) if previous else None


def feature_vector(own, opponent, own_prior, other_prior, day, season):
    difference = _rest_days(day, own_prior)-_rest_days(day, other_prior) if own_prior and other_prior else None
    return [*(values[i] for values in own for i in INDICES),
            opponent[-1][INDICES[1]], opponent[-1][INDICES[3]], difference,
            int(own_prior is None or own_prior < f"{season}-09-01"), own[-1][0]]


def project_snapshot(body, key):
    sides = [x[0] for x in key["sides"]]
    snap = {r["team_id"]: r for r in body["core"]["snapshots"] if r["level"] == "TEAM"}
    check(set(snap) == set(sides) and len(sides) == 2 and len(set(sides)) == 2
          and body["core"]["game_id"] == key["id"]
          and body["max_history_date"] == key["r2_max_source_day"], "T7_TEAM_FEATURE_KEY_CHANGED")
    values = []
    for i in range(2):
        a, b = snap[sides[i]], snap[sides[1-i]]
        check(a["game_id"] == key["id"] and a["as_of_date"] == key["day"]
              and a["meta"][3] == int(i == 0) and a["values"]["opponent"] == b["values"]["team"]
              and all(x is None or x < key["day"] for x in
                      (a["max_history_date"], a["meta"][0], key["r2_max_source_day"])),
              "T7_TEAM_FEATURE_DATE_OR_ORDER_CHANGED")
        features = feature_vector(a["values"]["team"], b["values"]["team"], a["meta"][0], b["meta"][0],
                                  key["day"], key["year"])
        values.append(dict(team=sides[i], opponent=sides[1-i], home=int(i == 0), x=features,
                           prior_date=a["meta"][0], team_games=a["lineage"]["team_games"]))
    return dict(id=key["id"], day=key["day"], season=key["year"], split=key["split"], sides=values,
                source_sha256=key["feature"], max_source_day=key["r2_max_source_day"],
                features_sha256=digest([[v["team"], v["opponent"], v["home"], v["x"]] for v in values]))


def checked_counts(sog, goals):
    check(sog is None or type(sog) is int and sog >= 0, "T7_INVALID_TRAIN_SHOTS")
    check(goals is None or type(goals) is int and sog is not None and 0 <= goals <= sog, "T7_INVALID_TRAIN_CONVERSION")
    return sog, goals
