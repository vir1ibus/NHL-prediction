from ice_engine.forecast.runtime import contract

from .fixtures import instant
from .model_registry import APPROVED

LATE = "LATE_RELEASE"


MODEL = contract.MODELS["PERSONAL"]

TEAM_FIELDS = ("team_sog", "team_goals", "score_pair", "regulation_outcomes", "exact_score", "joint_events")
OVERVIEW_FIELDS = ("team_sog", "team_goals", "score_pair")


def published_summary(detail):
    versions = detail.get("calculation", {}).get("versions") or {}
    if not all(versions.get(key) == value for key, value in APPROVED.items()):
        return None
    identity = detail["identity"]
    issued = detail.get("issued_at")
    if detail.get("context", {}).get("origin") != LATE and detail["information_mode"] == contract.FUTURE and (
            not issued or not (start := instant(identity.get("start_time_utc"))) or instant(issued) >= start):
        return None
    result = {"game_id": detail["game_id"], "release_id": detail["release_id"], "identity": identity,
            "forecast_version": detail["forecast_version"], "information_mode": detail["information_mode"],
            "issued_at": issued if detail["information_mode"] == contract.FUTURE else None,
            "stat_scope": detail["scope"], "model": MODEL, "versions": versions,
            "probabilities": detail["forecast"]["regulation_outcomes"]["probabilities"]}
    result["context"] = detail.get("context")
    if detail.get("model_version"):
        result["model_version"] = detail["model_version"]
    return result


def player_summary(row):
    summary = {key: row.get(key) for key in ("side", "player_id", "name", "role", "participation")}
    if row.get("aliases"):
        summary["aliases"] = row["aliases"]
    return summary


def player_metric(row, metric, release_id, ctx):
    if row is None:
        return None
    if metric is None:
        return row | {"release_id":release_id,"context":ctx}
    return {"context":ctx, "side": row["side"], "player_id": row["player_id"], "release_id": release_id, metric: row.get(metric)}
