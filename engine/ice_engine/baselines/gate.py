from collections import defaultdict
import json
from ice_engine.core.state import BlockedInput
from ice_engine.selection.evaluation import EVENT, MODES, player_point, team_point
from .contract import CHANNEL, RESIDUALS
ROLES = {"SKATER": "OTHER_SKATERS", "GOALIE": "GOALIE_EVENTS", "OTHER_UNCLASSIFIED": "OTHER_UNCLASSIFIED"}


def require(condition, message):
    if not condition:
        raise BlockedInput(message)


def count(value):
    return type(value) is int and value >= 0


def group_payload(db, table):
    groups = defaultdict(dict)
    for row in db.execute(f"SELECT game_id,team,details FROM {table} ORDER BY game_id,team"):
        groups[row[0]][row[1]] = json.loads(row[2])
    return groups


def player_payload(db, game_id):
    return defaultdict(dict, group_players(db.execute(
        "SELECT team,player,details FROM actor_facts WHERE game_id=? ORDER BY team,player", (game_id,))))


def group_players(rows):
    result = defaultdict(dict)
    for team, player, payload in rows:
        result[team][player] = json.loads(payload)
    return result


def selected_role(position):
    if position == "D":
        return "D"
    return "F" if position in {"C", "F", "L", "LW", "R", "RW"} else "U"


def side_proof(side, mode, metric, total):
    if total is None:
        return False, False
    ev = side["event_counts"][metric][0]
    proto = side["protocol_counts"][metric][0]
    event = total == ev and bool(side["box"]["event_coverage"].get(metric))
    protocol = total == proto and bool(side["both_covered"]) and side["anonymous"][metric] == 0
    return event, protocol


def residual_vector(side, actors, pool, mode, metric):
    """Прямая проверка свидетелей каждой непересекающейся остаточной группы."""
    total = team_point(side, metric, mode)
    event, protocol = side_proof(side, mode, metric, total)
    if not (event or protocol):
        return {}, "NO_COMPLETE_TEAM_SOURCE"
    pieces = {name: [] for name in RESIDUALS}
    for player, actor in actors.items():
        group = ROLES.get(actor["role"])
        if group is None or player in pool:
            continue
        point = player_point(actor, metric, mode)
        if point is None and group != "OTHER_SKATERS" and actor["counts"][metric][1] != "CONFLICT":
            point = actor["observed_event"][metric]
        pieces[group].append(point)
    anonymous = side["anonymous"][metric]
    if anonymous == 0 or mode == EVENT and event:
        pieces["UNKNOWN_AUTHOR"].append(anonymous)
    else:
        pieces["UNKNOWN_AUTHOR"].append(None)
    derived = {name: sum(values) for name, values in pieces.items() if all(count(v) for v in values)}
    mechanism = "EVENT_AND_PROTOCOL" if event and protocol else "VERIFIED_EVENT" if event else "VERIFIED_PROTOCOL"
    return derived, mechanism


def exact_vector(known_pairs, complement, total, ordered, mechanism, remainder):
    known = dict(known_pairs)
    all_nodes = set(ordered)
    require(len(ordered) == len(all_nodes) and len(known) == len(known_pairs)
            and len(set(complement)) == len(complement) and not known.keys() & set(complement)
            and known.keys() | set(complement) == all_nodes and all(count(v) for v in known.values()),
            "R2_PROJECTION_COORDINATES_MISMATCH")
    if (complement or not count(total) or remainder != 0 or sum(known.values()) != total
            or mechanism in {"POTENTIALLY_OUTCOME_DEPENDENT", "UNAVAILABLE"}):
        return None
    return [known[key] for key in ordered]


def checked_observation(row, side, actors, people, eval_data, mode, pool_hash, context):
    total, coarse, full, informative, remaining, blob = row
    raw = json.loads(blob)
    require((total, coarse, full, informative, remaining, pool_hash) ==
            (raw["total"] if pool_hash is not None else total, int(raw["coarse"]), int(raw["full"]),
             int(raw["informative"]), raw["remainder"], raw["pool_sha256"]), f"R2_OBSERVATION_FIELDS. {context}")
    require(total == team_point(side, "sog", mode), f"R2_OBSERVATION_TOTAL. {context}")
    if pool_hash is None:
        require(not full and not coarse and not raw["known"], f"R2_OBSERVATION_WITHOUT_POOL. {context}")
        return None, raw["selection_mechanism"]
    ordered = [f"player:{key}" for key in people] + [f"residual:{node}" for node in RESIDUALS]
    values = exact_vector(raw["known"], raw["complement"], total, ordered, raw["selection_mechanism"], remaining)
    if coarse:
        require(count(remaining) and sum(n for _, n in raw["known"]) + remaining == total,
                f"R2_COARSE_MASS_MISMATCH. {context}")
    if not full:
        require(values is None, f"R2_FALSE_INCOMPLETE_FLAG. {context}")
        return None, raw["selection_mechanism"] + "/" + raw["reason"]
    residual, mechanism = residual_vector(side, actors, people, mode, "sog")
    direct = [player_point(eval_data[p], "sog", mode) for p in people] + [residual.get(k) for k in RESIDUALS]
    require(values is not None and values == direct and mechanism != "NO_COMPLETE_TEAM_SOURCE"
            and informative == int(total > 0 and bool(people)), f"R2_FALSE_FULL_VECTOR. {context}")
    return values, raw["selection_mechanism"] + "/" + mechanism


def joint_points(payload, shot, goal, team=False):
    if not count(shot) or not count(goal) or goal > shot:
        return False
    if team:
        event, protocol = payload["event_counts"], payload["protocol_counts"]
    else:
        event, protocol = payload["event"], payload["protocol"]
    # Общий источник подтверждает связь двух показателей.
    # Если другой совместимый расчёт даёт ноль голов,
    # условие G <= S тоже выполнено
    return ((event["sog"][0], event["goals"][0]) == (shot, goal)
            or (protocol["sog"][0], protocol["goals"][0]) == (shot, goal)
            or goal == 0 and payload["counts"]["goals"][0] == 0)


def goal_vector(side, actors, members, eval_data, shot_vector):
    if shot_vector is None:
        return None
    total = team_point(side, "goals", CHANNEL)
    if not joint_points(side, sum(shot_vector), total, team=True):
        return None
    residuals, _ = residual_vector(side, actors, members, CHANNEL, "goals")
    values = [eval_data[p]["counts"]["goals"][0] for p in members] + [residuals.get(k) for k in RESIDUALS]
    if not all(count(g) and g <= s for s, g in zip(shot_vector, values)) or sum(values) != total:
        return None
    if any(not joint_points(eval_data[p], s, g) for p, s, g in zip(members, shot_vector, values)):
        return None
    return values
