from collections import Counter
from collections import defaultdict


CORE = ("id", "period", "clock", "home", "away", "team", "side", "event", "sog", "goals", "player", "goalie", "empty")
SCORING = (*CORE, "pre_home", "pre_away")
NORMALIZED = ("event_id", "period", "time_seconds", "home", "away", "team", "side", "event",
              "sog", "goals", "player_id", "goalie_id", "empty_net")


def as_id(value):
    return value if isinstance(value, int) and value > 0 else None


def signature(row, fields):
    return tuple(as_id(row.get(key)) if key in {"player", "goalie", "player_id", "goalie_id"} else row.get(key) for key in fields)


def source_reference(row):
    return (row.get("source"), row.get("row_no"), row.get("shot_id"), row.get("id"))


def resolve_number(rows):
    """События с одинаковым номером различаем по отрезку игры и секунде."""
    signatures = defaultdict(list)
    for row in rows:
        signatures[signature(row, SCORING)].append(row)
    distinct = [group[0] for group in signatures.values()]
    if len(distinct) <= 1:
        status = "EQUIVALENT_COPY" if len(rows) > 1 else "UNIQUE"
    else:
        periods_and_times = {(row["period"], row["clock"]) for row in distinct}
        status = ("DISTINCT_REUSED_NUMBER" if len(periods_and_times) == len(distinct)
                  and all(p is not None and t is not None for p, t in periods_and_times) else "UNRESOLVED_CONFLICT")
    return distinct, signatures, status


def coherent(row, teams, regular):
    home, away = teams
    if (home is None or away is None or row["home"] != home or row["away"] != away
            or row["side"] not in ("HOME", "AWAY") or row["team"] != (home if row["side"] == "HOME" else away)):
        return False
    p, t = row["period"], row["clock"]
    if not isinstance(p, int) or p < 1 or not isinstance(t, int) or t < 0:
        return False
    if p <= 3 and not 1200 * (p - 1) <= t <= 1200 * p:
        return False
    if p == 4 and regular and not 3600 <= t <= 3900:
        return False
    if regular and row["playoff"] != 0 or not isinstance(row["id"], int) or row["id"] < 0:
        return False
    return p >= 5 and regular or EVENT_TYPES.get(row["event"]) == (row["sog"], row["goals"])


def score_chain(rows, teams, initial=None):
    """Предсобытийный счёт не включает результат самой записи."""
    expected = initial
    first = None
    gaps = 0
    goals = []
    for r in rows:
        before = (r["pre_home"], r["pre_away"])
        if any(v is None or v < 0 for v in before):
            gaps += 1
            expected = None
            continue
        if first is None:
            first = before
        if expected is not None and before != expected:
            gaps += 1
        home_goal = int(r["goals"] == 1 and r["team"] == teams[0])
        away_goal = int(r["goals"] == 1 and r["team"] == teams[1])
        expected = (before[0] + home_goal, before[1] + away_goal)
        if home_goal or away_goal:
            goals.append(r)
    return dict(first=first, end=expected, gaps=gaps, goals=goals)


def summarize_events(rows, old_rows, teams, regular, archive_preferred=True):
    groups = defaultdict(list)
    counts = Counter()
    exceptions = []
    uncertain_periods = set()
    seen_periods = {row["period"] for row in rows if row["period"] is not None}
    archive = [r for r in rows if "shots_2007-2025" in r["source"]]
    yearly = [r for r in rows if "shots_2007-2025" not in r["source"]]
    overlap = bool(yearly and yearly[0]["season"] == 2025 and archive_preferred)
    primary = archive if overlap else rows
    counts.update(raw=len(rows), archive_rows=len(archive), annual_rows=len(yearly))
    if overlap:
        before = Counter(signature(row, SCORING) for row in archive)
        shadow = Counter(signature(row, SCORING) for row in yearly)
        counts["overlap_identical"] = sum((before & shadow).values())
        counts["overlap_archive_only"] = sum((before - shadow).values())
        counts["overlap_annual_only"] = sum((shadow - before).values())
        counts["shadow_excluded"] = len(yearly)
        if before != shadow:
            difference = set(before - shadow) | set(shadow - before)
            uncertain_periods.update(key[1] for key in difference)
            exceptions.append(("OVERLAP_PAYLOAD_CONFLICT", [source_reference(r) for r in rows
                                                           if signature(r, SCORING) in difference]))
    chosen = []
    for row in primary:
        groups[row["id"]].append(row)
    for number, group in groups.items():
        counts["number_keys"] += 1
        distinct, linked, status = resolve_number(group)
        counts["equivalent_copies"] += len(group) - len(linked)
        if status != "UNIQUE":
            counts[status] += 1
            exceptions.append((status, [source_reference(r) for r in group]))
        if status == "UNRESOLVED_CONFLICT":
            counts["unresolved_unique_rows"] += len(distinct)
            uncertain_periods.update(r["period"] for r in distinct)
            continue
        for item in distinct:
            if coherent(item, teams, regular):
                chosen.append(item)
            else:
                uncertain_periods.add(item["period"])
                counts["invalid_unique_rows"] += 1
                if counts["invalid_unique_rows"] <= 8:
                    exceptions.append(("INCOMPATIBLE_SIDE_TIME_OR_EVENT", [source_reference(item)]))
    counts["selected"] = len(chosen)
    if counts["raw"] != sum(counts[k] for k in ("shadow_excluded","equivalent_copies","unresolved_unique_rows",
                                                "invalid_unique_rows","selected")):
        raise RuntimeError("EVENT_IDENTITY_BALANCE_MISMATCH")
    current = Counter(signature(r, CORE) for r in chosen)
    normalized = Counter(signature(r, NORMALIZED) for r in old_rows)
    counts["normalized_rows"] = len(old_rows)
    counts["normalized_matched"] = sum((current & normalized).values())
    counts["new_event_keys_or_values"] = sum((current - normalized).values()) if rows else 0
    counts["old_keys_or_values_without_match"] = sum((normalized - current).values()) if rows else 0
    counts["comparison_available"] = int(bool(rows))
    if rows and (current != normalized):
        diff = set(current - normalized)
        prior = set(normalized - current)
        exceptions.append(("TARGET_RELEVANT_DIFFERENCE", dict(
            new=[source_reference(row) for row in chosen if signature(row, CORE) in diff][:8],
            old=[(r["source_id"], r["source_row"], r["event_id"])
                 for r in old_rows if signature(r, NORMALIZED) in prior][:8])))
    chosen.sort(key=lambda r: (r["period"], r["clock"], r["id"]))
    reg = [r for r in chosen if r["period"] <= 3]
    extra = [r for r in chosen if r["period"] == 4]
    so = [r for r in chosen if r["period"] == 5] if regular else []
    before_reg = score_chain(reg, teams, (0, 0))
    before_extra = score_chain(extra, teams)
    return dict(counts=dict(counts), exceptions=exceptions, reg=reg, extra=extra, so=so, seen=seen_periods,
                reliable_reg=bool(reg) and not ({None, 1, 2, 3} & uncertain_periods),
                reliable_extra=bool(extra) and not ({None, 4} & uncertain_periods),
                uncertain_periods=sorted(uncertain_periods,key=lambda v: -1 if v is None else v),
                reg_score=before_reg, extra_score=before_extra, raw_rows=len(rows), normalized_rows=len(old_rows))


def tallies(rows):
    totals = defaultdict(Counter)
    for r in rows:
        team, player = r["team"], as_id(r["player"])
        x = totals[team]
        for metric in ("sog", "goals"):
            if r[metric] == 1:
                x[metric] += 1
                x[metric, player] += 1
                x[metric, "empty"] += int(r["empty"] == 1)
    return totals


def explicit_author_is_known(tallies_side, metric):
    return tallies_side[metric, None] == 0


def observed_sog_zero(proven_coverage, no_unknown_author, count):
    if proven_coverage and no_unknown_author and count == 0:
        return 0
    return None


EVENT_TYPES = {"SHOT": (1, 0), "GOAL": (1, 1), "MISS": (0, 0), "BLOCKED_SHOT": (0, 0)}
