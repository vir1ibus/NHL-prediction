def seconds(value):
    if not isinstance(value, str) or ":" not in value:
        return None
    minutes, sec = value.split(":", 1)
    if not minutes.isdecimal() or not sec.isdecimal() or not 0 <= int(sec) < 60:
        return None
    answer = 60*int(minutes)+int(sec)
    return answer if 0 <= answer <= 3900 else None


def intervals(rows, player, period):
    spans = []
    for r in rows:
        if r["playerId"] != player or r["typeCode"] != 517 or r["period"] != period:
            continue
        start, end = seconds(r["startTime"]), seconds(r["endTime"])
        if start is None or end is None or not 0 <= start <= end <= (300 if period == 4 else 1200):
            raise ValueError("Invalid shift interval")
        if end > start:
            spans.append((start, end))
    merged = []
    for a, b in sorted(spans):
        if merged and a <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(merged[-1][1], b)
        else:
            merged.append((a, b))
    return merged


def regulation_time(row, mp, ending, shifts, peers):
    full, player_id = row["timeOnIce"], row["playerId"]
    if ending == "REG":
        if mp and full is not None and mp["seconds"] == full and 0 <= full <= 3600:
            return full, "MP_ALL_VERIFIED"
        if full is not None and 0 <= full <= 3600:
            return full, "NHL_REG_REPAIR"
        return None, "INVALID_CLOCK"
    if not shifts or full is None:
        return None, "MISSING_P4_SHIFTS"
    try:
        spans = intervals(shifts, player_id, 4)
        if not spans and not any(intervals(shifts, peer["playerId"], 4) for peer in peers):
            return None, "INCOMPLETE_P4"
        seconds_60 = full - sum(b-a for a, b in spans)
    except ValueError:
        return None, "INVALID_P4"
    if not 0 <= seconds_60 <= 3600:
        return None, "INVALID_SUBTRACTION"
    return seconds_60, "NHL_FULL_MINUS_P4"
