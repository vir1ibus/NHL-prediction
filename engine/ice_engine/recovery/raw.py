EXPECTED = {
    "allPlayersLookup.csv": 3400, "MoneyPuckDataDictionaryForPlayers.csv": 177,
    "MoneyPuck_Shot_Data_Dictionary.csv": 162,
    **{f"by_game/{family}_{suffix}.csv": rows
       for family, sizes in (("Skaters", (3650775, 236060, 9900)), ("Goalies", (217710, 13830, 570)),
                             ("Lines", (1240053, 83364, 3684)))
       for suffix, rows in zip(("2008_to_2024", "2025", "2026"), sizes)},
    **{f"by_season/{family}_{suffix}.csv": rows
       for family, sizes in (("skaters", (76655, 4700, 3195)), ("goalies", (8020, 490, 295)),
                             ("lines", (155355, 3006, 282)), ("teams", (2610, 160, 160)))
       for suffix, rows in zip(("2008_to_2024", "2025_2026", "2026_2027"), sizes)},
    "shots/shots_2007-2025.csv": 2079359, "shots/shots_2025.csv": 119271, "shots/shots_2026.csv": 5351,
}
ALIASES = {"L.A": "LAK", "N.J": "NJD", "S.J": "SJS", "T.B": "TBL"}
COMMON = {
    "season": "season", "gameId": "gid", "gameDate": "day", "playerTeam": "team", "opposingTeam": "opponent",
    "home_or_away": "side", "position": "position", "situation": "situation", "icetime": "toi",
}
MAP = {
    "skaters": COMMON | {
        "playerId": "player", "timeOnBench": "bench", "iceTimeRank": "rank", "shifts": "shifts",
        "I_F_shotsOnGoal": "sog", "I_F_goals": "goals", "I_F_savedShotsOnGoal": "saved",
        "I_F_missedShots": "miss", "I_F_blockedShotAttempts": "blocked",
        "I_F_unblockedShotAttempts": "unblocked", "I_F_shotAttempts": "attempts",
        "I_F_savedUnblockedShotAttempts": "saved_unblocked", "penalityMinutes": "pim", "penaltyMinutes": "pim",
        "I_F_oZoneShiftStarts": "oz", "I_F_dZoneShiftStarts": "dz", "I_F_neutralZoneShiftStarts": "nz",
        "I_F_flyShiftStarts": "fly", "OnIce_F_shotAttempts": "on_for", "OnIce_A_shotAttempts": "on_against",
        "OffIce_F_shotAttempts": "off_for", "OffIce_A_shotAttempts": "off_against",
    },
    "goalies": COMMON | {"playerId": "player", "ongoal": "sog", "goals": "goals"},
    "lines": COMMON | {"lineId": "line", "iceTimeRank": "rank"},
    "shots": {
        "season": "season", "game_id": "gid", "id": "id", "shotID": "shot_id", "isPlayoffGame": "playoff",
        "homeTeamCode": "home", "awayTeamCode": "away", "teamCode": "team", "team": "side",
        "period": "period", "time": "clock", "event": "event", "shotWasOnGoal": "sog", "goal": "goals",
        "shooterPlayerId": "player", "goalieIdForShot": "goalie", "shotOnEmptyNet": "empty",
        "homeTeamGoals": "pre_home", "awayTeamGoals": "pre_away", "homeTeamWon": "home_won",
        "homeSkatersOnIce": "home_skaters", "awaySkatersOnIce": "away_skaters", "shotType": "shot_type",
        "xCord": "x", "yCord": "y",
    },
}
TEXT = set("day team opponent side position situation line home away event shot_type x y".split())
REQUIRED = {
    "skaters": set("season gid team player situation toi sog goals".split()),
    "goalies": set("season gid team player situation toi sog goals".split()),
    "lines": set("season gid team line situation toi".split()),
    "shots": set("season gid id period clock event sog goals team".split()),
}


def integer(value):
    if value in ("", "NA", "NaN", "nan", "NULL", "None"):
        return None
    if value.endswith(".0"):
        value = value[:-2]
    elif "." in value:
        integer_part, _, fraction = value.partition(".")
        if fraction and fraction.strip("0") == "":
            value = integer_part
    return int(value)


def club(value):
    return ALIASES.get(value, value) or None


def event_game(season, short):
    if type(season) is not int or not 1900 <= season <= 2099 or type(short) is not int or not 10000 <= short < 1000000:
        raise ValueError("INVALID_SHORT_GAME_ID")
    return season * 1_000_000 + short


def immutable_snapshot(path):
    info = path.stat()
    return info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino


def indexes(header, family):
    names = MAP[family]
    positions = {}
    for i, name in enumerate(header):
        if name in names:
            key = names[name]
            if key in positions and key != "pim":
                raise ValueError(f"AMBIGUOUS_CSV_HEADER. {name}")
            positions.setdefault(key, i)
    if not REQUIRED[family] <= set(positions):
        missing = sorted(REQUIRED[family] - set(positions))
        raise ValueError(f"RAW_REQUIRED_FIELDS_MISSING. {family} {missing}")
    return positions


def normalize(values, family, names, bad):
    result = {}
    for key, value in zip(names, values):
        if key in TEXT:
            if key in {"team", "opponent", "home", "away"}:
                value = club(value)
            elif key in {"side", "position", "event"}:
                value = value.upper() or None
            elif key == "day" and len(value) == 8 and value.isdigit():
                value = f"{value[:4]}-{value[4:6]}-{value[6:]}"
            else:
                value = value or None
        else:
            try:
                value = integer(value)
            except ValueError:
                bad[key] += 1
                value = None
        result[key] = value
    year, game_id = result.get("season"), result.get("gid")
    if family == "shots":
        try:
            result["gid"] = event_game(year, game_id)
        except ValueError:
            result["gid"] = None
    elif type(game_id) is not int or game_id // 1_000_000 != year or game_id < 1900000000:
        result["gid"] = None
    return result
