import hashlib
import json
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, timedelta

from ice_engine.core.files import digest, json_bytes

COMPLETED = {"FINAL_ATTESTED", "RECONSTRUCTED_SUPPORTED"}
CALENDAR_FIELDS = ("game_id", "game_date", "season", "home", "away")


@dataclass(frozen=True)
class CalendarKey:
    game_id: int
    game_date: str
    season: int
    home: str
    away: str

    @classmethod
    def from_input(cls, fields):
        if set(fields) != set(CALENDAR_FIELDS):
            extra = set(fields).difference(CALENDAR_FIELDS)
            raise ValueError(f"FORBIDDEN_PREGAME_COLUMNS. Лишние или недостающие поля. {sorted(extra)}")
        date.fromisoformat(fields["game_date"])
        return cls(**fields)


WINDOWS = (5, 10, 20)
TEAM_FIELDS = ("matches", "known_sog_pairs", "sog_for", "sog_against", "mean_sog_for", "mean_sog_against",
               "known_goal_pairs", "goals_for", "goals_against", "mean_goals_for", "mean_goals_against")
POSITIONS = {"C", "L", "R", "D", "F", "LW", "RW", "LD", "RD"}
POSITIVE = {"PLAYED_REGULATION_CONFIRMED", "PLAYED_GAME_CONFIRMED"}


def value(row, name, mask):
    field = row.get(name)
    if row.get(mask) != 1:
        return None
    if type(field) is not int or field < 0:
        raise ValueError(f"INVALID_PARENT_TARGET. {row.get('game_id')} {name}")
    return field


def ratio(numerator, denominator, scale=1):
    return scale * numerator / denominator if numerator is not None and denominator else None


def presence(seq):
    return sum(1 << i for i, item in enumerate(seq) if item is not None)


def player_windows(rows):
    acc = [0] * 13
    outputs = []
    for i, row in enumerate(reversed(rows), 1):
        sog, goals, toi = row[4:7]
        acc[0] += 1
        if sog is not None:
            acc[1] += 1
            acc[2] += sog
        if goals is not None:
            acc[3] += 1
            acc[4] += goals
        if toi is not None:
            acc[5] += 1
            acc[6] += toi
        if sog is not None and toi is not None and toi > 0:
            acc[7] += 1
            acc[8] += sog
            acc[9] += toi
        if goals is not None and sog is not None:
            acc[10] += 1
            acc[11] += goals
            acc[12] += sog
        if i in WINDOWS:
            outputs.append(_player_values(acc))
    while len(outputs) < len(WINDOWS):
        outputs.append(_player_values(acc))
    return outputs


def _player_values(acc):
    n, ns, s, ng, g, nt, t, nj, js, jt, nk, kg, ks = acc
    return (n, ns, s if ns else None, ng, g if ng else None, nt, t if nt else None,
            ratio(t, 60 * nt), nj, js if nj else None, jt if nj else None, ratio(js, jt, 3600),
            nk, kg if nk else None, ks if nk else None, ratio(kg, ks))


def team_windows(rows):
    values = []
    for length in WINDOWS:
        window = rows[-length:]
        sog = [(r[3], r[4]) for r in window if r[3] is not None and r[4] is not None]
        goals = [(r[5], r[6]) for r in window if r[5] is not None and r[6] is not None]
        sf, sa = (sum(r[0] for r in sog), sum(r[1] for r in sog)) if sog else (None, None)
        gf, ga = (sum(r[0] for r in goals), sum(r[1] for r in goals)) if goals else (None, None)
        values.append((len(window), len(sog), sf, sa, ratio(sf, len(sog)), ratio(sa, len(sog)),
                       len(goals), gf, ga, ratio(gf, len(goals)), ratio(ga, len(goals))))
    return values


def snapshot_row(game, level, team, entity, payload, meta, lineage, max_date):
    if max_date is not None and max_date >= game.game_date:
        raise RuntimeError(f"LOOKAHEAD. {game.game_id} {max_date} >= {game.game_date}")
    masks = {key: [presence(row) for row in series] for key, series in payload.items()}
    masks["meta"] = presence(meta)
    return dict(game_id=game.game_id, level=level, team_id=team, entity_id=entity, as_of_date=game.game_date,
                max_history_date=max_date, values=payload, meta=meta, masks=masks, lineage=lineage)


@dataclass
class FrozenGame:
    game: CalendarKey
    pools: dict
    sides: dict
    snapshots: list

    def logical(self):
        return dict(game_id=self.game.game_id, pools=self.pools, sides=self.sides, snapshots=self.snapshots)

    @property
    def sha256(self):
        return digest(self.logical())


class History:
    def __init__(self, settings):
        self.settings = settings
        self.players = {}
        self.player_club = {}
        self.player_counts = {}
        self.club_counts = {}
        self.last = {}
        self.teams = {}
        self.team_memberships = {}
        self.last_pools = {}
        self.max_history_date = None
        self.watermark = None
        self.conflicts = Counter()

    def seal(self):
        doc = {key: getattr(self, key) for key in ("players", "player_club", "player_counts", "club_counts", "last",
               "teams", "team_memberships", "last_pools", "max_history_date", "watermark", "conflicts")}
        raw = json_bytes(doc)
        return zlib.compress(raw, level=1), hashlib.sha256(raw).hexdigest()

    @classmethod
    def restore(cls, settings, blob, checksum):
        raw = zlib.decompress(blob)
        if hashlib.sha256(raw).hexdigest() != checksum:
            raise RuntimeError("CHECKPOINT_HASH_MISMATCH. Историческое состояние повреждено.")
        doc = json.loads(raw)
        state = cls(settings)
        for key, value_ in doc.items():
            setattr(state, key, Counter(value_) if key == "conflicts" else value_)
        return state

    def freeze(self, game):
        if not isinstance(game, CalendarKey):
            game = CalendarKey.from_input(game)
        day = date.fromisoformat(game.game_date)
        if self.watermark and self.watermark >= game.game_date:
            raise RuntimeError(f"LOOKAHEAD. Состояние обновлено до {self.watermark} для даты {game.game_date}.")
        pools, sides, features = {}, {}, []
        for team, opponent in ((game.home, game.away), (game.away, game.home)):
            ids, excluded = self.candidate_pool(team, day)
            series, roles, short = [], Counter(), 0
            for identity, (latest, cause) in sorted(ids.items(), key=lambda pair: int(pair[0])):
                player_id = int(identity)
                club = f"{team}:{identity}"
                global_rows = self.players.get(identity, [])
                club_rows = self.player_club.get(club, [])
                pg = self.player_counts.get(identity, 0)
                is_short = pg < self.settings["short_history_appearances"]
                recent_role = latest[2][0] if len(latest[2]) == 1 else None
                roles[recent_role or "UNKNOWN"] += 1
                last_club = club_rows[-1][0] if club_rows else None
                short += int(is_short)
                prior_role = next((r[3] for r in reversed(club_rows) if r[0] < latest[0] and r[3]), None)
                role_shift = int(recent_role != prior_role) if recent_role and prior_role else None
                meta = (team, recent_role, latest[0], (day - date.fromisoformat(latest[0])).days,
                        pg, self.club_counts.get(club, 0),
                        (day - date.fromisoformat(last_club)).days if last_club else None, role_shift, int(is_short))
                lineage = {"player_games": [r[1] for r in reversed(global_rows)], "club_games": [r[1] for r in reversed(club_rows)],
                           "membership_games": latest[4]}
                features.append(snapshot_row(game, "PLAYER", team, str(player_id),
                    {"player": player_windows(global_rows), "club": player_windows(club_rows)}, meta, lineage, latest[0]))
                series.append(dict(player_id=player_id, last_observed_team=team, historical_role=recent_role,
                                   last_date=latest[0], inclusion_reason=cause, source_games=latest[4],
                                   role_status="KNOWN" if recent_role else "UNKNOWN_OR_CONFLICT"))
            ids_only = [row["player_id"] for row in series]
            pools[team] = series
            previous = self.last_pools.get(team)
            old = set(previous[1]) if previous else None
            sides[team] = dict(keys=ids_only, pool_sha256=digest(ids_only), count=len(ids_only), roles=dict(roles),
                               empty_state="NO_PAST_CANDIDATES" if not ids_only else "CANDIDATES_PRESENT",
                               excluded_conflicts=excluded, previous_date=previous[0] if previous else None)
            rows, opp = self.teams.get(team, []), self.teams.get(opponent, [])
            meetings = [r for r in rows if r[2] == opponent]
            found = rows[-1][0] if rows else None
            other_date = opp[-1][0] if opp else None
            max_date = max(filter(None, (found, other_date, previous[0] if previous else None)), default=None)
            days_since = (day - date.fromisoformat(found)).days if found else None
            meta = (found, days_since, max(0, days_since - 1) if days_since is not None else None, int(team == game.home), len(ids_only),
                    len(set(ids_only) - old) if old is not None else None,
                    len(old - set(ids_only)) if old is not None else None, short, ratio(short, len(ids_only)), len(meetings))
            lineage = {"team_games": [r[1] for r in reversed(rows)], "opponent_games": [r[1] for r in reversed(opp)],
                       "meetings": [r[1] for r in reversed(meetings)], "prior_pool_date": previous[0] if previous else None}
            features.append(snapshot_row(game, "TEAM", team, team,
                {"team": team_windows(rows), "opponent": team_windows(opp), "meetings": team_windows(meetings)},
                meta, lineage, max_date))
        home_history = self.teams.get(game.home, [])
        meetings = [r[1] for r in reversed(home_history) if r[2] == game.away]
        features.append(snapshot_row(game, "MATCH", "", str(game.game_id), {},
                                     (game.season, day.month, day.weekday(), len(meetings)),
                                     {"meetings": meetings}, max((r[0] for r in home_history if r[2] == game.away), default=None)))
        return FrozenGame(game, pools, sides, features)

    def candidate_pool(self, team, day):
        dates = self.team_memberships.get(team, [])
        earliest = (day - timedelta(days=self.settings["pool_days"])).isoformat()
        seen, conflicts = defaultdict(set), {}
        for i, (observed, _gid, players) in enumerate(reversed(dates)):
            if i >= self.settings["pool_last_team_games"] and observed < earliest:
                break
            for player in players:
                if i < self.settings["pool_last_team_games"]:
                    seen[player].add("TEAM_GAME_WINDOW")
                if observed >= earliest:
                    seen[player].add("CALENDAR_WINDOW")
        retained = {}
        for player, rules in seen.items():
            latest = self.last[player]
            if latest[1] == [team] and latest[3] == ["SKATER"]:
                retained[player] = latest, "+".join(sorted(rules))
            else:
                conflicts[player] = ("AMBIGUOUS_CLUB" if len(latest[1]) != 1 else "MORE_RECENT_OTHER_CLUB"
                                     if latest[1] != [team] else "LATEST_ROLE_NOT_SKATER")
        return retained, conflicts

    def update(self, day, frozen, actual, entries):
        if self.watermark and day <= self.watermark:
            raise RuntimeError("DATE_ALREADY_APPLIED. Нарушена последовательность порций.")
        latest, game_members = defaultdict(list), set()
        for game_id, out in sorted(actual.items()):
            game, split = entries[game_id]
            if (game["game_date"] != day or game["game_type"] != 2 or game["completion_status"] not in COMPLETED
                    or split in {"QUARANTINE", "UNASSIGNED", "FORECAST_ONLY"}):
                continue
            game_members.add(game_id)
            teams = {row["team_id"]: row for row in out["team_game_facts"]}
            players = defaultdict(list)
            for row in out["player_game_facts"]:
                if row["participation_status"] not in POSITIVE or row["team_id"] not in (game["home"], game["away"]):
                    continue
                identity, club = str(row["player_id"]), row["team_id"]
                position = row["position"] if row["position"] in POSITIONS else None
                role = row["role"]
                latest[identity].append((club, position, role, game_id))
                if role != "SKATER":
                    continue
                players[club].append(identity)
                record = (day, game_id, club, position, value(row, "sog_reg", "sog_mask"), value(row, "goals_reg", "goals_mask"),
                          value(row, "toi_reg_seconds", "toi_exact_mask"))
                ckey = f"{club}:{identity}"
                self._append(self.players, identity, record)
                self._append(self.player_club, ckey, record)
                self.player_counts[identity] = self.player_counts.get(identity, 0) + 1
                self.club_counts[ckey] = self.club_counts.get(ckey, 0) + 1
            for club, other in ((game["home"], game["away"]), (game["away"], game["home"])):
                own, enemy = teams.get(club, {}), teams.get(other, {})
                self._append(self.teams, club, (day, game_id, other, value(own,"sog_reg","sog_mask"),
                    value(enemy,"sog_reg","sog_mask"), value(own,"goals_reg","goals_mask"), value(enemy,"goals_reg","goals_mask")))
                trail = self.team_memberships.setdefault(club, [])
                trail.append((day, game_id, sorted(set(players[club]))))
                earliest = (date.fromisoformat(day) - timedelta(days=self.settings["pool_days"])).isoformat()
                while len(trail) > self.settings["pool_last_team_games"] and trail[0][0] < earliest:
                    trail.pop(0)
        for identity, observed in latest.items():
            teams = sorted({r[0] for r in observed})
            roles = sorted({r[2] for r in observed})
            positions = sorted({r[1] for r in observed if r[1]})
            if any(r[1] is None for r in observed):
                positions = []
            if len(teams) > 1 or len(roles) > 1:
                self.conflicts["ambiguous_club_or_role"] += 1
            elif (previous := self.last.get(identity)) and len(previous[1]) == 1 and previous[1] != teams:
                self.conflicts["club_changes"] += 1
            self.last[identity] = [day, teams, positions, roles, sorted({r[3] for r in observed})]
        for item in frozen:
            for club, info in item.sides.items():
                self.last_pools[club] = (day, info["keys"])
        if game_members:
            self.max_history_date = day
        self.watermark = day

    @staticmethod
    def _append(cache, key, record):
        window = cache.setdefault(key, [])
        window.append(record)
        if len(window) > WINDOWS[-1]:
            del window[0]
