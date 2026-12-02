import json
import zlib
from collections import defaultdict, deque
from contextlib import closing
from hashlib import sha256
from math import sqrt

from ice_engine.core.files import digest, json_bytes

from .rules import ROLES
from .store import reader

WINDOWS = (5,10,20)
SITUATIONS = ("5on5","5on4","4on5","other")
ROLES_ORDERED = tuple(sorted(ROLES))


def location(values):
    n = len(values)
    if not n:
        return [0,None,None,None,None]
    total = sum(values)
    ordered = sorted(values)
    median = (ordered[(n-1)//2] + ordered[n//2])/2
    mean = total/n
    sd = sqrt(max(0,(sum(v*v for v in values)-total*mean)/(n-1))) if n>1 else None
    return [n,mean,sd,median,values[-1]]


def per_sixty(entries):
    """Entries содержит совместимые пары времени и личного счётчика."""
    samples = [(t,c) for t,c in entries if t is not None and t>0 and c is not None]
    total_time = sum(t for t,_ in samples)
    count = sum(c for _,c in samples)
    return [len(samples),total_time,count,3600*count/total_time if total_time else None]


def ratio(entries):
    samples = [(a,b) for a,b in entries if a is not None and b is not None and b>0]
    n = sum(a for a,_ in samples)
    d = sum(b for _,b in samples)
    return [len(samples),n,d,n/d if d else None]

PLAYER_FIELDS = (
    "full", "reg", "normalized", "role_rank", "reg_team_share", "full_team_share",
    "sog_full_per60","goals_full_per60","sog_reg_per60","goals_reg_per60","attempts_full_per60","misses_full_per60",
    "conversion_full","conversion_reg","situation_5on5","situation_5on4","situation_4on5","situation_other",
    "shift_count","shift_length","shift_starts","on_off_attempts",
)


def _personal_window(rows):
    if not rows:
        return None
    result = [location([r[i] for r in rows if r[i] is not None]) for i in range(2,8)]
    sources = ((2,8),(2,9),(3,10),(3,11),(2,17),(2,18))
    result.extend(per_sixty((r[t],r[c]) for r in rows) for t,c in sources)
    result.extend(ratio((r[g],r[s]) for r in rows) for g,s in ((9,8),(11,10)))
    for j in range(len(SITUATIONS)):
        values = [(r[12][j],r[2]) for r in rows]
        observed = [t[0] for t,_ in values if t[0] is not None]
        result.append([location(observed),sum(v>0 for v in observed),ratio((t[0],full) for t,full in values),
                       per_sixty((t[0],t[1]) for t,_ in values),per_sixty((t[0],t[2]) for t,_ in values)])
    result.append(location([r[13] for r in rows if r[13] is not None]))
    result.append(ratio((r[2],r[13]) for r in rows))
    result.append([ratio((r[14][i],r[13]) for r in rows if r[14] is not None) for i in range(4)])
    result.append([location([r[15][i] for r in rows if r[15] is not None]) for i in range(4)])
    return result


def _time_change(windows):
    result = []
    for index in (0,1,3,4,5):
        a,b = (windows[i][index][1] if windows[i] else None for i in (0,2))
        result.append(a-b if a is not None and b is not None else None)
    return result


def _history_share(value, base):
    return value/base if value is not None and base else None


class History:
    def __init__(self, state=None):
        state = state or {}
        self.day = state.get("day")
        self.players = {int(k):deque(v,maxlen=20) for k,v in state.get("players",{}).items()}
        self.clubs = { (k.split(":",1)[0],int(k.split(":",1)[1])):deque(v,maxlen=20)
                      for k,v in state.get("clubs",{}).items()}
        self.teams = {k:deque(v,maxlen=20) for k,v in state.get("teams",{}).items()}
        self.keeper = {k:deque(v,maxlen=20) for k,v in state.get("keepers",{}).items()}
        self.lines = {k:deque(v,maxlen=20) for k,v in state.get("lines",{}).items()}
        self.latest_team = {int(k):v for k,v in state.get("latest_team",{}).items()}
        self.player_cache, self.club_cache, self.team_cache = {}, {}, {}

    def pack(self):
        encoding = dict(day=self.day,players={str(k):list(v) for k,v in self.players.items()},
            clubs={f"{team}:{p}":list(v) for (team,p),v in self.clubs.items()},
            teams={k:list(v) for k,v in self.teams.items()},keepers={k:list(v) for k,v in self.keeper.items()},
            lines={k:list(v) for k,v in self.lines.items()},latest_team={str(k):v for k,v in self.latest_team.items()})
        raw = json_bytes(encoding)
        return zlib.compress(raw,1), sha256(raw).hexdigest()

    @staticmethod
    def restore(path, expected):
        if path is None:
            return History()
        with closing(reader(path)) as db:
            checkpoint, checksum = db.execute("SELECT checkpoint,sha256 FROM history_state").fetchone()
        raw = zlib.decompress(checkpoint)
        if sha256(raw).hexdigest() != checksum or checksum != expected:
            raise ValueError("HISTORY_CHECKPOINT_CHECKSUM_MISMATCH")
        return History(json.loads(raw))

    def remember(self, day, games):
        # Используем только матчи за дни, по которым завершён сбор данных
        if self.day is not None and day <= self.day:
            raise RuntimeError("HISTORY_DATE_NOT_INCREASING")
        appeared = defaultdict(set)
        for game in games:
            for t in game["skaters"]:
                appeared[t["player"]].add(t["team"])
        for game in games:
            teams = game["teams"]
            for team,r in teams.items():
                budget = r["budget"]
                base = [budget[k] for k in ("observed_full","observed_reg","protocol_full","protocol_reg","exact_reg","known_full","known_reg")]
                role = [budget["role_seconds"][k] for k in ROLES_ORDERED]
                sit = [budget["situation_seconds"].get(s) for s in SITUATIONS]
                record = [day,game["id"],base,role,sit,r["roster"]["covered"]]
                self.teams.setdefault(team,deque(maxlen=20)).append(record)
                keeper = r["goalie"]
                g_clock = keeper["time_sum"]
                max_t = max(keeper["times"],default=None)
                keeper_member = int(sum(t>0 for t in keeper["times"])>1)
                goalie_row = [day,game["id"],g_clock,keeper_member,max_t/g_clock if max_t is not None and g_clock else None,
                    keeper["sog"],keeper["goals"],keeper["n"]]
                self.keeper.setdefault(team,deque(maxlen=20)).append(goalie_row)
                team_lines = [v for v in game["lines"] if v[0]==team]
                self.lines.setdefault(team,deque(maxlen=20)).append([day,game["id"],[l[1:] for l in team_lines]])
                self.team_cache.pop(team,None)
            role_rank = defaultdict(list)
            for player in game["skaters"]:
                t = player["time"]
                if player["position"] in ROLES and t["full"] is not None and t["full"]>0:
                    role_rank[player["team"],player["position"]].append((t["full"],player["player"]))
            ranks = {}
            for (team,_),counts in role_rank.items():
                counts.sort(key=lambda p:(-p[0],p[1]))
                for i,(_,p) in enumerate(counts,1):
                    ranks[team,p] = i
            for record in game["skaters"]:
                t = record["time"]
                team,p = record["team"],record["player"]
                if t["full"] is None or t["full"]<=0 or record["position"] not in ROLES or len(appeared[p])>1:
                    continue
                b = teams[team]["budget"]
                a = record["aux"]
                value = [day,game["id"],t["full"],t["reg"],t["normalized"],a["raw_rank"] or ranks.get((team,p)),
                    _history_share(t["reg"], b["protocol_reg"] or b["exact_reg"]),_history_share(t["full"],b["protocol_full"]),
                    record["full_sog"],record["full_goals"],record["sog"][0],record["goals"][0],
                    [a["situations"][s] for s in SITUATIONS],a["shifts"],a["shift_starts"],a["on_off"],record["position"],
                    a["attempts"],a["misses"]]
                self.players.setdefault(p,deque(maxlen=20)).append(value)
                self.clubs.setdefault((team,p),deque(maxlen=20)).append(value)
                prior = self.latest_team.get(p)
                if prior is None or prior[0] != team:
                    since = day
                else:
                    since = prior[1]
                self.latest_team[p] = (team,since,day,record["position"])
                self.player_cache.pop(p,None)
                self.club_cache.pop((team,p),None)
        self.day = day

    def _player(self, p, team):
        previous = list(self.players.get(p,()))
        same = list(self.clubs.get((team,p),()))
        if p not in self.player_cache:
            self.player_cache[p] = [_personal_window(previous[-w:]) for w in WINDOWS]
        if (team,p) not in self.club_cache:
            self.club_cache[team,p] = self.player_cache[p] if previous==same else [_personal_window(same[-w:]) for w in WINDOWS]
        windows = self.player_cache[p]
        club = self.club_cache[team,p]
        last = self.latest_team.get(p)
        old_role = previous[-2][16] if len(previous)>1 else None
        new_role = previous[-1][16] if previous else None
        return dict(player=windows, club=club, role_change=_time_change(windows), recent_roles=[old_role,new_role],
                    club_history=last, max_source_date=previous[-1][0] if previous else None,
                    source_games=[r[1] for r in previous], club_source_games=[r[1] for r in same])

    def _team(self, team):
        if team in self.team_cache:
            return self.team_cache[team]
        data = list(self.teams.get(team,()))
        g = list(self.keeper.get(team,()))
        windows = []
        for w in WINDOWS:
            rows = data[-w:]
            goalies = g[-w:]
            clocks = [location([r[2][i] for r in rows if r[2][i] is not None]) for i in range(7)]
            roles = [ratio((r[3][i],r[2][2]) for r in rows) for i in range(len(ROLES_ORDERED))]
            sit = [location([r[4][i] for r in rows if r[4][i] is not None]) for i in range(len(SITUATIONS))]
            keeper = [location([r[i] for r in goalies if r[i] is not None]) for i in (2,3,4,5,6,7)]
            windows.append(dict(observed_and_protocol_budgets=clocks,role_share=roles,situations=sit,
                                complete_protocols=sum(r[5] for r in rows),goalies=keeper,
                                sog_against_per60=per_sixty((r[2],r[5]) for r in goalies),
                                goals_against_per60=per_sixty((r[2],r[6]) for r in goalies)))
        self.team_cache[team] = dict(windows=windows,source_games=[r[1] for r in data],max_source_date=data[-1][0] if data else None)
        return self.team_cache[team]

    def _lines(self, team, candidate_set):
        team_games = self.lines.get(team,())
        histories = defaultdict(dict)
        for date,game_id,rows in team_games:
            for lid,members,sec in rows:
                if set(members) <= candidate_set:
                    for p in members:
                        current = histories[p].get(game_id)
                        if current is None or sec>current[1] or sec==current[1] and lid<current[0]:
                            histories[p][game_id] = (lid,sec,date)
        keys = [r[1] for r in team_games]
        return {p:dict(windows=[location([prev[game_id][1] for game_id in keys[-w:] if game_id in prev]) for w in WINDOWS],
                       games=[game_id for game_id in keys if game_id in prev],
                       combinations=sorted({r[0] for r in prev.values()}),as_of_max=max(r[2] for r in prev.values()))
                for p,prev in histories.items()}

    def freeze(self, game, pool):
        day = game["as_of_date"]
        if self.day is not None and self.day >= day:
            raise RuntimeError("FUTURE_HISTORY_IN_FEATURES")
        teams = (game["home"],game["away"])
        registry, rows, seen_pools = [], [], {}
        pools = {team:[r for r in pool if r["team_id"]==team] for team in teams}
        for team in teams:
            choices = pools[team]
            hashes = {c["pool_sha256"] for c in choices}
            if len(hashes)>1:
                raise RuntimeError("PARENT_POOL_KEY_MISMATCH")
            pool_hash = next(iter(hashes),None)
            seen_pools[team] = pool_hash
            team_row = self._team(team)
            max_date = team_row["max_source_date"]
            rows.append(("TEAM",team,team,max_date,pool_hash,digest(team_row),team_row))
            line_h = self._lines(team,{c["player_id"] for c in choices})
            for c in choices:
                p = c["player_id"]
                personal = self._player(p,team)
                lines = line_h.get(p)
                max_date = max([d for d in (personal["max_source_date"],lines and lines["as_of_max"]) if d],default=None)
                personal = personal | dict(line_5on5=lines)
                rows.append(("PLAYER",team,str(p),max_date,pool_hash,None,personal))
        if any(row[3] is not None and row[3]>=day for row in rows):
            raise RuntimeError("HISTORICAL_SOURCE_DATE_VIOLATION")
        rows.sort(key=lambda x:(x[0],x[1],x[2]))
        stamp = digest([game["pregame_sha256"],seen_pools,[[r[0],r[1],r[2],r[3],r[-1]] for r in rows]])
        registry = (game["game_id"],day,game["split"],game["pregame_sha256"],seen_pools,stamp,self.day)
        return registry, rows
