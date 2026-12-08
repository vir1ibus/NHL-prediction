import json
from collections import Counter, defaultdict, deque
from datetime import date as calendar_date

from ice_engine.core.files import digest
from ice_engine.forecast.ice_time.observations import role_of
from ice_engine.forecast.personal import kernel
from ice_engine.team.parent import check


def valid_integer(value):
    return type(value) is int and value>=0


def admit(game,actors):
    """Отбираем полевых игроков с известным числом бросков
    и голов за три периода. Время на льду может быть неизвестно."""
    clubs=defaultdict(set)
    for team,player_id,player_data in actors:
        if player_data["role"]=="SKATER":
            clubs[player_id].add(team)
    seen=set()
    accepted=[]
    counts=Counter(input_actor_rows=len(actors),calendar_games=1)
    for team,player_id,player_data in actors:
        key=team,player_id
        if key in seen:
            raise ValueError("R7_DUPLICATE_ACTOR_KEY")
        seen.add(key)
        if not game["history_allowed"]:
            flag="MATCH_NOT_ADMITTED_TO_HISTORY"
        elif team not in game["teams"]:
            flag="CONFLICTING_TEAM"
        elif player_data["role"]!="SKATER" or not valid_integer(player_id) or player_id==0:
            flag="NON_SKATER_OR_UNCONFIRMED_AUTHOR"
        elif len(clubs[player_id])!=1:
            flag="CONFLICTING_TEAM"
        elif any(player_data["counts"][key][1]=="CONFLICT" for key in ("sog","goals")):
            flag="CONFLICTING_SG"
        else:
            s,g=(player_data["counts"][key][0] for key in ("sog","goals"))
            if not valid_integer(s) or not valid_integer(g):
                flag="UNKNOWN_S_OR_G"
            elif g>s:
                flag="GOALS_EXCEED_SHOTS"
            else:
                role=role_of(player_data.get("position"))
                accepted.append([game["game_id"],team,player_id,role,s,g])
                counts.update(admitted_rows=1,S=s,G=g,exact_zero_S=int(s==0),roles_unknown=int(role=="U"),
                              added_without_exact_time=int(player_data.get("time",{}).get("reg") is None))
                flag="ADMITTED"
        counts[flag]+=1
    counts["admitted_games"]=int(bool(accepted))
    return sorted(accepted),counts


class Rolling:
    def __init__(self,state=None):
        self.days=deque()
        self.global_counts=[0,0]
        self.roles=defaultdict(lambda:[0,0])
        self.players=defaultdict(lambda:[0,0])
        self.last_club={}
        self.latest=None
        self.lower=None
        if state is not None:
            for d,values in state["days"]:
                self.append(d,values)
            self.latest=state["latest"]
            self.lower=state["lower"]
            self.last_club={int(p):v for p,v in state["clubs"].items()}

    def change(self,records,sign):
        for g,team,p,role,s,n in records:
            for a in (self.global_counts,self.roles[role],self.players[p]):
                a[0]+=sign*s
                a[1]+=sign*n

    def expire(self,year,day):
        lower=f"{year-3:04d}-09-01"
        check((self.latest is None or self.latest<day) and (self.lower is None or self.lower<=lower),
              "R7_WINDOW_NOT_STRICTLY_BEFORE_DATE")
        while self.days and self.days[0][0]<lower:
            _,values,_=self.days.popleft()
            self.change(values,-1)
        self.lower=lower

    def append(self,day,records):
        check(self.latest is None or self.latest<day,"R7_DUPLICATE_OR_FUTURE_HISTORY_DAY")
        self.latest=day
        self.change(records,1)
        if records:
            self.days.append((day,records,digest(records)))
            clubs=defaultdict(set)
            for _,team,p,*_ in records:
                clubs[p].add(team)
            self.last_club.update({p:[day,sorted(v)] for p,v in clubs.items()})

    def state(self):
        return dict(days=[[d,q] for d,q,_ in self.days],latest=self.latest,lower=self.lower,clubs=self.last_club)

    def anchor(self):
        return digest([[day,h] for day,_,h in self.days])

    def issue(self,profile,date,season_starts,taus):
        check(profile["date"]==date and (self.latest is None or self.latest<date),"R7_PREGAME_RATE_NOT_BEFORE_FACTS")
        sides=[]
        for side in profile["sides"]:
            players=[]
            for p,role,free,old,time in side["named"]:
                sg=self.players.get(p,[0,0])
                rg=self.roles[role] if role in ("F","D") else None
                league,role_p,_=kernel.rates(self.global_counts,rg,sg,float("inf"))
                pn=[kernel.rates(self.global_counts,rg,sg,t)[2] for t in taus]
                last=self.last_club.get(p)
                players.append(dict(player=p,role=role,free=free,pi6=old,role_p=role_p,league_p=league,personal=pn,
                    shots=sg[0],goals=sg[1],role_counts=list(rg) if rg is not None else None,expected_seconds=time,
                    role_source="ACCEPTED_PREGAME_T1_PROFILE" if role!="U" else "POOLED_RATE_FALLBACK",
                    moved=None if not last or len(last[1])!=1 else last[1][0]!=side["team"],
                    prior_club_date=last[0] if last else None,prior_club=last[1] if last else None))
            sides.append(dict(team=side["team"],players=players,keys=side["keys"]))
        return dict(game_id=profile["game_id"],date=date,season=profile["season"],coordinate=profile["coordinate"],
            profile_sha256=digest(profile),latest_fact=self.days[-1][0] if self.days else None,
            last_session=self.latest,first_day=self.lower,history_sha256=self.anchor(),league_counts=list(self.global_counts),
            taus=list(taus),first_30_days=(date_as_number(date)-date_as_number(season_starts[profile["season"]]))<30,
            sides=sides,actual_counts_used=False,pregame_role_max_date=profile["latest_parent_fact"])


def date_as_number(day):
    return calendar_date.fromisoformat(day).toordinal()


def actor_facts(db,games):
    gids=[g["game_id"] for g in games]
    n=",".join("?" for _ in gids)
    out=defaultdict(list)
    for g,t,p,raw in db.execute(f"SELECT game_id,team,player,details FROM actor_facts "
        f"WHERE game_id IN ({n}) ORDER BY game_id,team,player",gids):
        out[g].append((t,p,json.loads(raw)))
    return out
