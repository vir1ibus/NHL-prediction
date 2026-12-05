from collections import Counter, defaultdict, deque
from contextlib import closing
from math import sqrt

from ice_engine.baselines.storage import unpacked
from ice_engine.core.files import digest
from ice_engine.individual.contract import FIT_SPLITS
from ice_engine.individual.contract import PI_SETTINGS as CONVERSION
from ice_engine.individual.contract import RATE_SETTINGS as RATE
from ice_engine.individual.parent import check
from ice_engine.recovery.store import reader


def shrink(s,t,prior,tau):
    return 3600*(s+prior*tau/3600)/(t+tau) if t+tau else prior


class Rate:
    def __init__(self,data=None):
        d=data or {}
        self.player={int(k):deque(xs,maxlen=RATE["window"]) for k,xs in d.get("player",{}).items()}
        self.role=defaultdict(lambda:[0,0,0],d.get("role",{}))
        self.club=defaultdict(lambda:[0,0],d.get("club",{}))

    def seal(self):
        return dict(player={str(k):list(xs) for k,xs in self.player.items()},role=dict(self.role),club=dict(self.club))

    def add(self,record):
        sides=record["sides"]
        for pos,(team,total,persons) in enumerate(sides):
            away=sides[1-pos][0]
            if total is not None:
                for key in (f"for/{team}/{pos}",f"against/{away}/{1-pos}",f"league/{pos}"):
                    entry=self.club[key]
                    entry[0]+=total
                    entry[1]+=1
            for key,role,s,t in persons:
                self.player.setdefault(key,deque(maxlen=RATE["window"])).append([s,t])
                for group in (role,"ALL"):
                    slot=self.role[group]
                    slot[0]+=s
                    slot[1]+=t
                    slot[2]+=1

    def rates(self,role):
        s0,t0,_=self.role.get("ALL",[0,0,0])
        league=shrink(s0,t0,RATE["cold_rates"]["U"],RATE["role_prior_seconds"])
        s,t,n=self.role.get(role,[0,0,0])
        base=league if t0 else RATE["cold_rates"][role]
        pi=shrink(s,t,base,RATE["role_prior_seconds"])
        src="ROLE" if t else "LEAGUE" if t0 else "COLD"
        return max(pi,RATE["positive_min_per60"]),src,n

    def conditional(self,key,role):
        groups=self.player.get(key,())
        s=sum(k[0] for k in groups)
        t=sum(k[1] for k in groups)
        prior,origin,total=self.rates(role)
        return [max(RATE["positive_min_per60"],shrink(s,t,prior,RATE["tau_seconds"])),
                s*3600/t if t else prior,s,t,len(groups),prior,origin,total]

    def home_context(self,team,other,venue):
        league_total,league_games=self.club.get(f"league/{venue}",[0,0])
        group=(league_total+30*10)/(league_games+10)
        a,n_a=self.club.get(f"for/{team}/{venue}",[0,0])
        b,n_b=self.club.get(f"against/{other}/{1-venue}",[0,0])
        previous=RATE["context"]["prior_games"]
        own=(a+group*previous)/(n_a+previous)
        opp=(b+group*previous)/(n_b+previous)
        ratio=sqrt(own*opp)/group
        f=max(RATE["context"]["low"],min(RATE["context"]["high"],ratio))**RATE["context"]["exponent"]
        return [f,n_a,n_b,group]

    def freeze(self,frame):
        sides=[]
        for venue,(team,pool,people) in enumerate(frame["sides"]):
            other=frame["sides"][1-venue][0]
            nodes=[[p,role,*self.conditional(p,role)] for p,role in people]
            sides.append(dict(team=team,pool=pool,nodes=nodes,anonymous={r:self.rates(r)[0] for r in ("F","D")},
                              context=self.home_context(team,other,venue)))
        return sides


def pool(goals,shots,centre,kappa):
    if not (0<=goals<=shots and 0<=centre<=1 and kappa>0):
        raise ValueError("INVALID_CONVERSION_TRIALS")
    return (goals+kappa*centre)/(shots+kappa)


class Conversion:
    def __init__(self,data=None):
        d=data or {}
        self.player={int(k):deque(v,maxlen=CONVERSION["window"]) for k,v in d.get("player",{}).items()}
        self.role=defaultdict(lambda:[0,0,0],d.get("role",{}))

    def seal(self):
        return dict(player={str(k):list(v) for k,v in self.player.items()},role=dict(self.role))

    def add(self,record):
        for _,persons in record["sides"]:
            for key,role,s,g in persons:
                self.player.setdefault(key,deque(maxlen=CONVERSION["window"])).append([s,g])
                for group in (role,"ALL"):
                    r=self.role[group]
                    r[0]+=s
                    r[1]+=g
                    r[2]+=1

    def prior(self,role):
        s,g,n=self.role.get("ALL",[0,0,0])
        league=pool(g,s,CONVERSION["cold"],CONVERSION["role_prior_shots"])
        rs,rg,rn=self.role.get(role,[0,0,0])
        return pool(rg,rs,league,CONVERSION["role_prior_shots"]),("ROLE" if rs else "LEAGUE" if s else "COLD"),rs

    def person(self,key,role):
        past=self.player.get(key,())
        s=sum(x[0] for x in past)
        g=sum(x[1] for x in past)
        prior,source,role_shots=self.prior(role)
        return [pool(g,s,prior,CONVERSION["kappa"]),s,g,len(past),prior,source,role_shots]

    def freeze(self,frame):
        return [dict(team=team,pool=key,nodes=[[p,*self.person(p,role)] for p,role in people],
                     anonymous={r:self.prior(r)[0] for r in ("F","D")})
                for team,key,people in frame["sides"]]


def count(value):
    return type(value) is int and value>=0


def rate_row(player,role,shot,clock):
    return [player,role,shot,clock] if type(clock) is int and 0<clock<=3600 and count(shot) else None


def conversion_row(player,role,shot,goals):
    if not (count(shot) and count(goals)):
        return None
    check(goals<=shot,"INVALID_PAST_SHOTS_AND_GOALS_PAIR")
    return [player,role,shot,goals]


CLASSES={"rate_obs":Rate,"pi_obs":Conversion}


def initial(version):
    return digest([version,"NO_PRIOR_DATA"])


def advance(prefix,day,sha):
    return digest([prefix,day,sha])


class History:
    def __init__(self,kind,version,prior=None):
        self.params=CLASSES[kind](prior["data"] if prior else None)
        self.prefix=prior["prefix"] if prior else initial(version)
        self.latest=prior["latest"] if prior else None
        self.counts=Counter(prior["counts"] if prior else {})
        self.kind,self.version=kind,version

    def seal(self):
        return dict(data=self.params.seal(),prefix=self.prefix,latest=self.latest,counts=dict(self.counts))

    def update(self,day,rows,expected=None,*,allowed_roles=FIT_SPLITS):
        check(self.latest is None or self.latest<day,"INDIVIDUAL_HISTORY_NOT_CHRONOLOGICAL")
        trace=[]
        for d,game_id,sha,doc in rows:
            check(d==day and doc["split"] in allowed_roles,"INDIVIDUAL_FORBIDDEN_HISTORY_RECORD")
            self.params.add(doc)
            self.counts.update(games=1,actor_rows=sum(len(side[-1]) for side in doc["sides"]))
            trace.append([game_id,sha,doc["split"]])
        if trace:
            fingerprint=digest(trace)
            check(expected is None or fingerprint==expected,"INDIVIDUAL_MEASURED_HISTORY_INPUT_CHANGED")
            self.prefix=advance(self.prefix,day,fingerprint)
            self.latest=day

    def freeze(self,row,sha):
        day=row["day"]
        check(self.latest is None or self.latest<day,"INDIVIDUAL_CURRENT_FACT_IN_FORECAST")
        return dict(id=row["id"],day=day,season=row["year"],split=row["split"],fit_version=self.version,
                    fit_prefix=self.prefix,feature=row["feature"],frame_sha256=sha,
                    train_end_exclusive=day,last_read_date=self.latest,measured=dict(self.counts),
                    sides=self.params.freeze(row))


def read_state(path):
    if path is None:
        return None
    with closing(reader(path)) as db:
        row=db.execute("SELECT sha256,body FROM state WHERE id=1").fetchone()
        return unpacked(row[1],row[0])
