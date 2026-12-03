from collections import Counter, deque
from contextlib import closing
from datetime import date
from math import exp, fsum, sqrt
from ice_engine.baselines.storage import unpacked
from ice_engine.core.files import digest
from ice_engine.recovery.store import reader
from .contract import FIT_SPLITS, PRIORS, ROSTER, WINDOW
from .parent import check

SCHEMA = {n:("day TEXT,gid INTEGER,sha256 TEXT,body BLOB","day,gid") for n in ("time_allocation_parameters","roster_history")}


def beginning(version):
    # Сохраняем контрольную сумму опубликованного состава
    if version == "8fe2ef5e74c3c9f98d4ba1261f722cdbe119d36d75feb4c5779b855b01d5922b":
        return "b4a791f2e9dc6577d29a57d30d0dfb477347b4a0a56a67de580be62dd1b97273"
    return digest(["ROSTER_HISTORY",version,"EMPTY"])


def advance(prefix, day, key):
    return digest([prefix,day,key])


def history_mean(values, reserve):
    return (fsum(values)+5*reserve)/(len(values)+5)


def ownership(frame):
    sides=frame["sides"]
    disputed={p["id"] for p in sides[0]["players"]}&{p["id"] for p in sides[1]["players"]}
    result={}
    for player in sorted(disputed):
        candidates=[(side["team"],next(p for p in side["players"] if p["id"]==player)) for side in sides]
        support=[(p["last_date"],team) for team,p in candidates if p["last_team"]==team and p["last_date"]]
        support.sort(reverse=True)
        result[player]=support[0][1] if support and (len(support)==1 or support[0][0]>support[1][0]) else None
    return result


class History:
    def __init__(self, version, saved=None):
        self.version=version
        self.latest=None
        self.prefix=beginning(version)
        self.club={}
        self.outside={"F":[0,0],"D":[0,0]}
        self.player={}
        self.shapes=deque(maxlen=4*WINDOW)
        self.error={"F":[0,0.0],"D":[0,0.0]}
        self.rows=Counter()
        if saved is not None:
            check(saved["version"]==version,"TIME_HISTORY_CHECKPOINT_VERSION_MISMATCH")
            self.latest,self.prefix=saved["latest"],saved["prefix"]
            self.club={k:deque(v,maxlen=WINDOW) for k,v in saved["club"].items()}
            self.player={int(k):deque(v,maxlen=WINDOW) for k,v in saved["player"].items()}
            self.shapes=deque(saved["shapes"],maxlen=4*WINDOW)
            self.error,self.outside=saved["error"],saved["outside"]
            self.rows.update(saved["rows"])

    def seal(self):
        return dict(version=self.version,latest=self.latest,prefix=self.prefix,club={k:list(v) for k,v in self.club.items()},
                    player={str(k):list(v) for k,v in self.player.items()},shapes=list(self.shapes),error=self.error,
                    outside=self.outside,rows=dict(self.rows))

    def settings(self, team):
        prior=list(self.club.get(team,()))
        if len(prior)>=ROSTER["club_fallback_min"]:
            shape, source=prior,"CLUB"
        elif self.shapes:
            shape, source=list(self.shapes),"LEAGUE"
        else:
            shape, source=[],"COLD"
        representatives=Counter(tuple(v[2]) for v in shape)
        representatives[tuple(PRIORS["shape"])]+=PRIORS["shape_weight"]
        support=[[list(k),n] for k,n in sorted(representatives.items())]
        outside=[(self.outside[r][1]+5*PRIORS["outside_seconds"][i])/(self.outside[r][0]+5)
                 for i,r in enumerate(("F","D"))]
        return dict(shapes=support,source=source,source_games=[x[1] for x in shape],
                    max_shape_day=shape[-1][0] if shape else None,outside_seconds=outside,
                    dev_observations={r:self.error[r][0] for r in ("F","D")})

    def spreads(self):
        result=[]
        for i,r in enumerate(("F","D")):
            n, s=self.error[r]
            weight=PRIORS["spread_prior_observations"]
            prior=(PRIORS["error_seconds"][i]/PRIORS["typical_budget"])**2
            result.append(sqrt((s+weight*prior)/(n+weight)))
        return result

    def add_day(self, day, data, key=None, *, allowed_roles=FIT_SPLITS):
        check(self.latest is None or self.latest<day,"ROSTER_HISTORY_NOT_STRICTLY_CHRONOLOGICAL")
        data=list(data)
        seen=[[game_id,h,r["split"]] for _,game_id,h,r in data]
        if not data:
            return
        selected=digest(seen)
        check(key is None or selected==key,"ROSTER_DAILY_HISTORY_READ_MISMATCH")
        observed=[]
        for d,game_id,_,row in data:
            check(d==day==row["day"] and row["split"] in allowed_roles,
                  f"ROSTER_FORBIDDEN_TRAINING_FACT. {game_id}")
            self.rows["dated_games"]+=1
            for team,budget,shape,players in row["teams"]:
                if shape is not None:
                    loc=[history_mean(self.player.get(p,()),PRIORS["center_seconds"][int(role=="D")])
                         for p,role,_,_ in players]
                    scale=fsum(loc)
                    check(scale>0 and sum(p[2] for p in players)==budget,"ROSTER_ROSTER_HISTORY_BUDGET_WITNESS")
                    self.rows["recovered_rosters"]+=1
                    item=[day,game_id,shape]
                    self.club.setdefault(team,deque(maxlen=WINDOW)).append(item)
                    self.shapes.append(item)
                    for (p,role,actual,outside),model in zip(players,loc):
                        self.error[role][0]+=1
                        self.error[role][1]+=(actual/budget-model/scale)**2
                        self.rows["observed_share_errors"]+=1
                        if outside:
                            self.outside[role][0]+=1
                            self.outside[role][1]+=actual
                observed.extend(players)
        # Ошибки за один день считаем по истории игроков на начало дня
        for p,role,seconds,_ in observed:
            self.player.setdefault(p,deque(maxlen=WINDOW)).append(seconds)
            self.rows["exact_positive_skater_clocks"]+=1
        self.latest=day
        self.prefix=advance(self.prefix,day,selected)

    def freeze(self, frame):
        day=frame["day"]
        check(self.latest is None or self.latest<day,"ROSTER_CURRENT_FACT_IN_PREGAME_HISTORY")
        check(frame["max_feature_day"] is None or frame["max_feature_day"]<day,"ROSTER_CURRENT_FEATURE_IN_FORECAST")
        banned=ownership(frame)
        sides=[]
        for side in frame["sides"]:
            team=side["team"]
            rows=[]
            for p in side["players"]:
                h=p["history"]
                last=p["last_date"]
                if h["club_history"] and h["club_history"][0]==team:
                    last=h["club_history"][2]
                delta=(date.fromisoformat(day)-date.fromisoformat(last)).days if last else None
                check(delta is None or delta>0,"ROSTER_FUTURE_CLUB_MEMBERSHIP")
                mean=p["mean_seconds"]
                observed=min(WINDOW,len(h["club_games"]))
                freshness=exp(-delta/ROSTER["recency_days"]) if delta is not None else 0.0
                weight=0.20+(0.40+mean/1000)*(0.30+freshness)*(0.35+observed/WINDOW)
                allowed=p["id"] not in banned or banned[p["id"]]==team
                rows.append([p["id"],p["role"],"D" if p["role"]=="D" else "F",mean,weight,observed,delta,allowed])
            sides.append(dict(team=team,pool_sha256=side["pool_sha256"],nodes=rows,**self.settings(team)))
        return dict(id=frame["id"],day=day,year=frame["year"],split=frame["split"],
                    baseline_id=frame["baseline_id"],baseline_sha256=frame["baseline_sha256"],
                    feature=frame["feature"],pool_version=frame["pool_version"],pool_ownership={str(k):v for k,v in banned.items()},
                    max_feature_day=frame["max_feature_day"],latest_history=self.latest,
                    baseline_history_day=frame["baseline_history_day"],history_prefix=self.prefix,
                    history_counts=dict(self.rows),spread_fraction=self.spreads(),sides=sides)


def restore(path, version):
    if path is None:
        return History(version)
    with closing(reader(path)) as db:
        h,body=db.execute("SELECT sha256,body FROM state WHERE id=1").fetchone()
        return History(version,unpacked(body,h))
