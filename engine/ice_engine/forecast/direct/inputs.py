from collections import defaultdict
from datetime import date

from ice_engine.core.files import digest
from ice_engine.forecast.direct import contract as c
from ice_engine.forecast.history import contract as original
from ice_engine.forecast.ice_time import masks
from ice_engine.source_archive import contract as source
from ice_engine.source_archive.contract import RESIDUALS
from ice_engine.team.parent import check

SOG, GOALS, FULL, TEAM_SOG = "PLAYER_SOG", "PLAYER_GOALS", "FULL_SOG_MASK", "TEAM_SOG"
TARGETS = (SOG,GOALS,FULL,TEAM_SOG,"TEAM_GOALS",original.TIME,"TEAM_JOINT_SG","TEAM_GOAL_PAIR")


def feature_rows(issued, docs, team, coord, fixture, opening):
    day=fixture.day
    baseline=docs["baseline"]
    check(issued["date"]==day and issued["before"]<day and issued["cutoff"]<=day and
          baseline["max_history_date"]<day and baseline["parent_feature_max_history_date"]<day and
          baseline["history_cutoff_exclusive"]==day and team["max_history_day"]<day and team["cutoff"]<=day,
          "DIRECT_FUTURE_FEATURE_OR_MONTHLY_MODEL")
    measured=[]
    age=(date.fromisoformat(day)-date.fromisoformat(opening)).days
    teams=(fixture.home,fixture.away)
    values=team["mu"]
    for i,(clock,b0,roster,keys) in enumerate(zip(issued["sides"],baseline["teams"],docs["roster_scenarios"]["sides"],
                                             coord["sides"],strict=True)):
        named=keys["named"]
        check(named==clock["keys"]==[p[0] for p in b0["players"]] and
              teams[i]==keys["team"]==clock["team"]==b0["team"]==roster["team"] and
              keys["residuals"]==list(source.RESIDUALS),"DIRECT_FEATURE_COORDINATE_JOIN")
        inclusion=[0.]*len(named)
        d=roster["denominator"]
        check(d>0 and sum(w for _,w in roster["rosters"])==d,"DIRECT_INVALID_ROSTER_WEIGHTS")
        for members,w in roster["rosters"]:
            for k in members:
                if 0<=k<len(named):
                    inclusion[k]+=w/d
        for j,key in enumerate(named):
            prior=clock["features"][j]
            x=[b0["players"][j][2],clock["rates"][j],clock["mu"][j],*prior,
               inclusion[j],clock["roles"][j]=="D",i==0,values[i],values[1-i],age]
            check(len(x)==len(c.FEATURES)==25 and (prior[10] is None or prior[10]>=1),"DIRECT_FEATURE_SCHEMA_CHANGED")
            measured.append([i,key,x])
    cutoff=dict(baseline=baseline["max_history_date"],features=baseline["parent_feature_max_history_date"],
                clock=issued["before"],clock_fit=issued["cutoff"],team=team["max_history_day"],team_fit=team["cutoff"])
    return measured,cutoff


def outer_groups(doc):
    v=doc["v2"]
    prior,new=defaultdict(list),defaultdict(list)
    old=v["legacy"]
    people={(r["team"],r["player"]):r for r in v["actors"]}
    support_goals=all(a["goals"] is not None for a in doc["actual"]["sides"])
    candidates=[]
    for i,(actual,facts) in enumerate(zip(doc["actual"]["sides"],v["sides"],strict=True)):
        team=actual["team"]
        partial=old["partial"].get(team)
        keys=[p[0] for p in actual["players"]]+list(source.RESIDUALS)
        if old["exact_vector"] is not None:
            prior[FULL].extend([i,k,y] for k,y in zip(keys,old["exact_vector"][i],strict=True))
        for j,player_data in enumerate(actual["players"]):
            p=player_data[0]
            hit=people.get((team,p),{})
            for field,t,index,defined in (("S",SOG,1,old["exact_vector"] is not None),("G",GOALS,2,support_goals)):
                y0=player_data[index] if defined else None
                if y0 is not None:
                    prior[t].append([i,p,y0])
                y=hit.get(field)
                if y is None and not hit.get("duplicate_team") and hit.get(field+"_status")!="CONFLICT":
                    if field=="S" and partial and partial[j] is not None:
                        y=partial[j]
                    if field=="G" and y0 is not None and hit.get("kind") in ("UNOBSERVED","HISTORICAL_ONLY",None):
                        y=y0
                if y is not None:
                    new[t].append([i,p,y])
        projections={k:y for side,k,y in new[SOG] if side==i}
        for j,k in enumerate(source.RESIDUALS,len(keys)-4):
            y=partial[j] if partial else None
            if y is None and k=="UNKNOWN_AUTHOR":
                y=facts["unknown_author"].get("sog")
            if y is not None:
                projections[k]=y
        candidates.append([[i,k,projections[k]] for k in keys] if set(keys)==set(projections) and
                          sum(projections.values())==facts["N"] else None)
        for k,t in (("N",TEAM_SOG),("G","TEAM_GOALS")):
            if None not in old[k]:
                prior[t].append([i,"TEAM",old[k][i]])
            if facts[k] is not None:
                new[t].append([i,"TEAM",facts[k]])
        new[original.TIME].extend([i,p,a["T"]] for (club,p),a in people.items() if club==team and a["T"])
    if None not in candidates:
        new[FULL]=candidates[0]+candidates[1]
    for group in (prior,new):
        if len(group["TEAM_GOALS"])==2:
            group["TEAM_GOAL_PAIR"]=group["TEAM_GOALS"]
        if len(group["TEAM_GOALS"])==len(group[TEAM_SOG])==2:
            group["TEAM_JOINT_SG"]=[[i,a,y] for t,a in ((TEAM_SOG,"SOG"),("TEAM_GOALS","G")) for i,_,y in group[t]]
    return {k:(masks.atomic if k in (FULL,"TEAM_GOAL_PAIR","TEAM_JOINT_SG") else masks.intersect)(prior[k],new[k])
            for k in TARGETS}


def coordinates(doc):
    coord=doc["coordinates"]
    named=[s["named"] for s in coord["sides"]]
    order=[s["team"] for s in coord["sides"]]
    check(len(order)==2 and len(set(order))==2 and
          named==[s["keys"] for s in doc["t1"]["sides"]]==
          [[p[0] for p in s["players"]] for s in doc["docs"]["baseline"]["teams"]] and
          order==[s["team"] for s in doc["t1"]["sides"]] and
          all(s["residuals"]==list(RESIDUALS) for s in coord["sides"]) and
          coord["id"]==digest([doc["game_id"],doc["date"],coord["sides"]]),
          "DIRECT_RELEASE_COORDINATE_HASH_MISMATCH")
    return coord["id"]
