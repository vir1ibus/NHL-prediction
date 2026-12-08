from math import exp
from ice_engine.forecast.allocation.geometry import FORBIDDEN, build
from ice_engine.source_archive import contract as sc
from ice_engine.team.parent import check


def profile(rec,g,game):
    arc,t1,_,_,_=rec.recipe(game)
    _,menu=arc.read_documents(g,sc.P0)
    sides=[]
    check(t1["date"]==game["date"] and t1["before"]<t1["date"],"R7_PREGAME_ROLE_CUTOFF")
    check(len(t1["sides"])==len(menu["flex"]["sides"])==2,"R7_BAD_PREGAME_SIDE_COUNT")
    for a,b in zip(t1["sides"],menu["flex"]["sides"],strict=True):
        keys=a["keys"]+list(sc.RESIDUALS)
        codes=build(b,keys).codes
        rows=b["named"]
        check(a["team"]==b["team"] and a["keys"]==[x[0] for x in rows] and
            len(a["roles"])==len(rows) and len(a["mu"])==len(rows)+2,"R7_PREGAME_PROFILE_COORDINATE_MISMATCH")
        found=[]
        for j,(player,source_role,role_index,_) in enumerate(rows):
            old=float(b["roles"][role_index]["pi"])
            role=a["roles"][j]
            role=role if role in ("F","D") else "U"
            check(0.<old<1. and type(player) is int and player>0 and source_role in ("F","D"),
                  "R7_PARENT_PI6_NAMED_FACTOR_MISMATCH")
            found.append([player,role,codes[j]!=FORBIDDEN,old,exp(a["mu"][j]) if a["mu"][j] is not None else None])
        sides.append(dict(team=a["team"],named=found,pi6_role_p=[x["pi"] for x in b["roles"]],
                          fixed_residual_factors=[list(x) for x in b["rare"]],keys=keys))
    return dict(game_id=g,date=game["date"],season=game["season"],coordinate=game["coordinate"],
                latest_parent_fact=t1["before"],source_component=t1["components"],sides=sides,read_outcomes=False)
