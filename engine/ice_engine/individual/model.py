import numpy as np
from ice_engine.roster.scoring import rate as saved_rate
from .contract import IND, PF, RANDOM, RF, SHARED
from .law import Side
from .parent import check


def slot_values(seconds,rates,pi,rare):
    t=np.asarray(seconds,dtype=float)
    lam=t*np.asarray(rates)/3600
    g=lam*np.asarray(pi)
    ordinary=lam[:,:-2]
    ordinary_g=g[:,:-2]
    other=lam[:,-2:].sum(axis=1)
    other_g=g[:,-2:].sum(axis=1)
    rare_s=np.array([r[1] for r in rare])
    rare_g=rare_s*np.array([r[2] for r in rare])
    shot=np.column_stack([ordinary,other,np.broadcast_to(rare_s,(len(t),len(rare_s)))])
    goal=np.column_stack([ordinary_g,other_g,np.broadcast_to(rare_g,(len(t),len(rare_g)))])
    check(np.all(ordinary[t[:,:-2]==0]==0) and np.all(ordinary_g[t[:,:-2]==0]==0),
          "INDIVIDUAL_INACTIVE_SKATER_INTENSITY")
    return shot,goal


def vectors(t, r, p, old, method, mode=None):
    minutes,w,handles,sign=t.arrays(method in (RANDOM,SHARED,IND))
    if method==PF:
        rates=[saved_rate(x) for x in old["players"]]
        check(all(x is not None for x in rates),"INDIVIDUAL_MISSING_PARENT_RATE")
        rates=[x*3600 for x in rates]
    else:
        # Дополнительные варианты проверяем на отложенных частях выборки
        rates=[v[3] if mode=="UNSHRUNK" else v[2] for v in r["nodes"]]
        if mode=="CONTEXT":
            rates=[r["context"][0]*v for v in rates]
    rates.extend(r["anonymous"][k] for k in ("F","D"))
    if method in (PF,RF):
        goal_p=[x[3] for x in old["players"]]+[old["residuals"][0][2]]*2
    else:
        goal_p=[x[1] for x in p["nodes"]]+[p["anonymous"][k] for k in ("F","D")]
    shots,goals=slot_values(minutes,rates,goal_p,old["residuals"][1:])
    return Side(w,shots,goals,handles,sign)
