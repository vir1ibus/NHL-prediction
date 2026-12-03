from collections import Counter
from fractions import Fraction
from math import lcm
import numpy as np
from ice_engine.core.files import digest
from .contract import FIXED, MAX_BUDGET, MAX_SLOT, RANDOM, RANDOM_METHOD, RESIDUALS, ROLE_CODES, ROSTER, SCHEMA
from .parent import check


def rng(*numbers):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(numbers)))


def proportional(budgets, expected):
    """Распределяем остаток между положительными позициями.
    При округлении отдаём приоритет наибольшим дробным частям."""
    b=np.asarray(budgets,dtype=np.int64)
    mean=np.asarray(expected,dtype=float)
    check(b.ndim==mean.ndim==1 and np.all(np.isfinite(mean)) and np.all(mean>0)
          and np.all(b>=len(mean)) and np.all(b<=len(mean)*MAX_SLOT),"INFEASIBLE_SLOT_BUDGET")
    if not len(mean):
        return np.empty((len(b),0),dtype=np.int16),np.empty((len(b),0))
    raw=b[:,None]*mean[None,:]/mean.sum()
    x=raw.copy()
    outside=np.any((x<1)|(x>MAX_SLOT),axis=1)
    if outside.any():
        wanted=b[outside,None]
        lo=np.zeros_like(wanted,dtype=float)
        hi=np.full_like(lo,MAX_SLOT/mean.min())
        for _ in range(52):
            mid=(lo+hi)/2
            under=np.clip(mid*mean,1,MAX_SLOT).sum(axis=1,keepdims=True)<wanted
            lo=np.where(under,mid,lo)
            hi=np.where(under,hi,mid)
        x[outside]=np.clip((lo+hi)/2*mean,1,MAX_SLOT)
    low=np.floor(x+1e-10).astype(np.int16)
    gap=b-low.sum(axis=1)
    check(np.all(gap>=0) and np.all(gap<=len(mean)),"INTEGER_PROJECTION_ROUNDING_ERROR")
    order=np.argsort(np.where(low<MAX_SLOT,low-x,np.inf),axis=1,kind="stable")
    increment=np.argsort(order,axis=1)<gap[:,None]
    out=low+increment
    check(np.all(out>=1) and np.all(out<=MAX_SLOT) and np.array_equal(out.sum(axis=1),b),"INTEGER_PROJECTION_INVARIANT")
    return out,raw


def exact_weights(law):
    support,weights=law[:2]
    check(len(support)==len(weights)>0 and type(support[0]) is int and all(
        type(v) is int and 0<=v<=MAX_BUDGET for v in support) and support==sorted(set(support)), "B5_BUDGET_UNPHYSICAL_SUPPORT")
    check(abs(sum(weights)-1)<=1e-8 and all(np.isfinite(w) and w>=0 for w in weights),"B5_BUDGET_WEIGHT_ERROR")
    fractions=[Fraction(w).limit_denominator(20000) for w in weights]
    check(sum(fractions)==1 and all(abs(float(f)-w)<1e-13 for f,w in zip(fractions,weights)),
          "B5_EMPIRICAL_MASS_NOT_REPRODUCED")
    denom=lcm(*(f.denominator for f in fractions))
    mass=[int(f*denom) for f in fractions]
    return [v for v,m in zip(support,mass) if m], [m for m in mass if m], denom


def budget_doc(baseline):
    sides=[]
    for team in baseline["teams"]:
        law=team["b0_time_team_budget"]
        atoms, mass, denominator=exact_weights(law)
        check(abs(sum(n*w for n,w in zip(atoms,mass))/denominator-law[2])<1e-9,"B5_EXPECTED_SECONDS_CHANGED")
        sides.append(dict(team=team["team"],law=law,atoms=atoms,mass=mass,denominator=denominator))
    return dict(id=baseline["game_id"],baseline_id=baseline["forecast_id"],law="B5_BASE",side_link="INDEPENDENT",sides=sides)


def include_slots(shape, ranked):
    f,d,other_f,other_d=shape
    chosen=list(ranked[0][:max(0,f-other_f)])+list(ranked[1][:max(0,d-other_d)])
    nf=min(len(ranked[0]),max(0,f-other_f))
    nd=min(len(ranked[1]),max(0,d-other_d))
    return tuple(sorted(chosen)+[-1]*(f-nf)+[-2]*(d-nd))


def roster_side(params, size, generator):
    nodes=params["nodes"]
    role_index=[[i for i,p in enumerate(nodes) if p[2]==role and p[7]] for role in ROLE_CODES]
    shapes, weight=zip(*params["shapes"])
    probabilities=np.array(weight,dtype=float)/sum(weight)
    form=generator.choice(len(shapes),size=size,p=probabilities)
    ranks=[]
    for indices in role_index:
        values=np.array([nodes[i][4] for i in indices])
        # Выбираем игроков с учётом весов методом экспоненциальных гонок.
        # Каждый игрок может попасть в выборку один раз
        priority=generator.exponential(size=(size,len(indices)))/values if len(indices) else np.empty((size,0))
        ranks.append(np.asarray(indices,dtype=int)[np.argsort(priority,axis=1,kind="stable")].tolist())
    choices=[include_slots(shapes[s],(ranks[0][i],ranks[1][i])) for i,s in enumerate(form)]
    seen={slot for state in choices for slot in state if slot>=0}
    missing=sorted(set(role_index[0]+role_index[1])-seen)
    if missing:
        weight=ROSTER["support_mass_denominator"]
        reference=list(ROSTER_PROFILE)
        mass=Counter({k:n*(weight-1)*len(missing) for k,n in Counter(choices).items()})
        for slot in missing:
            role=int(nodes[slot][2]=="D")
            ranked=[sorted(g,key=lambda ix:(-nodes[ix][4],nodes[ix][0])) for g in role_index]
            ranked[role].remove(slot)
            ranked[role].insert(0,slot)
            mass[include_slots(reference,ranked)]+=size
        den=size*weight*len(missing)
    else:
        mass=Counter(choices)
        den=size
    check(sum(mass.values())==den and all(x>0 for x in mass.values()),"R5_MASS_NOT_NORMALIZED")
    return dict(team=params["team"],rosters=[[list(k),v] for k,v in sorted(mass.items())],
        denominator=den,base_draws=size,forced_support=[nodes[i][0] for i in missing],
        eligible=len(role_index[0])+len(role_index[1]),source=params["source"])

ROSTER_PROFILE=(12,6,0,0)


def roster_doc(params,size,seed):
    sides=[roster_side(x,size,rng(seed,params["id"],i)) for i,x in enumerate(params["sides"])]
    return dict(id=params["id"],day=params["day"],size=size,seed=seed,method="R5_SCENARIO",sides=sides)


def recipe(parameters,roster,budget,random_seed):
    check(parameters["id"]==roster["id"]==budget["id"] and parameters["baseline_id"]==budget["baseline_id"]
          and [x["team"] for x in parameters["sides"]]==[x["team"] for x in roster["sides"]]==
          [x["team"] for x in budget["sides"]],"TIME_BANK_KEY_MISMATCH")
    return dict(schema=SCHEMA, game_id=parameters["id"], as_of_date=parameters["day"],
        max_source_day=parameters["latest_history"], history_prefix=parameters["history_prefix"],
        versions=dict(feature=parameters["feature"],pool=parameters["pool_version"],baseline=parameters["baseline_id"]),
        random_seed=random_seed,rng="NumPy PCG64",randomness=RANDOM["version"],
        clock_unit="seconds",stat_scope="regulation",residuals=RESIDUALS,
        participants="SCENARIO_ONLY",conditional_components=[FIXED,RANDOM_METHOD],
        side_product="INDEPENDENT_AFTER_PRE_GAME_OWNERSHIP",share_error_fraction=parameters["spread_fraction"],
        laws_sha256=[digest(roster),digest(budget),digest(parameters)])


def selected_slots(slots,b):
    """На границах диапазона сохраняем сумму B за счёт резерва позиций."""
    row=list(slots)
    if b<len(row):
        # Сначала перечисляем известных игроков в порядке ключей.
        # При нулевом лимите никто не выходит на лёд
        return row[:b],"TRIM_SLOTS_AT_LOW_BUDGET"
    required=(b+MAX_SLOT-1)//MAX_SLOT
    if required>len(row):
        return row+[-1]*(required-len(row)),"ANONYMOUS_CAPACITY_RESERVE"
    return row,None


def slot_allocations(b, slots, side, spread, generator):
    means=np.array([side["nodes"][s][3] if s>=0 else side["outside_seconds"][-s-1] for s in slots])
    role=np.array([int(side["nodes"][s][2]=="D") if s>=0 else -s-1 for s in slots],dtype=int)
    fixed,raw=proportional(b,means)
    delta=np.zeros_like(fixed)
    if len(slots)>=2:
        shuffled=generator.permutation(len(slots))
        match=shuffled[:len(shuffled)//2*2].reshape((-1,2))
        first,second=match.T
        residuals=np.minimum(fixed-1,MAX_SLOT-fixed)
        limits=np.minimum(residuals[:,first],residuals[:,second])
        target=np.floor(b[:,None]*np.minimum(spread[role[first]],spread[role[second]]))
        magnitude=np.minimum(np.minimum(target,RANDOM["amplitude_max"]),limits).astype(np.int16)
        delta[:,first]=magnitude
        delta[:,second]=-magnitude
    plus,minus=fixed+delta,fixed-delta
    error=np.abs(plus+minus-2*fixed)
    check(not np.any(error) and np.array_equal(plus.sum(axis=1),b) and np.array_equal(minus.sum(axis=1),b)
          and not np.any(plus<1) and not np.any(minus<1) and not np.any(plus>MAX_SLOT) and not np.any(minus>MAX_SLOT),
          "SYMMETRIC_TIME_SCENARIO_INVARIANT")
    return fixed,plus,minus,raw


def side_blocks(parameters, rosters, budget, spread, seed, gid, side_index):
    atoms=np.asarray(budget["atoms"],dtype=int)
    indices=np.arange(len(atoms))
    mass_at=np.asarray(budget["mass"],dtype=np.int64)
    low, high=int(atoms[0]),int(atoms[-1])
    for i,(roster, mass) in enumerate(rosters["rosters"]):
        if low>=len(roster) and high<=len(roster)*MAX_SLOT:
            groups=[((roster,None),indices)]
        else:
            by_roster={}
            for j,b in enumerate(atoms.tolist()):
                sl,reason=selected_slots(roster,b)
                by_roster.setdefault((tuple(sl),reason),[]).append(j)
            groups=by_roster.items()
        for k,((slots,reason),ix) in enumerate(groups):
            ix=np.asarray(ix,dtype=int)
            b=atoms[ix]
            generator=rng(seed,gid,side_index,i,k)
            arrays=slot_allocations(b,slots,parameters,np.asarray(spread),generator)
            yield i,ix,slots,b,mass_at[ix]*mass,arrays,reason


def _one(parameters, rosters, budget, spread, seed, gid, side_index, roster_idx, budget_idx):
    """Получаем внешнее состояние и его вес по двумерному индексу."""
    for i,ix,slots,b,w,(fixed,plus,minus,_),reserve in side_blocks(
            parameters,rosters,budget,spread,seed,gid,side_index):
        if i==roster_idx and budget_idx in ix:
            j=int(np.flatnonzero(ix==budget_idx)[0])
            names=[parameters["nodes"][s][0] if s>=0 else None for s in slots]
            return dict(team=parameters["team"],budget=int(b[j]),external=[i,budget_idx],
                external_weight=int(w[j])/(rosters["denominator"]*budget["denominator"]),
                active_mask=[r[0] in names for r in parameters["nodes"]], slots=[
                    dict(player=p,role=parameters["nodes"][s][2] if s>=0 else ROLE_CODES[-s-1],
                         node="PLAYER" if s>=0 else "OTHER_SKATERS",slot_index=k)
                    for k,(p,s) in enumerate(zip(names,slots))],
                fixed=fixed[j].tolist(),plus=plus[j].tolist(),minus=minus[j].tolist(),
                reserve=reserve,conditional_mean=fixed[j].tolist(),signed_weights=[0.5,0.5])
    raise ValueError("TIME_BANK_STATE_INDEX_OUTSIDE_SUPPORT")


def conditional_state(parameters,roster,budget,bank,home_index,away_index):
    choices=(home_index,away_index)
    sides=[_one(p,r,b,bank["share_error_fraction"],bank["random_seed"],parameters["id"],i,*choices[i])
           for i,(p,r,b) in enumerate(zip(parameters["sides"],roster["sides"],budget["sides"]))]
    return dict(component_id=[list(v) for v in choices],weight=sides[0]["external_weight"]*sides[1]["external_weight"],
                sides=sides,conditional_atoms=[[h,a,0.25] for h in (-1,1) for a in (-1,1)])
