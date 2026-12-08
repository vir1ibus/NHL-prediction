from dataclasses import dataclass
import numpy as np
from numba import njit
from ice_engine.individual.lineup import Side as ReserveSide
from ice_engine.forecast.score.goals import allocate_goals
from ice_engine.forecast.score.sampling import sample_counts
from ice_engine.forecast.counts import scenarios as r3_scenarios
from ice_engine.forecast.allocation.roster import sample as sample_roster
from ice_engine.source_archive import api
from ice_engine.team.parent import check
from ice_engine.forecast.versions import GoalMixture as c
from ice_engine.forecast.score.team import hashed_array


@njit(cache=True)
def rectangle_sample(z,away,n,random):
    result=np.empty_like(n)
    for i in range(len(n)):
        home=min(n[i,0],z.shape[0]-1)
        guest=min(n[i,1],z.shape[1]-1)
        u=random[i,0]*z[home,guest]
        lo,hi=0,home
        while lo<hi:
            mid=(lo+hi)//2
            if z[mid,guest]<=u:
                lo=mid+1
            else:
                hi=mid
        h=lo
        u=random[i,1]*away[h,guest]
        lo,hi=0,guest
        while lo<hi:
            mid=(lo+hi)//2
            if away[h,mid]<=u:
                lo=mid+1
            else:
                hi=mid
        result[i,0],result[i,1]=h,lo
    return result


def rng(seed,gid,stream):
    return [np.random.default_rng(s) for s in np.random.SeedSequence([seed,gid,stream,131304]).spawn(3)]


def branch_totals(team,n,generator):
    result=rectangle_sample(team.prefix,team.away_prefix,n,generator.random((len(n),2)))
    check(np.all((result>=0)&(result<=n)) and np.all(team.p0[result[:,0],result[:,1]]>0.),
          "R4_RECTANGLE_SAMPLER_LEFT_SUPPORT")
    return result


@dataclass
class Pregame:
    n: np.ndarray
    old_m: np.ndarray
    shots: tuple
    conversions: tuple
    goal_rng: object
    roster_signatures: tuple
    proposals: int


def measure_pregame(forecast,size,stream):
    """Готовим состояния R3 для распределения голов.
    Время в R3 моделируем отдельно. При интегрировании по T1
    сохраняем броски, роли и вероятности реализации."""
    volume_rng,_,roster_rng,_,total_rng,goal_rng=(
        np.random.default_rng(seq) for seq in np.random.SeedSequence([c.SEED,forecast.id,stream]).spawn(6))
    n,trials=r3_scenarios.pairs(forecast.law,volume_rng,size)
    volume_rng.random(size)
    m=forecast.team.sample(n,total_rng)
    shots,conversions,signatures=[],[],[]
    for i,(kernel,doc) in enumerate(zip(forecast.law.kernels(),forecast.law.flex["sides"],strict=True)):
        reserve=ReserveSide(doc)
        s=sample_counts(kernel,n[:,i],roster_rng)
        pi=np.empty(s.shape,dtype=float)
        j=reserve.named_count
        pi[:,:j]=[reserve.pi[p[2]] for p in reserve.named]
        pi[:,-3:]=reserve.rare_pi
        roster=np.zeros((size,j+2+len(reserve.roles)),dtype=np.int32)
        for offset in range(0,size,c.BATCH):
            batch=slice(offset,offset+c.BATCH)
            z=sample_roster(reserve, s[batch], roster_rng, compatibility=forecast.compatibility)
            roles=np.column_stack([(a>0).sum(axis=1) for a in z.anonymous_seconds])
            weights=reserve.shots[z.state]*roles
            exposure=weights.sum(axis=1)
            pi[batch,-4]=np.divide(weights@reserve.pi,exposure,out=np.zeros_like(exposure),where=exposure>0.)
            check(np.array_equal(z.shots,s[batch]) and
                  not np.any((s[batch,:j]>0)&~z.active),"R4_R3_PRESAMPLED_ROSTER_CHANGED_AUTHORS")
            roster[batch,:j]=z.active
            roster[batch,j:]=np.column_stack([z.state,z.budgets,roles])
        check(np.array_equal(s.sum(axis=1),n[:,i]) and np.all((s==0)|((pi>0.)&(pi<1.))),
              "R4_STRUCTURAL_CONVERSION_SUPPORT_FAILED")
        shots.append(s)
        conversions.append(pi)
        signatures.append(hashed_array(roster))
    return Pregame(n,m,tuple(shots),tuple(conversions),goal_rng,tuple(signatures),trials)


def allocate_checked(s,pi,m,u,*,marginal):
    check(np.all((s==0)|((pi>0.)&(pi<1.))),"R4_STRUCTURAL_CONVERSION_SUPPORT_FAILED")
    g,p=allocate_goals(s,pi,m,u,marginal)
    check(not np.any((g<0)|(g>s)) and np.array_equal(g.sum(axis=1),m),"R4_PERSONAL_GOAL_SUM_OR_SUPPORT")
    return g,p


def full_scenarios(team,size,stream,seed=c.SEED):
    size,=api.counts((size,),1)
    stream,=api.counts((stream,),1)
    if size<=0 or seed!=c.SEED:
        raise ValueError("INVALID_FROZEN_NUMERICAL_ARGUMENT")
    draw=team.forecast.draw(size,stream)
    b_rng,g_rng,choice=rng(seed,team.forecast.id,stream)
    branch=choice.random(size)<team.alpha
    old_m=draw.goal_volume.copy()
    old_g=tuple(s.goals.copy() for s in draw.sides)
    if branch.any():
        n=draw.volume[branch]
        new_m=branch_totals(team,n,b_rng)
        draw.goal_volume[branch]=new_m
        for i,(side,pi) in enumerate(zip(draw.sides,draw.conversion,strict=True)):
            subset=side.shots[branch]
            g,_=allocate_checked(subset,pi[branch],new_m[:,i],g_rng.random(subset.shape),marginal=False)
            side.goals[branch]=g
    for i,side in enumerate(draw.sides):
        side.validate(draw.volume[:,i])
        check(np.array_equal(side.goals.sum(axis=1),draw.goal_volume[:,i]),"R4_WRONG_FULL_SCENARIO_GOAL_TOTAL")
    return draw,branch,old_m,old_g
