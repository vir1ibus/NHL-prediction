from math import exp
import numpy as np
from scipy.special import pdtrc

try:
    from numba import njit
except ImportError:
    njit = None
from ice_engine.individual.lineup import Side as ReserveSide
from ice_engine.forecast.allocation.marginal import thinning
from ice_engine.forecast.counts import marginal as mv
from ice_engine.forecast.counts.volume import MARGINAL_TOL
from ice_engine.team.parent import check


def complement(x,total,adjusted,cap):
    slack=np.maximum(0.,total-x)
    mat=mv.poisson_recurrence(slack,len(adjusted)-1)
    right=mv.shift_columns(adjusted[:,None],cap)
    return mv.poisson_recurrence(x,cap)*(mat@right)


def active_columns_direct(rates,total,weights,adj,latent,cap,mass):
    p=np.zeros((cap+1,rates.shape[1],2))
    columns,states=np.nonzero(rates.T)
    if len(states):
        x=rates[states,columns]
        w=weights[states]
        raw=mv.poisson_recurrence(x,cap)
        comp=mv.poisson_recurrence(np.maximum(0,total[states]-x),len(adj)-1)
        corrected=raw*(comp@mv.shift_columns(adj[:,None],cap))
        occupied,starts=np.unique(columns,return_index=True)
        p[:,occupied,0]=mass*np.add.reduceat(raw*w[:,None],starts,axis=0).T
        p[:,occupied,1]=np.add.reduceat(corrected*w[:,None],starts,axis=0).T
    p[0]+=((rates==0).T@latent)
    return p


def accumulate_columns(rates,total,weights,mass,table,step,lo,order,cap):
    out=np.zeros((cap+1,rates.shape[1],2))
    coef=np.empty(order+1)
    for k,x in enumerate(rates):
        for j,v in enumerate(x):
            if v<=0.:
                continue
            slack=max(0.,total[k]-v)
            s=int(slack/step)
            d=slack-s*step
            coef[0]=exp(-d)
            for h in range(1,order+1):
                coef[h]=coef[h-1]*d/h
            t=weights[k]*exp(-v)
            row=table[s-lo]
            for y in range(cap+1):
                r=0.
                for h in range(order+1):
                    r+=coef[h]*row[y+h]
                out[y,j,0]+=mass*t
                out[y,j,1]+=t*r
                t*=v/(y+1)
    return out

accelerated=njit(cache=True)(accumulate_columns) if njit is not None else None


def active_columns(rates,total,weights,adj,latent,cap,mass):
    """Представляем остаток как сумму пуассоновской величины
    с табличным средним и малой независимой добавки."""
    if accelerated is None or len(rates)<128 or total.max(initial=0)>600:
        return active_columns_direct(rates,total,weights,adj,latent,cap,mass)
    step=.25
    order=9
    while float(adj.max())*pdtrc(order,step)>2e-15:
        order+=1
    slack=total[:,None]-rates
    positive=rates>0.
    if not positive.any():
        out=np.zeros((cap+1,rates.shape[1],2))
        out[0]=latent.sum(axis=0)
        return out
    lo=max(0,int(slack[positive].min()/step))
    hi=max(lo,int(slack[positive].max()/step))
    table=mv.poisson_recurrence(step*np.arange(lo,hi+1),len(adj)-1)@mv.shift_columns(adj[:,None],cap+order)
    out=accelerated(np.ascontiguousarray(rates),total,weights,mass,table,step,lo,order,cap)
    out[0]+=(~positive).T@latent
    return out


def reserves(s,adj,latent,influence,indices,cap,goal,mass):
    rates=s.goals if goal else s.shots
    shape=(cap+1,len(indices),2)
    p=np.zeros(shape)
    means=np.zeros(shape[1:])
    incl=s.inclusion[:,indices]
    seen=np.zeros(len(indices),dtype=bool)
    for j,role in enumerate(s.roles):
        select=np.flatnonzero(np.isin(indices,role.indices))
        if not len(select):
            continue
        seen[select]=True
        x=rates[:,j]
        w=incl[:,select]
        raw=mv.poisson_recurrence(x,cap)*s.weights[:,None]
        adjpm=complement(x,s.s,adj,cap)*s.weights[:,None]
        p[:,select,0]=mass*(raw.T@w)
        p[:,select,1]=adjpm.T@w
        p[0,select]+=(1.-w).T@latent
        means[select]=w.T@(x[:,None]*influence)
    p[0,~seen]=latent.sum(axis=0)
    return p,means


def personal_attempt(proj,i,indices,conversion,cap):
    p_s=np.zeros((cap+1,len(indices),2))
    p_g=np.zeros_like(p_s)
    mean_s,mean_g=np.zeros((2,len(indices),2))
    latents=proj.state_weights()
    for k,(mass,sides) in enumerate(proj.parts):
        team_side=sides[i]
        adj=proj.tilt[k][i][:,1]
        latent=np.column_stack([mass*team_side.weights,latents[k][i][:,1]])
        n=np.arange(len(adj))
        influence=np.divide(team_side.weights*((mv.poisson_recurrence(team_side.s,len(adj)-1)*n)@adj),
                            team_side.s,out=np.zeros_like(team_side.s),where=team_side.s>0)
        influence=np.column_stack([mass*team_side.weights,influence])
        if isinstance(team_side,ReserveSide):
            for goal,p,m in ((False,p_s,mean_s),(True,p_g,mean_g)):
                v,y=reserves(team_side,adj,latent,influence,indices,cap,goal,mass)
                p+=v
                m+=y
        else:
            rates=team_side.shots[:,indices]
            check(np.max(np.abs(rates*conversion[None,:]-team_side.goals[:,indices]),initial=0.)<1e-12,
                  "T11R1_FIXED_GOAL_THINNING_CHANGED")
            fixed=active_columns(rates,team_side.s,team_side.weights,adj,latent,cap,mass)
            p_s+=fixed
            p_g+=thinning(fixed,conversion)
            mu=rates.T@influence
            mean_s+=mu
            mean_g+=mu*conversion[:,None]
    return (p_s,mean_s),(p_g,mean_g)


def personal(proj,i,indices,conversion):
    if len(indices)==0:
        return ()
    # Границу графика задаём до учёта результата.
    # Затем проверяем остаток первого момента
    cap=min(proj.grid.caps[i],24)
    pi=np.asarray(conversion)[indices]
    while True:
        result=personal_attempt(proj,i,np.asarray(indices),pi,cap)
        err=max(float(np.max(np.maximum(0.,m-np.einsum("k,kjm->jm",np.arange(len(p)),p)),initial=0.))
                for p,m in result)
        if err<=MARGINAL_TOL or cap>=proj.grid.caps[i]:
            check(err<=1e-7,"T11R1_PERSONAL_TAIL_UNRESOLVED")
            return (*result,err)
        cap=min(cap+8,proj.grid.caps[i])


def residuals(proj,i,wanted):
    cap=proj.grid.caps[i]
    out=np.zeros((cap+1,len(wanted),2))
    for k,(mass,sides) in enumerate(proj.parts):
        team_side=sides[i]
        adj=proj.tilt[k][i][:,1]
        for col,j in enumerate(wanted):
            w=team_side.weights
            total=team_side.s
            if isinstance(team_side,ReserveSide):
                if j:
                    x=np.full(len(w),team_side.rare_shots[j-1])
                else:
                    probs=[]
                    for h,role in enumerate(team_side.roles):
                        a=np.zeros((len(w),role.anonymous+1))
                        for n in np.unique(team_side.quotas[:,h]):
                            v=role.anonymous_counts(n)
                            a[team_side.quotas[:,h]==n,:len(v)]=v
                        probs.append(a)
                    joint=w[:,None,None]*probs[0][:,:,None]*probs[1][:,None,:]
                    z,f,d=np.nonzero(joint)
                    x=f*team_side.shots[z,0]+d*team_side.shots[z,1]
                    w,total=joint[z,f,d],total[z]
            else:
                x=team_side.shots[:,j-4]
            out[:,col,0]+=mass*(w@mv.poisson_recurrence(x,cap))
            out[:,col,1]+=w@complement(x,total,adj,cap)
    return out
