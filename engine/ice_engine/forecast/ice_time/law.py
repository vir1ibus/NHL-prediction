from dataclasses import dataclass
from math import log

import numpy as np
from ice_engine.forecast.counts import marginal as vm
from ice_engine.forecast.counts import volume as vol
from ice_engine.forecast.ice_time import contract as c
from ice_engine.individual import lineup as flex_mixture
from ice_engine.individual import timebank
from ice_engine.individual.law import Joint, Side, logpmf
from ice_engine.individual.model import slot_values
from ice_engine.source_archive import contract as sc
from ice_engine.team.parent import check
from scipy.special import logsumexp, pdtr

LOG_MAX=log(3600.)


def allocate(scores,budget,active):
    """Распределяем доли пропорционально с учётом ограничений.
    Остаток отдаём игрокам с наибольшими дробными частями."""
    budgets=np.asarray(budget)
    n=active.sum(axis=1)
    check(np.all((n<=budgets)&(budgets<=3600*n)),"T11R1_INFEASIBLE_CLOCK_BUDGET")
    logs=np.asarray(scores,dtype=float)
    check(np.all(np.isfinite(logs[active])),"T11R1_NONFINITE_CLOCK_SCORE")
    top=np.where(active,logs,-np.inf).max(axis=1,initial=-np.inf)
    top=np.where(n>0,top,0.)
    v=np.where(active,np.exp(np.clip(logs-top[:,None],-690,0)),0.)
    denom=v.sum(axis=1)
    multiplier=np.divide(budgets,denom,out=np.zeros(len(v)),where=denom>0)
    t=v*multiplier[:,None]
    below=active&(t<1.)
    above=active&(t>3600.)
    bound=int(np.count_nonzero(below|above))
    change=0.
    clipped=(below|above).any(axis=1)
    if clipped.any():
        x,mask=logs[clipped],active[clipped]
        b=budgets[clipped]
        lo=-np.where(mask,x,-np.inf).max(axis=1)-1.
        hi=LOG_MAX-np.where(mask,x,np.inf).min(axis=1)+1.
        for _ in range(52):
            mid=(lo+hi)/2.
            v2=np.where(mask,np.exp(np.clip(x+mid[:,None],0,LOG_MAX)),0.)
            less=v2.sum(axis=1)<b
            lo=np.where(less,mid,lo)
            hi=np.where(less,hi,mid)
        bounded=np.where(mask,np.clip(np.exp(np.clip(x+((lo+hi)/2.)[:,None],0,LOG_MAX)),1.,3600.),0.)
        change=float(np.abs(t[clipped]-bounded).sum())
        t[clipped]=bounded
    nearest=np.rint(t)
    t=np.where(np.abs(t-nearest)<1e-9,nearest,t)
    tt=np.floor(t).astype(np.int32)
    residue=budgets-tt.sum(axis=1)
    check(np.all(residue>=0) and np.all(residue<=(active&(tt<3600)).sum(axis=1)),"T11R1_INVALID_SECONDS_RESIDUE")
    priority=np.where(active&(tt<3600),t-tt,-np.inf)
    order=np.argsort(-priority,axis=1,kind="stable")
    i,j=np.nonzero(np.arange(tt.shape[1])[None,:]<residue[:,None])
    tt[i,order[i,j]]+=1
    check(np.array_equal(tt.sum(axis=1),budgets) and np.array_equal(tt>0,active) and tt.max(initial=0)<=3600,
          "T11R1_CLOCK_ALLOCATION_CHANGED_ROSTER_OR_BUDGET")
    return tt,dict(bound_cells=bound,abs_change=change,active_cells=int(n.sum()),states=len(n))


@dataclass
class Clock:
    named: np.ndarray
    internal: np.ndarray
    roles: np.ndarray
    handles: np.ndarray
    budgets: np.ndarray
    weights: np.ndarray

    def colocated(self):
        n=self.named.shape[-1]
        states=self.named.reshape(len(self.weights)*len(self.named),n)
        anon=self.internal.reshape(states.shape[0],self.internal.shape[-1])
        role=np.tile(self.roles,(len(self.named),1))
        return np.column_stack([states,(anon*(role==1)).sum(axis=1),(anon*(role==2)).sum(axis=1)])


def clocks(base,issued,fitted,gid,size,stream):
    """Индекс у команд общий, потоки случайных чисел разные."""
    out=[]
    records=[]
    bank=fitted["errors"]
    pooled=np.asarray(bank["pooled"])
    choice={r:np.asarray(v) if len(v)>=c.ROLE_MIN else pooled for r,v in bank["roles"].items()}
    for i,(old,side) in enumerate(zip(base,issued["sides"],strict=True)):
        n=len(side["keys"])
        active=np.column_stack([old.fixed[:,:n],old.anonymous_fixed])>0
        keep=len(pooled)>0 and all(v is not None for v in side["mu"])
        if keep:
            rng=np.random.default_rng(np.random.SeedSequence([c.SEED,gid,i,stream]))
            x=np.zeros((size,active.shape[1]))
            for j,role in enumerate(side["roles"]+["F"]*old.anonymous_roles.shape[1]):
                x[:,j]=rng.choice(choice[role],size=size)+side["mu"][j if j<n else n]
            # Позиции полевых игроков берём из предматчевого состава
            d=rng.choice(choice["D"],size=(size,old.anonymous_roles.shape[1]))+side["mu"][n+1]
            x=np.broadcast_to(x[:,None,:],(size,len(active),active.shape[1])).copy()
            x[:,:,n:]=np.where(old.anonymous_roles[None,:,:]==2,d[:,None,:],x[:,:,n:])
            t,rec=allocate(x.reshape(-1,x.shape[-1]),np.tile(old.budgets,size),np.tile(active,(size,1)))
            t=t.reshape(size,len(active),active.shape[1])
            status="OK"
        else:
            t=np.column_stack((old.fixed[:,:n],old.anonymous_fixed))[None,:,:]
            rec=dict(bound_cells=0,abs_change=0.,active_cells=int(active.sum()),states=len(active))
            status="HISTORY_FALLBACK"
        out.append(Clock(t[:,:,:n],t[:,:,n:],old.anonymous_roles,old.handles,old.budgets,old.weights))
        records.append(dict(rec,history=status,side=i))
    check(len(out[0].named)==len(out[1].named),"T11R1_UNPAIRED_CLOCK_STATES")
    return out,records


def accepted_clocks(times):
    return [Clock(t.fixed[None,:,:-2],t.anonymous_fixed[None,:,:],t.anonymous_roles,t.handles,t.budgets,t.weights)
            for t in times]


class Main:
    def __init__(self, joint, clock):
        self.law,self.keys,self.clock=joint,joint.keys,clock

    def log_p0_N(self,home,away):
        return self.law.log_p0_N(home,away)

    def log_p0_G(self,home,away):
        return self.law.log_p0_G(home,away)

    def marginal(self,i,key,n,what="S"):
        lam,w=self.law.marginals(i,what,team=key is None)
        col=0 if key is None else self.keys[i].index(key)
        x=lam[:,col]
        return float(w@np.exp(logpmf(n,x))),float(w@pdtr(n,x))

    def sample_hidden_given_N(self,totals,rng):
        return self.law.sample_hidden_given_N(totals,rng)

    def sample_allocation_given_N_and_hidden(self,totals,hidden,rng):
        k,indices=hidden
        return self.with_clock(self.law.sample_allocation_given_N_and_hidden(totals,hidden,rng),k,indices)

    def sample(self,rng):
        row=self.law.sample(rng)
        return self.with_clock(row["sides"],row["component"],[s["index"] for s in row["sides"]])

    def with_clock(self,sides,k,indices):
        for side,atoms,j in zip(sides,self.clock,indices,strict=True):
            names=atoms.named[k,j]
            role=atoms.roles[j]
            usable=role>0
            side.update(budget=int(atoms.budgets[j]),active_mask=(names>0).tolist(),
                        T=np.r_[names[names>0],atoms.internal[k,j,usable]].tolist(),
                        slots=np.r_[np.flatnonzero(names),-role[usable]].tolist(),
                        team_SOG=sum(side["S"]),team_goals=sum(side["G"]))
        return dict(component=int(k),sides=sides)


@dataclass
class Source:
    law: flex_mixture.Mixture
    keys: list
    clock: list
    coordinate_set: str


class Game:
    def __init__(self,arc,gid):
        self.gid=gid
        self.old=arc.load(gid,sc.P0,arc.records[sc.P0]["source_version"])
        self.top=arc.load(gid,sc.MIX,arc.records[sc.MIX]["source_version"])
        self.raw,self.docs=arc.read_documents(gid,sc.P0)
        old=self.old.law.parts[0]
        comp=self.docs["component"]
        self.times=timebank.expansion(*old.source,comp["time_order"],comp["time_seed"])
        self.original=accepted_clocks(self.times)
        self.top_pair=vol.Pair.top(self.top,c.SOG)
        self.coord=self.old.coordinate["id"]

    def make(self,issued,clock,use_rate):
        comp=self.docs["component"]
        size=len(clock[0].named)
        groups=[[] for _ in range(size)]
        for i,(t,src,old,conv,baseline) in enumerate(zip(clock,issued["sides"],comp["rate"]["sides"],
                comp["pi"]["sides"],self.docs["baseline"]["teams"],strict=True)):
            check(src["keys"]==self.old.keys[i][:-4] and src["keys"]==[r[0] for r in old["nodes"]],
                  "T11R1_PREGAME_COORDINATES_CHANGED")
            rates=src["rates"]+src["anonymous_rates"] if use_rate else [r[2] for r in old["nodes"]]+[
                  old["anonymous"][r] for r in ("F","D")]
            pi=[r[1] for r in conv["nodes"]]+[conv["anonymous"][r] for r in ("F","D")]
            s,g=slot_values(t.colocated(),rates,pi,baseline["residuals"][1:])
            s=s.reshape(size,len(t.weights),-1)
            g=g.reshape(size,len(t.weights),-1)
            for k in range(size):
                groups[k].append(Side(t.weights,s[k],g[k],t.handles,np.zeros(len(t.weights),dtype=int)))
        main=Main(Joint(self.old.keys,groups,np.full(size,1./size)),clock)
        out=flex_mixture.Mixture(main,*self.old.law.parts[1:],self.old.law.rho,self.old.law.eta)
        check(out.mass==self.old.law.mass and all(a is b for a,b in zip(out.parts[1:],self.old.law.parts[1:],strict=True)),
              "T11R1_RESERVES_CHANGED")
        return Source(out,out.keys,clock,self.coord)

    def parent(self):
        return Source(self.old.law,self.old.keys,self.original,self.coord)


class FastBottom(vol.Pair):
    """Совместная свёртка конечных ветвей одного размера
    с положительными весами."""
    def side_means(self,caps):
        if len(self.groups)<=3:
            return [[w@vm.poisson_recurrence(x,k) for (x,w),k in zip(sides,caps,strict=True)] for _,sides in self.groups]
        g=len(self.groups)-2
        sides=[]
        for j,cap in enumerate(caps):
            rates=np.stack([side[j][0] for _,side in self.groups[:g]])
            weights=self.groups[0][1][j][1]
            tables=vm.poisson_recurrence(rates.ravel(),cap).reshape(*rates.shape,cap+1)
            sides.append(np.einsum("i,kij->kj",weights,tables))
        return list(zip(*sides,strict=True))+[[w@vm.poisson_recurrence(x,k) for (x,w),k in zip(s,caps,strict=True)]
                                              for _,s in self.groups[g:]]

    def grid(self,caps):
        v=self.side_means(caps)
        weights=np.asarray([m for m,_ in self.groups])
        h,a=(np.stack(x) for x in zip(*v,strict=True))
        return (h*weights[:,None]).T@a


class Projection:
    def __init__(self,source,top,grid=None):
        self.source=source
        self.bottom=FastBottom.bottom(source,c.SOG)
        self.grid=vol.VolumeGrid.build(self.bottom,top) if grid is None else grid
        self.norm=[self.grid.normalizer("geo",w) for w in (0.,c.VOLUME)]
        check(all(x["status"]=="OK" for x in self.norm) and self.grid.compatibility["full_support"],"T11R1_UNCERTIFIED_VOLUME")
        self.q=np.stack([self.grid.distribution("geo",w) for w in (0.,c.VOLUME)])
        self.ratio=np.divide(self.q,self.grid.a[None,:,:],where=self.grid.a[None,:,:]>0,out=np.zeros_like(self.q))
        self.pairs=self.bottom,top
        self.parts=vol.source_parts(source)
        self.team=self.bottom.side_means(self.grid.caps)
        self.tilt=[(m*(self.ratio@v[1]).T,m*(v[0]@self.ratio).T) for (m,_),v in zip(self.parts,self.team,strict=True)]
        self.tail=max(n["tail_mass"] for n in self.norm)
        self.latents=None
        self.goals=None

    def state_weights(self):
        if self.latents is None:
            self.latents=[tuple(s.weights[:,None]*(vm.poisson_recurrence(s.s,cap)@t)
                         for s,cap,t in zip(sides,self.grid.caps,r,strict=True)) for (_,sides),r in zip(self.parts,self.tilt,strict=True)]
            for i in range(2):
                mass=sum(w[i].sum(axis=0) for w in self.latents)
                check(np.max(np.abs(mass-1))<1e-8,"T11R1_POSTERIOR_LATENT_MASS")
        return self.latents

    def post_team_goals(self):
        if self.goals is None:
            self.goals=vm.Projections.team_goals(self)
        return self.goals

    @property
    def stamps(self):
        return (0,c.VOLUME)

    @property
    def g(self):
        return self.grid

    def time(self,i,indices):
        latent=self.state_weights()
        pm=np.zeros((3601,len(indices),2))
        clock=self.source.clock[i]
        main=len(clock.named)
        budgets=0.
        for k in range(main):
            w=latent[k][i]
            budgets+=(clock.budgets@w)
            for j,column in enumerate(indices):
                sec=clock.named[k,:,column]
                for v in range(2):
                    pm[:,j,v]+=np.bincount(sec,w[:,v],minlength=3601)
        for k,(_,sides) in enumerate(self.parts[main:],start=main):
            s=sides[i]
            w=latent[k][i]
            count=np.maximum(1,s.quotas.sum(axis=1))
            base,rem=np.divmod(s.budget,count)
            budgets+=(s.budget@w)
            for j,column in enumerate(indices):
                include=s.inclusion[:,column,None]*w
                lo,hi=include*(1-rem[:,None]/count[:,None]),include*(rem[:,None]/count[:,None])
                for v in range(2):
                    pm[:,j,v]+=np.bincount(base,lo[:,v],minlength=3601)
                    pm[:,j,v]+=np.bincount(np.minimum(3600,base+1),hi[:,v],minlength=3601)
        pm[0,:,:]=0.
        support=pm.sum(axis=0)
        pm=np.divide(pm,support[None],out=np.zeros_like(pm),where=support[None]>0)
        return pm,support,budgets

    def volume_logs(self,n):
        return [self.grid.log_volume(n,"geo",w,self.pairs,z) for w,z in zip((0.,c.VOLUME),self.norm,strict=True)]

    def full_logs(self,vector):
        law=self.source.law
        n=tuple(sum(x) for x in vector)
        original=law.log_full(vector)
        lv=self.volume_logs(n)
        cond=law.log_K0(vector,n)
        if original==-np.inf:
            return dict(volume=lv,full=[vol.log_weights([0])[0]]*2,conditional=-np.inf,error=0.,
                        posterior_N=law.branch_posterior(n).tolist(),posterior_full=None,main_support=False)
        terms=np.array([log(w)+p.law.log_full(vector) for w,p in zip(law.mass,law.parts,strict=True)])
        posterior=np.exp(terms-logsumexp(terms))
        via=[cond+x for x in lv]
        alternative=lv[1]+original-lv[0]
        check(np.isfinite(original) and abs(original-via[0])<=1e-9 and abs(via[1]-alternative)<=1e-9
              and abs(posterior.sum()-1)<1e-10,"T11R1_CONDITIONAL_IDENTITIES")
        return dict(volume=lv,full=via,conditional=cond,error=max(abs(original-via[0]),abs(via[1]-alternative)),
                    posterior_N=law.branch_posterior(n).tolist(),posterior_full=posterior.tolist(),main_support=bool(np.isfinite(terms[0])))

    def joint_team(self,n,g):
        if any(y>x for x,y in zip(n,g,strict=True)):
            return [-np.inf,-np.inf]
        a=flex_mixture.log_probability_sum([p.law.log_team_sg(n,g) if hasattr(p.law,"log_team_sg") else
                                           p.law.law.log_team_sg(n,g) for p in self.source.law.parts],self.source.law.mass)
        lv=self.volume_logs(n)
        return [float(a),float(a+lv[1]-lv[0])]

    def covariance(self):
        groups=self.source.law.parts[0].law.groups
        w=self.source.law.parts[0].law.weights
        pairs=np.asarray([[s.weights@s.s for s in pair] for pair in groups])
        mean=w@pairs
        return float(w@((pairs[:,0]-mean[0])*(pairs[:,1]-mean[1])))
