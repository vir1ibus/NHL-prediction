from math import log, log1p

import numpy as np
from ice_engine.forecast.allocation.geometry import ANON, DEFENCE, FORBIDDEN, FORWARDS, FREE, build
from ice_engine.forecast.counts import scenarios, volume
from ice_engine.forecast.counts.coefficients import Powered, Role, product
from ice_engine.forecast.direct.model import Geometric
from ice_engine.forecast.ice_time import law as clock
from ice_engine.forecast.ice_time.projection import personal
from ice_engine.source_archive import api
from ice_engine.source_archive import contract as sc
from ice_engine.team.parent import check
from scipy.special import gammaln, xlogy


def blend_logs(a, b, gamma):
    if gamma == 0.:
        return a
    if gamma == 1.:
        return b
    return float(np.logaddexp(a + log1p(-gamma), b + log(gamma)))


class ProductLaw(Powered):
    """Расчёт коэффициентов на графе квот FEAS
    для произвольных распределений."""
    def __init__(self, geometric, residual_means, geometry, cap):
        self.pmf_model=geometric
        self.residual_means=np.asarray(residual_means,dtype=float)
        self.geometry,self.cap=geometry,int(cap)
        check(len(geometric.p)+4==len(geometry.keys) and self.residual_means.shape==(4,) and
              np.all(np.isfinite(self.residual_means)) and np.all(self.residual_means>=0),"DIRECT_INCOMPATIBLE_RESIDUAL_FACTORS")
        codes=np.asarray(geometry.codes)
        values=np.arange(cap+1)
        p,r,q=geometric.p,geometric.r,geometric.q
        at=np.minimum(values,3)
        personal_log_probabilities=np.log(p[:,at])
        if cap>=3:
            personal_log_probabilities[:,3:]+=np.log(q)+(values[3:]-3)*geometric.log_r
        residual=xlogy(values,self.residual_means[:,None])-gammaln(values+1)-self.residual_means[:,None]
        all_factors=np.row_stack([personal_log_probabilities,residual])
        self.zero=np.array(all_factors[:,0])
        self.tilt=-geometric.log_r
        # Делим значение узла на положительный множитель при нуле.
        # При фиксированной сумме экспоненциальный множитель одинаков
        # для всех распределений и сокращается в K
        self.kernels=np.exp(all_factors-self.zero[:,None]+self.tilt*values)
        self.kernels[codes==FORBIDDEN,1:]=0.
        size=geometry.allowed.shape
        self.f=Role(np.flatnonzero(codes==FORWARDS),self.kernels,True,size[0]-1)
        self.d=Role(np.flatnonzero(codes==DEFENCE),self.kernels,True,size[1]-1)
        self.a=Role(np.flatnonzero(codes==ANON),self.kernels,True,1)
        self.r=Role(np.flatnonzero((codes==FREE)|(codes==FORBIDDEN)),self.kernels,False,0)
        self.extra=np.asarray([product(a,self.r.mass[0]) for a in self.a.mass])
        self.pair=np.zeros((2,cap+1))
        self.cells=[]
        products=[]
        for f,d in np.argwhere(geometry.allowed.any(axis=2)):
            weight=product(self.f.mass[f],self.d.mass[d])
            if np.any(weight):
                permitted=geometry.allowed[f,d]
                self.pair[permitted]+=weight
                self.cells.append((f,d,permitted))
                products.append(weight)
        self.pairs=np.asarray(products)
        self.mass=sum(product(a,b) for a,b in zip(self.pair,self.extra,strict=True))
        check(self.mass[0]==1. and np.all(np.isfinite(self.mass)),"DIRECT_COUNT_COEFFICIENT_FAILURE")
        self.all_totals_proven=self.full_positive_support()

    def full_positive_support(self):
        n=len(self.geometry.keys)
        for k,code in enumerate(self.geometry.codes):
            all_positive=k<n-4 or self.residual_means[k-(n-4)]>0.
            if code!=FORBIDDEN and all_positive:
                u=[0]*n
                u[k]=1
                if self.geometry.permits(u):
                    return True
        return False

    def extended(self,n):
        return self if n<=self.cap else ProductLaw(self.pmf_model,self.residual_means,self.geometry,n)

    def log_normalizer(self,n):
        n,=api.counts((n,),1)
        p=self.extended(n)
        return float(np.log(p.mass[n])+p.zero.sum()-n*p.tilt) if p.mass[n]>0. else -np.inf

    def conditional(self,vector,n):
        try:
            n,=api.counts((n,),1)
            x=api.counts(vector,len(self.geometry.keys))
        except api.InvalidArgument as error:
            return api.result("INVALID_ARGUMENT",reason=str(error))
        if sum(x)!=n:
            return api.result("INVALID_ARGUMENT",reason="The vector sum differs from the volume")
        p=self.extended(n)
        if p.mass[n]<=0.:
            code="NUMERICALLY_UNCERTAIN" if p.all_totals_proven else "UNDEFINED_CONDITIONAL"
            return api.result(code,reason="Zero count normalizer")
        if not p.geometry.permits(x,n):
            return api.result("ZERO_PROBABILITY",-np.inf,"Outside accepted feasible authors")
        factors=p.kernels[np.arange(len(x)),x]
        if not np.all(factors>0.):
            return api.result("ZERO_PROBABILITY",-np.inf,"A structural zero factor")
        return api.log_result(lambda:float(np.log(factors).sum()-np.log(p.mass[n])))


def clock_fit(fitted):
    error=fitted["errors"]
    return dict(fitted,errors=dict(error,pooled=np.asarray(error["pooled"]),
                                  roles={k:np.asarray(v) for k,v in error["roles"].items()}))


class JointForecast:
    def __init__(self,arc,game_id,issued,fitted,numerical, direct=None, gamma=0., caps=None):
        self.id,self.issued=game_id,issued
        self.fitted=clock_fit(fitted)
        self.original=clock.Game(arc,game_id)
        self.gamma=float(gamma)
        check(gamma==0 or direct is not None,"DIRECT_MISSING_DIRECT_COMPONENT")
        self.keys=self.original.old.keys
        self.flex=self.original.docs["flex"]
        atoms,_=clock.clocks(self.original.times,issued,self.fitted,game_id,numerical["a11_time_states"],0)
        source=self.original.make(issued,atoms,True)
        top=self.original.top_pair
        grid=None
        if caps is not None:
            # Берём ограничения на дату публикации прогноза
            bottom=clock.FastBottom.bottom(source,"TEAM_SOG")
            matrix=[p.grid(caps) for p in (bottom,top)]
            tails=[p.tails(caps) for p in (bottom,top)]
            support=[p.support() for p in (bottom,top)]
            grid=volume.VolumeGrid(*matrix,tails,dict(full_support=all((True,True) in s for s in support)))
        self.a=clock.Projection(source,top,grid=grid)
        self.q=self.a.q[1]
        self.direct=direct
        self._kernels=None
        self._named=None
        self._diagnosis(numerical)

    def _diagnosis(self,num):
        bound=self.a.norm[1]
        check(bound["tail_mass"]<=num["max_pair_tail"] and bound["tail_first_moment"]<=num["max_pair_tail_moment"] and
              abs(self.q.sum()-1.)<=1e-10,"DIRECT_PARENT_VOLUME_OUTSIDE_CERTIFICATE")
        if self.direct is not None:
            keys=[[i,p] for i,x in enumerate(self.keys) for p in x[:-4]]
            check(self.original.coord==self.direct["coordinate"] and keys==self.direct["keys"],"DIRECT_DIRECT_COORDINATE_ORDER_CHANGED")

    def kernels(self):
        if self._kernels is None:
            control=api.baseline_law(sc.BOTTOM,self.original.docs["baseline"],self.keys)
            check(len(control.groups)==1 and all(len(f.weights)==1 for f in control.groups[0]),"DIRECT_UNPROVEN_B0_BU_RESIDUAL_FACTOR")
            geometry=[build(d,k) for d,k in zip(self.flex["sides"],self.keys,strict=True)]
            admitted=[{k for k,code in zip(s.keys[:-4],s.codes[:-4],strict=True) if code>0} for s in geometry]
            check(not admitted[0]&admitted[1],"DIRECT_FEASIBILITY_NOT_PROVEN_SHARED_AUTHOR")
            kernels=[]
            for i,(geom,cap,base) in enumerate(zip(geometry,self.a.grid.caps,control.groups[0],strict=True)):
                p=[v for (side,_),v in zip(self.direct["keys"],self.direct["classes"],strict=True) if side==i]
                kernel=ProductLaw(Geometric(p,self.direct["q"]),base.shots[0,-4:],geom,cap)
                check(kernel.all_totals_proven and np.all(kernel.mass>0.),"DIRECT_FEASIBILITY_NOT_PROVEN_FULL_VOLUME")
                kernels.append(kernel)
            self._kernels=kernels
        return self._kernels

    def load(self,i):
        """Среднее при положительном времени на льду по модели A11."""
        side=self.a.source.clock[i]
        n=len(self.keys[i])-4
        positive,mean=np.zeros(n),np.zeros(n)
        latent=self.a.state_weights()
        main=len(side.named)
        for k,v in enumerate(side.named):
            sec=v[:,:n]
            weight=latent[k][i][:,1]
            positive+=weight@(sec>0.)
            mean+=weight@sec
        for k,(_,sides) in enumerate(self.a.parts[main:],start=main):
            s=sides[i]
            weight=latent[k][i][:,1]
            places=np.maximum(1,s.quotas.sum(axis=1))
            whole,rest=np.divmod(s.budget,places)
            probability=np.where(whole>0,1.,rest/places)
            positive+=(weight*probability)@s.inclusion
            mean+=(weight*s.budget/places)@s.inclusion
        return [float(x/y) if y>0. else None for x,y in zip(mean,positive,strict=True)]

    def named(self):
        if self._named is None:
            blocks=[]
            for i,k in enumerate(self.keys):
                n=len(k)-4
                if n:
                    pi=[p[1] for p in self.original.docs["component"]["pi"]["sides"][i]["nodes"]]
                    s,g,tail=personal(self.a,i,list(range(n)),pi)
                    blocks.append((s[0][:,:,1],g[0][:,:,1],tail))
                else:
                    blocks.append((np.empty((1,0)),np.empty((1,0)),0.))
            self._named=blocks
        return self._named

    def direct_marginals(self):
        laws=self.kernels()
        return [kernel.marginals(self.q.sum(axis=1-i)) for i,kernel in enumerate(laws)]

    def log_parts(self,vector,gamma=None):
        rate=self.gamma if gamma is None else gamma
        n=tuple(map(sum,vector))
        lv=self.a.volume_logs(n)[1]
        old=self.a.source.law.log_K0(vector,n)
        if not rate:
            return lv,float(old),float(lv+old)
        calls=[k.conditional(v,t) for k,v,t in zip(self.kernels(),vector,n,strict=True)]
        check(all(z["status"] in ("OK","ZERO_PROBABILITY") for z in calls),"DIRECT_UNDEFINED_DIRECT_CONDITIONAL")
        new=sum(z["log_probability"] if z["status"]=="OK" else -np.inf for z in calls)
        value=float(blend_logs(old,new,rate))
        return float(lv),value,float(lv+value)

    def sample(self,size,stream):
        return scenarios.mix(self,self.kernels() if self.gamma else (),self.gamma,size,stream)

    def team_sog(self,n):
        return api.log_result(lambda:self.a.volume_logs(n)[1])
