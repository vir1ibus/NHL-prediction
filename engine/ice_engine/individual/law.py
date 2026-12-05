from dataclasses import dataclass
import numpy as np
from scipy.special import gammaln, logsumexp, pdtrc, xlogy
from scipy.stats import poisson
from .contract import NUMERIC
from .parent import check


def logpmf(n,mean):
    n=np.asarray(n)
    if not np.all((n>=0)&(n==np.floor(n))):
        raise ValueError("NHL_COUNT_NOT_NONNEGATIVE_INTEGER")
    return xlogy(n,mean)-mean-gammaln(n+1)


@dataclass
class Side:
    weights: np.ndarray
    shots: np.ndarray
    goals: np.ndarray
    handles: np.ndarray
    signs: np.ndarray

    def __post_init__(self):
        check(self.shots.shape==self.goals.shape and len(self.weights)==len(self.shots) and
              abs(float(self.weights.sum())-1)<1e-10 and np.all(np.isfinite(self.shots)) and
              np.all((self.goals>=0)&(self.goals<=self.shots+1e-12)) and np.all(self.weights>0),
              "INVALID_FINITE_SHOT_LAW")
        self.logw=np.log(self.weights)
        self.s=self.shots.sum(axis=1)
        self.g=self.goals.sum(axis=1)

    def mean(self,what):
        return self.s if what=="S" else self.g

    def vector_log(self,obs):
        return logpmf(obs,self.shots).sum(axis=1)

    def full_support(self,obs):
        return bool(np.all(self.shots[:,np.asarray(obs)>0]>0,axis=1).any())


class Joint:
    def __init__(self,keys,groups,group_weights):
        self.keys=keys
        self.groups=groups
        self.weights=np.asarray(group_weights,dtype=float)
        check(len(groups)==len(self.weights) and np.all(self.weights>0) and abs(self.weights.sum()-1)<1e-10,
              "INVALID_COMMON_FACTOR_WEIGHTS")
        self.logw=np.log(self.weights)

    def _overall(self,score):
        return float(logsumexp([w+sum(score(side,i) for i,side in enumerate(group))
                               for w,group in zip(self.logw,self.groups)]))

    def log_p0_N(self,home,away):
        n=(home,away)
        return self._overall(lambda t,i:logsumexp(t.logw+logpmf(n[i],t.s)))

    def log_p0_G(self,home,away):
        n=(home,away)
        return self._overall(lambda t,i:logsumexp(t.logw+logpmf(n[i],t.g)))

    def log_team_sg(self,shots,goals):
        return self._overall(lambda t,i:logsumexp(t.logw+logpmf(goals[i],t.g)+logpmf(shots[i]-goals[i],t.s-t.g)))

    def log_full(self,vectors):
        return self._overall(lambda side,i:logsumexp(side.logw+side.vector_log(vectors[i])))

    def posterior(self,totals):
        groups=[]
        post=[]
        for group in self.groups:
            side_terms=[x.logw+logpmf(n,x.s) for x,n in zip(group,totals)]
            group_sums=[float(logsumexp(y)) for y in side_terms]
            groups.append(sum(group_sums))
            post.append([(z-v) if np.isfinite(v) else np.full_like(z,-np.inf) for z,v in zip(side_terms,group_sums)])
        log_group=np.asarray(groups)+self.logw
        ln=float(logsumexp(log_group))
        return (log_group-ln,post,ln) if np.isfinite(ln) else (log_group,post,ln)

    def log_K0(self,vectors,totals=None):
        v=[np.asarray(x) for x in vectors]
        if len(v)!=2 or any(len(x)!=len(keys) or np.any((x<0)|(x!=np.floor(x))) for x,keys in zip(v,self.keys)):
            raise ValueError("INVALID_NHL_ALLOCATION_COORDINATES")
        n=[int(x.sum()) for x in v] if totals is None else list(totals)
        if n!=[int(x.sum()) for x in v]:
            raise ValueError("NHL_ALLOCATION_TOTAL_MISMATCH")
        group_w,post,logn=self.posterior(n)
        if not np.isfinite(logn):
            return None
        terms=[]
        for j,(w,group) in enumerate(zip(group_w,self.groups)):
            if not np.isfinite(w):
                continue
            vterm=w
            for i,side in enumerate(group):
                if n[i]==0:
                    continue
                p=np.divide(side.shots,side.s[:,None],out=np.zeros_like(side.shots),where=side.s[:,None]>0)
                multin=gammaln(n[i]+1)-gammaln(v[i]+1).sum()+xlogy(v[i],p).sum(axis=1)
                vterm+=logsumexp(post[j][i]+multin)
            terms.append(vterm)
        return float(logsumexp(terms))

    @staticmethod
    def _choice(logw,rng):
        p=np.exp(logw)
        return int(rng.choice(len(p),p=p/p.sum()))

    def sample_hidden_given_N(self,totals,rng):
        w,p,ln=self.posterior(totals)
        if not np.isfinite(ln):
            return None
        j=self._choice(w,rng)
        return j,tuple(self._choice(x,rng) for x in p[j])

    def sample_allocation_given_N_and_hidden(self,totals,hidden,rng):
        g,idx=hidden
        out=[]
        for team,(side,k,n) in enumerate(zip(self.groups[g],idx,totals)):
            lam=side.shots[k]
            if n==0:
                s=np.zeros(len(lam),dtype=int)
            else:
                check(lam.sum()>0,"IMPOSSIBLE_HIDDEN_GIVEN_TOTAL")
                s=rng.multinomial(n,lam/lam.sum())
            pi=np.divide(side.goals[k],lam,out=np.zeros_like(lam),where=lam>0)
            out.append(dict(S=s.tolist(),G=rng.binomial(s,np.clip(pi,0,1)).tolist(),
                            R_B=side.handles[k].tolist(),sign=int(side.signs[k])))
        return out

    def sample(self,rng):
        group=int(rng.choice(len(self.groups),p=self.weights))
        rows=[]
        for side in self.groups[group]:
            k=int(rng.choice(len(side.weights),p=side.weights))
            lam=side.shots[k]
            s=rng.poisson(lam)
            pi=np.divide(side.goals[k],lam,out=np.zeros_like(lam),where=lam>0)
            rows.append(dict(S=s.tolist(),G=rng.binomial(s,np.clip(pi,0,1)).tolist(),
                             R_B=side.handles[k].tolist(),sign=int(side.signs[k]),index=k))
        return dict(component=group,sides=rows)

    def marginals(self,side,what="S",team=False):
        nodes,weight=[],[]
        for q,g in zip(self.weights,self.groups):
            p=g[side]
            data=p.mean(what)[:,None] if team else (p.shots if what=="S" else p.goals)
            nodes.append(data)
            weight.append(q*p.weights)
        return np.vstack(nodes),np.concatenate(weight)

    def joint_draws(self,n,seed):
        rng=np.random.default_rng(seed)
        group=rng.choice(len(self.groups),size=n,p=self.weights)
        values=np.zeros((n,4),dtype=int)
        for j,bucket in enumerate(self.groups):
            selected=np.flatnonzero(group==j)
            for i,side in enumerate(bucket):
                local=rng.choice(len(side.weights),size=len(selected),p=side.weights)
                g=rng.poisson(side.g[local])
                s=g+rng.poisson(np.maximum(0,side.s[local]-side.g[local]))
                values[selected,i]=s
                values[selected,i+2]=g
        return values

    def personal_draws(self,n,seed,sizes):
        rng=np.random.default_rng(seed)
        picked=rng.choice(len(self.groups),size=n,p=self.weights)
        count=sum(sizes)
        values=np.zeros((n,2*count),dtype=int)
        for j,bucket in enumerate(self.groups):
            selected=np.flatnonzero(picked==j)
            offset=0
            for side,size in zip(bucket,sizes,strict=True):
                local=rng.choice(len(side.weights),size=len(selected),p=side.weights)
                lam=side.shots[local,:size]
                goal=side.goals[local,:size]
                g=rng.poisson(goal)
                values[selected,offset:offset+size]=g+rng.poisson(np.maximum(0,lam-goal))
                values[selected,count+offset:count+offset+size]=g
                offset+=size
        return values


def mixture_grid(lambdas,weights,threshold=NUMERIC["tail_arc_tolerance"],minimum_k=0):
    """Для аналитической смеси отдельно оцениваем вероятность
    и первый момент в хвосте распределения."""
    x=np.asarray(lambdas,dtype=float)
    w=np.asarray(weights,dtype=float)
    check(x.ndim==2 and len(x)==len(w) and np.all(x>=0) and abs(w.sum()-1)<1e-8,"INVALID_GRID_INPUT")
    if not x.shape[1]:
        return np.empty((1,0)),np.empty(0),np.empty(0),np.empty(0),np.empty(0)
    peak=float(x.max())
    k=max(1,minimum_k,int(poisson.isf(threshold/max(peak,1),peak))+1)
    bound=float(peak*pdtrc(k-1,peak))
    while bound>threshold:
        k+=1
        bound=float(peak*pdtrc(k-1,peak))
    dens=np.empty((k+1,x.shape[1]))
    if peak<=650:
        running=np.exp(-x)
        dens[0]=w@running
        for j in range(1,k+1):
            running*=x/j
            dens[j]=w@running
    else:
        for j in range(k+1):
            dens[j]=w@np.exp(logpmf(j,x))
    tail=w@pdtrc(k,x)
    first=w@(x*pdtrc(k-1,x))
    mu=w@x
    variance=mu+w@np.square(x-mu)
    check(np.all(np.abs(dens.sum(axis=0)+tail-1)<1e-8) and np.all(first<=threshold*1.00001),
          "POISSON_MIXTURE_TAIL_OR_NORM")
    return dens,tail,first,mu,variance
