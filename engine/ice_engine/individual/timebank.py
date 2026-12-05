from dataclasses import dataclass
import numpy as np
from ice_engine.roster import bank as clock
from .contract import NUMERIC, RESIDUALS
from .parent import check


@dataclass
class TimeSide:
    team: str
    keys: list
    weights: np.ndarray
    fixed: np.ndarray
    plus: np.ndarray
    minus: np.ndarray
    handles: np.ndarray
    budgets: np.ndarray
    anonymous_fixed: np.ndarray
    anonymous_plus: np.ndarray
    anonymous_minus: np.ndarray
    anonymous_roles: np.ndarray
    checked: int
    exact_budget: bool

    def arrays(self, random=False):
        if random:
            return np.vstack([self.plus,self.minus]),np.tile(self.weights/2,2),np.tile(self.handles,(2,1)),np.repeat([1,-1],len(self.weights))
        return self.fixed,self.weights,self.handles,np.zeros(len(self.weights),dtype=int)

    def anonymous(self):
        return np.vstack((self.anonymous_plus,self.anonymous_minus)),np.tile(self.anonymous_roles,(2,1))


def quadrature(law,n,seed,game_id,side_index):
    atoms=np.asarray(law["mass"],dtype=np.float64)/law["denominator"]
    if n is None or n>=len(atoms):
        return atoms,True
    c=np.cumsum(atoms)
    c[-1]=1.
    support=np.asarray(law["atoms"],dtype=float)
    edges=np.r_[0.,(np.arange(1,n)+clock.rng(seed,game_id,side_index).uniform(-.25,.25,n-1))/n,1.]
    left=np.r_[0.,c[:-1]]
    result=np.zeros_like(atoms)
    for lo,hi in zip(edges[:-1],edges[1:]):
        portion=np.maximum(0,np.minimum(hi,c)-np.maximum(lo,left))
        total=hi-lo
        mean=float(portion@support/total)
        right=int(np.clip(np.searchsorted(support,mean,side="left"),0,len(atoms)-1))
        low=max(0,right-1)
        if low==right:
            result[right]+=total
        else:
            frac=float(np.clip((mean-support[low])/(support[right]-support[low]),0,1))
            result[low]+=total*(1-frac)
            result[right]+=total*frac
    check(abs(float(result@support-atoms@support))<=1e-8,"INDIVIDUAL_BUDGET_QUADRATURE_MEAN_CHANGED")
    return result,False


def take(values,slots,size):
    named=[i for i in slots if i>=0]
    result=np.zeros((len(values),size+2),dtype=np.int32)
    result[:,named]=values[:,:len(named)]
    r=np.asarray(slots)
    for i,key in enumerate((-1,-2)):
        result[:,size+i]=values[:,r==key].sum(axis=1)
    return result


def expand(side,roster,law,recipe,index,quadratures,seed):
    ids=[p[0] for p in side["nodes"]]
    check(ids==sorted(set(ids)),f"INDIVIDUAL_NON_UNIQUE_CANDIDATE_ORDER. {recipe['game_id']}")
    mass,is_exact=quadrature(law,quadratures,seed,recipe["game_id"],index)
    result=[[],[],[]]
    weights,handles,all_b=[],[],[]
    anonymous_values=[[],[],[]]
    anonymous_roles=[]
    maximum_capacity=(max(law["atoms"])+clock.MAX_SLOT-1)//clock.MAX_SLOT
    anon_width=max(sum(k<0 for k in slots)+max(0,maximum_capacity-len(slots)) for slots,_ in roster["rosters"])
    count=0
    for ri,indices,slots,b,_,(fixed,plus,minus,_),_ in clock.side_blocks(
            side,roster,law,recipe["share_error_fraction"],recipe["random_seed"],recipe["game_id"],index):
        count+=len(indices)
        use=mass[indices]>0
        if not use.any():
            continue
        check(all(side["nodes"][k][7] for k in slots if k>=0) and len({k for k in slots if k>=0})==sum(k>=0 for k in slots),
              "INDIVIDUAL_PARENT_TIME_ACTIVE_SLOT_MISMATCH")
        for vector,acc in zip((fixed,plus,minus),result):
            acc.append(take(vector[use],slots,len(ids)))
        codes=np.asarray(slots,dtype=int)
        anon=codes<0
        pad=anon_width-int(anon.sum())
        for vector,values in zip((fixed,plus,minus),anonymous_values):
            values.append(np.pad(vector[use][:,anon],((0,0),(0,pad))))
        labels=np.pad(-codes[anon],(0,pad))
        anonymous_roles.append(np.broadcast_to(labels,(int(use.sum()),anon_width)))
        handles.extend([ri,int(j)] for j in indices[use])
        rw=roster["rosters"][ri][1]/roster["denominator"]
        weights.extend((mass[indices[use]]*rw).tolist())
        all_b.extend(b[use].tolist())
    v=[np.vstack(a) for a in result]
    p=np.asarray(weights)
    check(count==len(roster["rosters"])*len(law["atoms"]) and abs(p.sum()-1)<1e-10 and np.all(p>0)
          and np.array_equal(v[1]+v[2],2*v[0]) and all(np.array_equal(x.sum(axis=1),all_b) for x in v),
          "INDIVIDUAL_PARENT_TIME_CONSERVATION_OR_MASS")
    anon_time=[np.vstack(a) for a in anonymous_values]
    return TimeSide(side["team"],ids+list(RESIDUALS),p,*v,np.asarray(handles,dtype=int),
                    np.asarray(all_b,dtype=int),*anon_time,np.vstack(anonymous_roles),count,is_exact)


def expansion(params,rosters,budgets,recipe,n=NUMERIC["production_nodes"],seed=NUMERIC["budget_seed"]):
    check(params["id"]==recipe["game_id"]==rosters["id"]==budgets["id"],"INDIVIDUAL_BANK_KEY_MISMATCH")
    active=[{p[0] for p in row["nodes"] if p[7]} for row in params["sides"]]
    check(not active[0]&active[1],"INDIVIDUAL_DUAL_TEAM_ACTIVE_PLAYER")
    return [expand(s,r,b,recipe,i,n,seed) for i,(s,r,b) in enumerate(
        zip(params["sides"],rosters["sides"],budgets["sides"],strict=True))]
