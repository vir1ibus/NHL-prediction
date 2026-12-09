from collections import Counter
from math import comb
import numpy as np
from numba import njit
from ice_engine.forecast.allocation.roster import RoleCompatibility
from ice_engine.forecast.counts.volume import log_poisson
from ice_engine.team.parent import check

MAX_BYTES = 16 * 1024**2
MAX_COUNT = 512


def exact_prior(rates, weights, totals):
    p = log_poisson(rates, totals[:,None])
    return np.exp(p - p.max(axis=1,keepdims=True)) * weights


@njit(cache=True)
def prefix_table(free, quota):
    rows,players=free.shape
    prefix=np.empty((players+1,rows,quota+1))
    for row in range(rows):
        prefix[0,row,0]=1.
        for q in range(1,quota+1):
            prefix[0,row,q]=0.
    for i in range(players):
        for row in range(rows):
            prefix[i+1,row,0]=1.
            weight=free[row,i]
            for q in range(1,quota+1):
                prefix[i+1,row,q]=prefix[i,row,q]+weight*prefix[i,row,q-1]
    return prefix


@njit(cache=True)
def state_mass(prior,quota,required,first_all,first_none,first_some,second_all,second_some):
    output=np.empty_like(prior)
    for row in range(len(prior)):
        for j in range(len(quota)):
            f,d=quota[j]
            if required[row]:
                a=first_some[row,f]*second_all[row,d]+first_none[row,f]*second_some[row,d]
            else:
                a=first_all[row,f]*second_all[row,d]
            output[row,j]=prior[row,j]*a
    return output


class BoundedRole(RoleCompatibility):
    def __init__(self, original, required, quota):
        self.required=required
        log_named=original.named
        log_a=original.slots[-1] if original.anonymous else 0.
        scale=max(float(log_named.max(initial=-np.inf)),float(log_a))
        self.weights=np.exp(log_named-scale)
        self.anonymous=original.anonymous
        anon=np.exp(log_a-scale)
        k=np.arange(quota+1)
        self.count=required.sum(axis=1)
        self.free=(~required)*self.weights
        self.prefix=prefix_table(self.free,quota)
        w_req=np.prod(np.where(required,self.weights,1.),axis=1)
        den=np.exp(original.prefix[-1,:quota+1]-scale*k)
        check(np.all(den>0.) and np.all(np.isfinite(den)),"T10R1_INVALID_ROSTER_COEFFICIENT")
        aa=np.arange(min(quota,self.anonymous)+1)
        index=k[None,:,None]-self.count[:,None,None]-aa[None,None,:]
        coeff=np.asarray([comb(self.anonymous,int(a))*anon**a for a in aa])
        self.t=self.prefix[-1][np.arange(len(required))[:,None,None],np.maximum(index,0)]*coeff
        self.t*=(index>=0)*(w_req[:,None,None]/den[None,:,None])
        self.none=self.t[:,:,0]
        self.some=self.t[:,:,1:].sum(axis=2)
        self.all=self.none+self.some


class GamePrior:
    """Кэшируем множитель, который не зависит от выбора игроков,
    участвующих в событии."""
    def __init__(self, reduce_buffers=True, *, role_type=None):
        self.role_type = role_type or (BoundedRole if reduce_buffers else RoleCompatibility)
        self.banks = {}
        self.counts = Counter()
        self.bytes = 0
        self.reduce_buffers = reduce_buffers

    @staticmethod
    def key(side):
        rates, weights = (np.ascontiguousarray(v) for v in (side.s,side.weights))
        return (side.team, tuple(side.keys), rates.shape, rates.dtype.str, rates.tobytes(),
                weights.shape, weights.dtype.str, weights.tobytes())

    def prior(self, side, n):
        self.counts.update(requests=1, input_rows=len(n))
        key = self.key(side)
        cap = int(n.max(initial=0))
        table = self.banks.get(key)
        old_count = len(table) if table is not None else 0
        if cap < old_count:
            self.counts.update(hits=1, reused_rows=len(n))
            return table[n]
        bytes_new = (cap + 1 - old_count) * len(side.weights) * 8
        if cap > MAX_COUNT or self.bytes + bytes_new > MAX_BYTES or key not in self.banks and len(self.banks) == 2:
            self.counts.update(fallbacks=1, computed_rows=len(n))
            return exact_prior(side.s,side.weights,n)
        extension = exact_prior(side.s,side.weights,np.arange(old_count,cap+1,dtype=n.dtype))
        table = extension if table is None else np.concatenate((table,extension),axis=0)
        self.banks[key] = table
        self.bytes += bytes_new
        self.counts.update(misses=1, computed_rows=len(extension), reused_rows=int(np.count_nonzero(n < old_count)))
        return table[n]

    def compatible(self, side, s):
        x = np.asarray(s)
        named = x[:,:side.named_count] > 0
        supported = np.zeros(side.named_count,dtype=bool)
        subsets = []
        for j,r in enumerate(side.roles):
            supported[r.indices] = True
            subsets.append(self.role_type(r,named[:,r.indices],int(side.quotas[:,j].max())))
        check(not np.any(named[:,~supported]) and not np.any(x[:,-3:][:,side.rare_shots==0.] > 0),
              "T10R1_REVERSE_ROSTER_FORBIDDEN_COORDINATE")
        first,second = subsets
        required = x[:,-4] > 0
        prior=self.prior(side,x.sum(axis=1))
        if self.reduce_buffers:
            state=state_mass(prior,side.quotas,required,first.all,first.none,first.some,second.all,second.some)
        else:
            hf,hd=side.quotas.T
            no_requirement=first.all[:,hf]*second.all[:,hd]
            some=first.some[:,hf]*second.all[:,hd]+first.none[:,hf]*second.some[:,hd]
            state=prior*np.where(required[:,None],some,no_requirement)
        check(np.all(state.sum(axis=1)>0.),"T10R1_L_UNDEFINED_ON_F")
        return state,subsets,required
