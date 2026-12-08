import numpy as np
from ice_engine.forecast.allocation.counts import categorical


def sample_counts(kernel, totals, rng):
    """Выборка из K_D с однократным расчётом весов квот для каждого n."""
    n = np.asarray(totals, dtype=int)
    if n.ndim != 1 or np.any(n < 0):
        raise ValueError("R3_INVALID_SHOT_VOLUME")
    result = np.zeros((len(n),len(kernel.geometry.keys)),dtype=np.int32)
    if not len(n):
        return result
    cap = int(n.max())
    if cap > kernel.cap:
        kernel = kernel.extended(cap)
    ix = np.arange(cap+1)
    cells = np.asarray([(a,j,f,d) for j,(f,d,allowed) in enumerate(kernel.cells) for a in (0,1) if allowed[a]])
    totals, inverse = np.unique(n,return_inverse=True)
    rest = totals[:,None]-ix
    pos = np.maximum(rest,0)
    feasible = rest>=0
    mass = np.column_stack([(kernel.pairs[j,ix]*kernel.extra[a,pos]*feasible).sum(axis=1)
                            for a,j,_,_ in cells])
    for begin in range(0,len(n),256):
        stop = min(begin+256,len(n))
        chosen = inverse[begin:stop]
        a,j,f,d = cells[categorical(mass[chosen],rng)].T
        sub = n[begin:stop]
        nd = categorical(kernel.pairs[j[:,None],ix]*kernel.extra[a[:,None],pos[chosen]]*feasible[chosen],rng)
        nr = sub-nd
        diff = nd[:,None]-ix
        nf = categorical(kernel.f.mass[f[:,None],ix]*kernel.d.mass[d[:,None],np.maximum(diff,0)]*(diff>=0),rng)
        diff = nr[:,None]-ix
        na = categorical(kernel.a.mass[a[:,None],ix]*kernel.r.mass[0,np.maximum(diff,0)]*(diff>=0),rng)
        for role,count,used in ((kernel.f,nf,f),(kernel.d,nd-nf,d),(kernel.a,na,a),(kernel.r,nr-na,np.zeros_like(a))):
            role.sample(count,used,rng,result[begin:stop])
    return result
