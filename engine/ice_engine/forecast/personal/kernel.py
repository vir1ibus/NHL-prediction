from math import comb,fsum,lgamma,log,log1p
import numpy as np
from numba import njit
from ice_engine.forecast.score.goals import allocation_exact
from ice_engine.team.parent import check


def rates(total,role,individual,tau):
    s,g=total
    if not s:
        raise ValueError("NO_HISTORY_FOR_RATE")
    check(0<=g<=s and tau>0,"R7_INVALID_COUNTS_OR_SMOOTHING")
    league=(g+.5)/(s+1)
    if role is None:
        p=league
    else:
        sr,gr=role
        check(0<=gr<=sr<=s,"R7_INVALID_ROLE_COUNTS")
        p=(gr+200*league)/(sr+200)
    si,gi=individual
    check(0<=gi<=si<=s,"R7_INVALID_PERSONAL_COUNTS")
    return league,p,p if si==0 or tau==float("inf") else (gi+tau*p)/(si+tau)


def log_choice(n,j):
    return lgamma(n+1)-lgamma(j+1)-lgamma(n-j+1)


@njit(cache=True)
def _log_coefficient(shots, log_odds, k):
    """Логарифм коэффициента при x в степени k
    в произведении (1 + odds*x) по броскам."""
    values = np.full(k+1, -np.inf)
    values[0] = 0.
    processed = 0
    for i in range(len(shots)):
        for _ in range(shots[i]):
            processed += 1
            for j in range(min(processed, k), 0, -1):
                values[j] = np.logaddexp(values[j], values[j-1] + log_odds[i])
    return values[k]


def conditional_log(shots, goals, p):
    """Логарифм вероятности распределения при известной общей сумме."""
    shots, goals, p = tuple(shots), tuple(goals), tuple(p)
    if not len(shots) == len(goals) == len(p):
        raise ValueError("R7_INVALID_CONDITIONAL_COORDINATES")
    s, g, odds = [], [], []
    impossible = False
    for n, y, probability in zip(shots, goals, p, strict=True):
        if type(n) is not int or type(y) is not int or not 0 <= y <= n or not 0 <= probability <= 1:
            raise ValueError("R7_INVALID_CONDITIONAL_COORDINATES")
        if probability in (0., 1.):
            impossible |= y != (n if probability else 0)
        elif n:
            s.append(n)
            g.append(y)
            odds.append(log(probability) - log1p(-probability))
    if impossible:
        return float("-inf")
    capacity, k = sum(s), sum(g)
    if k in (0, capacity) or len(s) == 1:
        return 0.
    # Условие на число промахов даёт ту же вероятность распределения
    if k > capacity-k:
        g = [n-y for n, y in zip(s, g)]
        odds = [-value for value in odds]
        k = capacity-k
    log_odds = np.asarray(odds) - max(odds)
    numerator = fsum(log(comb(n, y)) + y*w for n, y, w in zip(s, g, log_odds))
    if k == 1:
        normalizer = np.logaddexp.reduce([log(n)+w for n, w in zip(s, log_odds)])
    else:
        normalizer = _log_coefficient(np.asarray(s), log_odds, k)
    value = float(numerator - normalizer)
    check(np.isfinite(value) and value <= 1e-12, "R7_CONDITIONAL_LOG_NORMALIZER_UNRESOLVED")
    return min(0., value)


def residual_kernel_parent(shots,p,m,r):
    """Логарифм вероятности исходного вектора остатков
    при заданных бросках и сумме m."""
    s,p,r=tuple(shots),tuple(p),tuple(r)
    if len(r)!=4 or len(p)!=len(s) or len(s)<4 or type(m) is not int or not 0<=m<=sum(s):
        raise ValueError("R7_INVALID_RESIDUAL_COORDINATES")
    n=len(s)-4
    k=m-sum(r)
    if not 0<=k<=sum(s[:n]):
        return float("-inf")
    try:
        parent,_=allocation_exact(s,p,m)
        names,_=allocation_exact(s[:n],p[:n],k)
    except ValueError as e:
        if str(e)=="UNDEFINED_CONDITIONAL":
            # У невозможного остатка вероятность равна нулю
            allocation_exact(s,p,m)
            return float("-inf")
        raise
    terms=[]
    for si,pi,gi in zip(s[n:],p[n:],r,strict=True):
        if type(gi) is not int or not 0<=gi<=si or pi==0. and gi or pi==1. and gi!=si:
            return float("-inf")
        terms.append(0. if pi in (0.,1.) else log_choice(si,gi)+gi*log(pi)+(si-gi)*log1p(-pi))
    result=fsum(terms)+names-parent
    check(np.isfinite(result) and result<=1e-12,"R7_RESIDUAL_LOG_NORMALIZATION")
    return min(0.,result)


def effective(parent,replacement):
    a,b=np.asarray(parent,dtype=float),np.asarray(replacement,dtype=float)
    if b.ndim!=1 or a.shape[-1]!=len(b) or np.any(~np.isfinite(a)) or np.any((a<0.)|(a>1.)) or np.any(~np.isfinite(b)) or np.any((b<=0.)|(b>=1.)):
        raise ValueError("R7_INVALID_ODDS")
    return np.where((a==0.)|(a==1.),a,b)


@njit(cache=True)
def _named_probabilities(shots,k,chances,chosen,cap,degree):
    """Оценка распределений по Рао и Блэквеллу.
    Короткие префиксы и суффиксы полинома вычисляем точно."""
    methods,columns=chances.shape
    output=np.zeros((methods,cap+1,columns))
    event=np.zeros((methods,len(shots)))
    factors=np.zeros((columns,degree+1))
    suffix=np.zeros((columns+1,degree+1))
    prefix=np.zeros(degree+1)
    fixed=np.zeros(columns,np.int64)
    reach=np.zeros(columns,np.int64)
    odds=chances/(1.-chances)
    for row in range(len(shots)):
        total=k[row]
        if total==0:
            continue
        x=shots[row]
        capacity=x.sum()
        if total<0 or total>capacity:
            raise ValueError("R7_NAMED_TOTAL_OUTSIDE_SUPPORT")
        for method in range(methods):
            if total==capacity:
                for j in range(columns):
                    if x[j]>0:
                        output[method,x[j],j]+=1.
                if chosen>=0 and x[chosen]>0:
                    event[method,row]=1.
                continue
            scale=0.
            for j in range(columns):
                if x[j]>0:
                    scale=max(scale,odds[method,j])
            if scale<=0.:
                raise ValueError("R7_NAMED_ZERO_NORMALIZER")
            suffix[columns,:]=0.
            suffix[columns,0]=1.
            for j in range(columns-1,-1,-1):
                coeff=factors[j]
                cap_j=min(total,x[j])
                reach[j]=cap_j
                coeff[0]=1.
                rate=odds[method,j]/scale
                for q in range(1,cap_j+1):
                    coeff[q]=coeff[q-1]*(x[j]+1-q)/q*rate
                for d in range(total+1):
                    subtotal=0.
                    for q in range(min(d,cap_j)+1):
                        subtotal+=coeff[q]*suffix[j+1,d-q]
                    suffix[j,d]=subtotal
            z=suffix[0,total]
            if not np.isfinite(z) or z<=0.:
                raise ValueError("R7_NAMED_POSITIVE_MASS_UNRESOLVED")
            prefix[:]=0.
            prefix[0]=1.
            for j in range(columns):
                coeff=factors[j]
                cap_j=reach[j]
                if cap_j==0:
                    continue
                for q in range(1,cap_j+1):
                    subtotal=0.
                    for d in range(total-q+1):
                        subtotal+=prefix[d]*suffix[j+1,total-q-d]
                    probability=coeff[q]*subtotal/z
                    output[method,q,j]+=probability
                    if j==chosen:
                        event[method,row]+=probability
                for d in range(total,0,-1):
                    for q in range(1,min(d,cap_j)+1):
                        prefix[d]+=coeff[q]*prefix[d-q]
    for method in range(methods):
        for j in range(columns):
            total=0.
            for q in range(1,cap+1):
                total+=output[method,q,j]
            output[method,0,j]=len(shots)-total
    return output,event


def named_probabilities(shots,k,chances,chosen):
    shots,k,chances=map(np.ascontiguousarray,(shots,k,chances))
    count=int(k.max(initial=0))
    check(shots.ndim==2 and k.shape==(len(shots),) and chances.ndim==2 and shots.shape[1]==chances.shape[1] and
          np.all((0.<chances)&(chances<1.)) and np.all(shots>=0) and np.all((0<=k)&(k<=shots.sum(axis=1))),
          "R7_COMPILED_NAMED_SCOPE_OR_SUPPORT")
    if not shots.shape[1]:
        return np.zeros((len(chances),1,0)),np.zeros((len(chances),len(k)))
    cap=min(count,int(shots.max(initial=0)))
    p,event=_named_probabilities(shots,k,chances,chosen,cap,count)
    p/=len(shots)
    # Число нулей равно объёму выборки за вычетом положительных значений.
    # Поправка на округление не должна добавлять наблюдения
    # в редкую категорию
    check(float(p.min())>=-1e-12 and
          np.max(np.abs(p.sum(axis=1)-1.))<=1e-8 and
          np.max(np.abs(np.einsum("mki,k->m",p,np.arange(p.shape[1]))-k.mean()))<=1e-8,
          "R7_NAMED_PMF_MASS_OR_TOTAL_CHANGED")
    p[:,0]=np.maximum(0.,p[:,0])
    return p,event
