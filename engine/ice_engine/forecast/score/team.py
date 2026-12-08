from hashlib import sha256
from math import isfinite, log, log1p

import numpy as np
from ice_engine.forecast.score.conditional import wdl
from ice_engine.forecast.versions import GoalMixture as c
from ice_engine.source_archive import api
from ice_engine.team.parent import check


def prefix(grid):
    return grid.cumsum(axis=0).cumsum(axis=1)


def aligned(arr,shape):
    padded=np.zeros(shape,dtype=float)
    n=min(len(arr),shape[0])
    m=min(arr.shape[1],shape[1])
    padded[:n,:m]=arr[:n,:m]
    return padded


def tables(q,p0,alpha):
    """Возвращаем Z по осям бросков и распределения голов
    обеих команд по осям счёта."""
    check(q.ndim==p0.ndim==2 and min(*q.shape,*p0.shape)>0 and 0.<=alpha<=1. and
          np.all(np.isfinite(q)) and np.all(np.isfinite(p0)) and np.all(q>=0.) and np.all(p0>=0.) and p0[0,0]>0.,
          "R4_INVALID_FEASIBLE_PAIR_TABLE")
    grid=prefix(p0)
    z=grid[np.minimum(np.arange(q.shape[0]),p0.shape[0]-1)[:,None],
           np.minimum(np.arange(q.shape[1]),p0.shape[1]-1)]
    weighted=np.divide(q,z,out=np.zeros_like(q),where=z>0.)
    check(np.all((q==0.)|(z>0.)) and np.all(np.isfinite(weighted)),"R4_UNDEFINED_FEASIBLE_GOAL_BRANCH")
    suffix=prefix(weighted[::-1,::-1])[::-1,::-1]
    b=p0*aligned(suffix,p0.shape)
    return z,b,(1.-alpha)*p0+alpha*b


def hashed_array(value):
    return sha256(np.ascontiguousarray(value,dtype="<f8").tobytes()).hexdigest()


class Team:
    def __init__(self,forecast,alpha=c.ALPHA):
        check(not forecast.fallback and all(r["certified"] for r in forecast.support),"R4_UNPROVEN_GOAL_SUPPORT")
        self.forecast=forecast
        self.old=forecast.team
        self.alpha=alpha
        self.q=forecast.law.q
        self.p0=self.old.prepare()
        d=forecast.law.a.norm[1]
        self.tail=float(d["tail_mass"])
        self.moment=float(d["tail_first_moment"])
        check(self.tail<=c.NUMERICAL["maximum_pair_tail"] and
              self.moment<=min(c.NUMERICAL["maximum_pair_first_moment"],c.NUMERICAL["maximum_personal_first_moment"]),
              "R4_PARENT_TAIL_LIMIT")
        self.z,self.b,self.goals=tables(self.q,self.p0,alpha)
        self.prefix=prefix(self.p0)
        self.away_prefix=self.p0.cumsum(axis=1)
        # При интегрировании P0 отдельно оцениваем ошибки массы и свёртки.
        # Оценка хвоста учитывает пропущенную вероятность бросков и голов.
        # Для каждой оси добавляем ошибку суммирования
        roundoff=8*np.finfo(float).eps*sum(self.p0.shape)
        self.p_error=self.tail+float(self.old.error["joint_g_l1"])+float(self.old.error["mass_error"])+roundoff
        minimum=float(self.z[self.q>0.].min())
        check(minimum>self.p_error,"NUMERICALLY_UNCERTAIN_Z_LOWER")
        amplified=self.p_error/max(minimum-self.p_error,1e-300)
        self.mass_error=float(self.tail+self.p_error+2*alpha*amplified+roundoff)
        self.z_minimum=minimum
        best=float(np.abs(self.goals-self.p0).sum()/2)
        upper=float(alpha*np.sum(self.q*np.maximum(0.,1.-self.z)))
        check(abs(self.b.sum()-self.q.sum())<=1e-9 and abs(self.goals.sum()-1.)<=1e-9 and best<=upper+self.mass_error,
              "R4_TEAM_NORMALIZATION_OR_TV_BOUND")
        old_w,new_w=wdl(self.p0),wdl(self.goals)
        self.certificate=dict(z_minimum=minimum,z_lower=minimum-self.p_error,z_maximum=float(self.z.max()),
            z_upper=min(1.,float(self.z.max())+self.p_error),p0_zero=float(self.p0[0,0]),tail=self.tail,
            first_moment=self.moment,p0_l1_enclosure=self.p_error,mixture_l1_enclosure=self.mass_error,
            shots_mass=float(self.q.sum()),p0_mass=float(self.p0.sum()),branch_mass=float(self.b.sum()),
            mixture_mass=float(self.goals.sum()),tv=best,tv_upper=upper,
            wdl_max_abs_change=max(abs(new_w[k]-old_w[k]) for k in old_w),
            expected_goals_change=[float(np.arange(self.p0.shape[i])@(self.goals-self.p0).sum(axis=1-i)) for i in (0,1)],
            q_sha256=hashed_array(self.q),p0_sha256=hashed_array(self.p0),goals_sha256=hashed_array(self.goals))

    def feasible(self,n):
        h,a=(min(k,d-1) for k,d in zip(n,self.p0.shape,strict=True))
        z=float(self.prefix[h,a])
        if z<=self.p_error:
            raise ArithmeticError("NUMERICALLY_UNCERTAIN_Z_LOWER")
        return self.p0[:h+1,:a+1]/z,z

    def pair(self,n):
        n=api.counts(n,2)
        if not isfinite(self.forecast.law.a.volume_logs(n)[1]):
            raise ValueError("UNDEFINED_CONDITIONAL")
        old=self.old.pair(n)
        b,z=self.feasible(n)
        mix=(1.-self.alpha)*old+self.alpha*aligned(b,old.shape)
        check(abs(float(mix.sum())-1.)<=1e-9,"R4_CONDITIONAL_PAIR_NOT_NORMALIZED")
        return old,mix,z

    def joint(self,n,m):
        n,m=api.counts(n,2),api.counts(m,2)
        if any(x>k for x,k in zip(m,n,strict=True)):
            return dict(status="STRUCTURAL_ZERO",log_probability=None,probability=0.)
        law=self.forecast.law.a
        log_q=law.volume_logs(n)[1]
        orig=law.joint_team(n,m)[1]
        if not isfinite(log_q):
            return dict(status="STRUCTURAL_ZERO",log_probability=None,probability=0.)
        if not isfinite(orig) or any(x>=k for x,k in zip(m,self.p0.shape,strict=True)):
            return dict(status="NUMERICALLY_UNCERTAIN",reason="ALLOWED_SCORE_OUTSIDE_PROVEN_NUMERICAL_GRID")
        h,a=(min(x,k-1) for x,k in zip(n,self.p0.shape,strict=True))
        z=float(self.prefix[h,a])
        zg,zl=min(1.,z+self.p_error),z-self.p_error
        p0=float(self.p0[m])
        if p0<=self.p_error or zl<=0.:
            return dict(status="NUMERICALLY_UNCERTAIN",reason="SCORE_OR_NORMALIZER_MASS_UNRESOLVED",z=z,p0=p0)
        lc0=float(orig-log_q)
        lp0=log(p0)
        lc=float(logmix(lc0,lp0-log(z),self.alpha))
        # Для независимой проверки C0 повторяем расчёт на сетке бросков
        # по апостериорному распределению общей ветви A11
        if all(k<d for k,d in zip(n,self.q.shape,strict=True)):
            base=self.forecast.law.a
            h0,a0=n
            g0,g1=m
            w=self.old.weights
            den=sum(w[k]*b[0][h0]*b[1][a0] for k,b in enumerate(base.team))
            num=float((w*self.old.finite[0][:,h0,g0])@self.old.finite[1][:,a0,g1])
            if den>0. and num>0.:
                alt=log(num/den)
            else:
                alt=log(float(self.old.pair(n)[m]))
        else:
            alt=log(float(self.old.pair(n)[m]))
        error=abs(orig-log_q-alt)
        check(error<=c.NUMERICAL["reference_nll_abs"],"R4_ORIGINAL_NLL_CONTRACTION_CHANGED")
        lower=logmix(lc0-error,log(p0-self.p_error)-log(zg),self.alpha)+log_q
        upper=logmix(lc0+error,log(p0+self.p_error)-log(zl),self.alpha)+log_q
        ll=log_q+lc
        uncertainty=float(max(ll-lower,upper-ll,0.))
        bound=float(-log_q-logmix(lc0,lp0,self.alpha))
        check(-ll<=bound+1e-9,"R4_CONSERVATIVE_NLL_BOUND_VIOLATED")
        return dict(status="OK" if uncertainty<=c.NUMERICAL["full_joint_nll_abs"] else "NUMERICALLY_UNCERTAIN",
                    n=list(n),m=list(m),log_q=float(log_q),log_c0=lc0,log_p0=lp0,z=z,z_bounds=[zl,zg],
                    log_probability=float(ll),log_conditional=lc,reference_nll=float(-orig),exact_nll=float(-ll),
                    bound_nll=bound,numerical_error=uncertainty,reference_contraction_error=error)

    def goals_for_home_event(self):
        base=self.forecast.law.a
        home=self.old.finite[0][:,:,2:].sum(axis=2)
        away=np.asarray([v[1] for v in base.team])
        exact=(home*self.old.weights[:,None]).T@away*base.ratio[1]
        eligible=self.p0.copy()
        eligible[:2,:]=0.
        hh=np.minimum(np.arange(self.q.shape[0]),self.p0.shape[0]-1)
        aa=np.minimum(np.arange(self.q.shape[1]),self.p0.shape[1]-1)
        restricted=prefix(eligible)[hh[:,None],aa]
        branch=self.q*restricted/self.z
        return exact,(1.-self.alpha)*exact+self.alpha*branch


def logmix(a,b,alpha):
    if alpha==0.:
        return a
    if alpha==1.:
        return b
    return np.logaddexp(log1p(-alpha)+a,log(alpha)+b)
