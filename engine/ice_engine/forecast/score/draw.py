from base64 import b64decode, b64encode
from math import exp, expm1, isfinite, log1p
from time import perf_counter
from zlib import compress, decompress

import numpy as np
from ice_engine.core.files import digest
from ice_engine.forecast.score import mixture as predictions
from ice_engine.forecast.score import scenarios
from ice_engine.forecast.score import team as team_law
from ice_engine.forecast.score.conditional import wdl
from ice_engine.forecast.versions import DrawCalibration as c
from ice_engine.source_archive import api
from ice_engine.team.parent import check


def valid_parameter(b):
    if not isfinite(b) or not c.DOMAIN[0]<=b<=c.DOMAIN[1]:
        raise ValueError("R6_DRAW_PARAMETER_OUTSIDE_FROZEN_DOMAIN")


def sum_outcomes(goals):
    w=wdl(goals)
    return np.asarray([w[k] for k in c.NAMES])


def tilt_pair(p,b):
    valid_parameter(b)
    if p.ndim!=2 or not p.size or np.any(~np.isfinite(p)) or np.any(p<0.) or abs(float(p.sum())-1.)>1e-9:
        raise ValueError("R6.INVALID_TEAM_GOAL_PROBABILITY")
    d=float(np.trace(p))
    if b==0. or d==0. or d==1.:
        return p.copy()
    result=p/(1.+expm1(b)*d)
    diagonal=np.arange(min(result.shape))
    result[diagonal,diagonal]*=exp(b)
    return result


def strict_lower(table,width):
    """Для каждой границы, включая ноль, находим вероятность того,
    что число голов строго меньше неё."""
    out=np.zeros((len(table),width))
    if width>1:
        out[:,1:]=table.cumsum(axis=1)[:,np.minimum(np.arange(width-1),table.shape[1]-1)]
    return out


def branch_masses(home,away,weights):
    """Вероятности победы хозяев, ничьей и победы гостей
    до поправки на число бросков."""
    nshape=(home.shape[1],away.shape[1])
    total=np.zeros((3,*nshape))
    for mass,h,a in zip(weights,home,away,strict=True):
        k=min(h.shape[1],a.shape[1])
        total[0]+=mass*(h@strict_lower(a,h.shape[1]).T)
        total[1]+=mass*(h[:,:k]@a[:,:k].T)
        total[2]+=mass*(strict_lower(h,a.shape[1])@a.T)
    return total


def goal_contraction(home,away,weights,factor,b):
    shape=(home.shape[2],away.shape[2])
    p=np.zeros(shape)
    for mass,h,a in zip(weights,home,away,strict=True):
        p+=mass*(h.T@factor@a)
    diagonal=np.arange(min(shape))
    p[diagonal,diagonal]*=exp(b)
    return p


class ConditionalDraw:
    def __init__(self,forecast):
        self.forecast=forecast
        self.team=forecast.team
        self.q=np.asarray(forecast.law.q)
        check(not forecast.fallback and all(v["certified"] for v in forecast.support)
              and forecast.law.gamma==1.,"R6_PARENT_FACTORIZATION_NOT_APPLICABLE")
        self.anchor=self.team.prepare()
        self.home,self.away=self.team.finite
        self.weights=self.team.weights
        masses=branch_masses(self.home,self.away,self.weights)
        total=masses.sum(axis=0)
        self.support=self.q>0.
        original_factor=forecast.law.a.ratio[1]
        closure=float(np.sum(np.abs(total*original_factor-self.q)))
        check(self.q.shape==total.shape and np.all(total[self.support]>0.) and
              np.all(masses>=0.) and np.all(np.isfinite(masses)) and closure<=1e-9 and
              abs(float(self.q.sum())-1.)<=1e-9,"R6_BASE_PAIR_CONTRACTION_MISMATCH")
        self.conditional=np.divide(masses,total,out=np.zeros_like(masses),where=total>0.)
        self.factor=np.divide(self.q,total,out=np.zeros_like(self.q),where=total>0.)
        self.draw=self.conditional[1]
        self.shot_mass=self.conditional*self.q
        self.anchor_wdl=sum_outcomes(self.anchor)
        d=forecast.law.a.norm[1]
        self.tail=float(d["tail_mass"])
        self.moment=float(d["tail_first_moment"])
        check(self.tail<=c.ANALYTIC["maximum_pair_tail"] and
              self.moment<=min(c.ANALYTIC["maximum_pair_first_moment"],c.ANALYTIC["maximum_personal_first_moment"]),
              "R6_PARENT_TAIL_CERTIFICATE_OUTSIDE_SCOPE")
        # Все слагаемые неотрицательны. Для оценки ошибки по формуле гамма
        # берём самую длинную цепочку префиксных и матричных сумм
        u=np.finfo(float).eps/2
        steps=4*max(self.q.shape)+2*len(self.weights)+16
        self.roundoff=float(steps*u/(1.-steps*u))
        self.d_error=float(4*self.team.error["conditional_closure"]+self.roundoff)
        self.base_l1=float(closure+abs(self.q.sum()-1.)+self.team.error["joint_g_l1"]+self.team.error["mass_error"])
        old_direct=self.shot_mass.sum(axis=(1,2))
        old_table=goal_contraction(self.home,self.away,self.weights,self.factor,0.)
        self.identity_error=max(float(np.abs(old_direct-self.anchor_wdl).max()),
                                float(np.abs(old_table-self.anchor).sum()))
        check(self.identity_error<=1e-8,"R6_B_ZERO_NOT_ANCHOR")

    def enclosure(self,b):
        valid_parameter(b)
        a=expm1(b)
        minimum=min(1.,exp(b))
        z_error=abs(a)*self.d_error
        # Оцениваем общую нижнюю границу Z и погрешность при обращении
        if minimum<=z_error:
            raise ArithmeticError("R6_NORMALIZER_NOT_POSITIVELY_BOUNDED")
        norm=z_error/(minimum-z_error)
        factor=exp(abs(b))
        return dict(tail=self.tail,tail_first_moment=self.moment,d_error=self.d_error,min_z=minimum,
            z_error=z_error,roundoff=self.roundoff,base_l1=self.base_l1,
            probability_error=self.tail+factor*(self.base_l1+self.d_error)+norm+self.roundoff,
            probability_error_anchor=self.tail+self.base_l1+self.d_error+self.roundoff)

    def normalizer(self,b):
        valid_parameter(b)
        return 1.+expm1(b)*self.draw

    def outcome(self,b):
        v=(self.shot_mass/self.normalizer(b)).sum(axis=(1,2))
        v[1]*=exp(b)
        return v

    def prepare(self,b):
        z=self.normalizer(b)
        p=goal_contraction(self.home,self.away,self.weights,self.factor/z,b)
        w=self.outcome(b)
        alternative=sum_outcomes(p)
        delta=float(np.max(np.abs(w-alternative)))
        proof=self.enclosure(b)
        check(np.all(np.isfinite(p)) and np.all(p>=0.) and
              max(abs(float(w.sum())-1.),abs(float(p.sum())-1.),delta)<=1e-8,
              "R6_ANALYTIC_TEAM_PAIR_AND_OUTCOME_DIFFER")
        return p,w,proof | dict(wdl_contraction_maxdiff=delta,b_zero_maxdiff=self.identity_error,
                               normalized_mass=float(p.sum()),q_mass=float(self.q.sum()))

    def moments(self):
        flat=np.ascontiguousarray(self.shot_mass.reshape(3,-1))
        axis=(2.*self.draw-1.).ravel()
        check(np.all(np.abs(axis)<=1.+1e-15),"R6_MOMENT_SUPPORT_OUTSIDE_UNIT_INTERVAL")
        power=np.ones_like(axis)
        result=np.empty((3,c.MOMENT_DEGREE+1))
        for k in range(c.MOMENT_DEGREE+1):
            result[:,k]=(flat*power).sum(axis=1)
            power*=axis
        return result

    def conditional_pair(self,n,b):
        n=api.counts(n,2)
        return tilt_pair(self.team.pair(n),b)

    def home_goals_at_least_two(self,b):
        z=self.normalizer(b)
        factor=np.zeros_like(self.q)
        for mass,h,a in zip(self.weights,self.home,self.away,strict=True):
            k=min(h.shape[1],a.shape[1])
            overall=h[:,2:].sum(axis=1)[:,None]*a.sum(axis=1)
            tie=h[:,2:k]@a[:,2:k].T
            factor+=mass*(overall+expm1(b)*tie)
        return factor*self.factor/z

    def exact_log_joint(self,n,m,b):
        n,m=api.counts(n,2),api.counts(m,2)
        valid_parameter(b)
        original=self.forecast.law.a.joint_team(n,m)[1]
        if not isfinite(original):
            return original
        inside=all(v<k for v,k in zip(n,self.q.shape,strict=True)) and self.support[n]
        d=float(self.draw[n]) if inside else float(np.trace(self.team.pair(n)))
        return original+b*(m[0]==m[1])-log1p(expm1(b)*d)


def polynomial_probabilities(moments,b,derivative=False):
    """Вычисляем интегралы для трёх исходов через равномерно
    сходящийся геометрический ряд."""
    valid_parameter(b)
    s=exp(b)
    r=(s-1.)/(s+1.)
    x=-r
    poly=np.zeros(moments.shape[:-1])
    slope=np.zeros_like(poly) if derivative else None
    for k in range(moments.shape[-1]-1,-1,-1):
        if slope is not None:
            slope=slope*x+poly
        poly=poly*x+moments[...,k]
    d=2./(1.+s)
    scale=np.array([d,d*s,d])
    p=poly*scale
    remainder=(abs(r)**moments.shape[-1]/(1.-abs(r)))*float(scale.max())
    if slope is None:
        return p,remainder
    log_slope=np.array([0.,1.,0.])-s/(1.+s)
    dp=scale*(slope*(-.5*(1.-r*r))+poly*log_slope)
    return p,dp,remainder


r=c.r5


def hybrid(law,b):
    f=law.forecast
    j,k=predictions.first_names(f)
    if j is None or k is None:
        return None
    kernel=f.law.kernels()[0]
    players=[f.keys[0][j],f.keys[1][k]]
    shots=float(kernel.marginals(law.q.sum(axis=1))[0][3:,j].sum())
    docs={}
    for method,coefficient in ((r.ANCHOR,0.),(c.DRAW,b)):
        weights=law.home_goals_at_least_two(coefficient).sum(axis=1)
        goals=float(weights.sum())
        check(goals>0. and 0.<=shots<=1.,"R6_HYBRID_BASE_MARGINS_INVALID")
        prob=float(kernel.marginals(weights/goals)[0][3:,j].sum()*goals)
        error=law.enclosure(coefficient)["probability_error"]
        # При неизменном ядре K_D переход к вероятности события со значениями
        # от 0 до 1 не увеличивает ошибку совместного распределения
        # бросков и голов
        check(0.<=prob<=min(shots,goals)+error,"R6_HYBRID_OUTSIDE_JOINT_EVENT_SUPPORT")
        docs[method]=dict(players=players,probability=prob,components=[shots,goals],product=shots*goals,error=error)
    return docs


def array(value):
    a=np.ascontiguousarray(value,dtype="<f8")
    return {"shape":list(a.shape),"f64_zlib":b64encode(compress(a.tobytes(),1)).decode("ascii")}


def load_array(record):
    return np.frombuffer(decompress(b64decode(record["f64_zlib"],validate=True)),dtype="<f8").reshape(record["shape"])


def issue(forecast,proof,spec):
    start=perf_counter()
    game=forecast.law.issued
    before=game["before"]
    cutoff=game["cutoff"]
    check(game["date"]==proof["date"] and before<proof["date"] and cutoff<=proof["date"],"R6_PREDICTOR_DATE_LEAK")
    check(forecast.coordinate==proof["coordinate"] and forecast.id==proof["game_id"],"R6_PREDICTOR_COORDINATE_MISMATCH")
    a=ConditionalDraw(forecast)
    identities=dict(game_id=forecast.id,date=proof["date"],season=proof["season"],section=proof["section"],
        coordinate=forecast.coordinate,teams=proof["teams"],before=before,cutoff=cutoff,keys=forecast.keys,
        parent_binding=forecast.binding(),nongoal_version=c.FORECASTS[c.r5.ANCHOR],
        q_sha256=team_law.hashed_array(a.q),q_json_sha256=digest(a.q.tolist()),
        kernel_sha256=digest(forecast.support),source_cutoffs=game["components"],
        recipe_sha256=spec["recipe"],support_sha256=spec["support"],outcomes_opened=False)
    if spec["mode"]=="CALIBRATION_INPUT":
        moments=a.moments()
        errors=[]
        for b in (c.DOMAIN[0],0.,.5,c.DOMAIN[1]):
            m,_=polynomial_probabilities(moments,b)
            errors.append(float(np.max(np.abs(m-a.outcome(b)))))
        check(max(errors)<1e-12,"R6_PORTABLE_WDL_MOMENTS_MISMATCH")
        core=dict(moments=array(moments),wdl_anchor=a.anchor_wdl.tolist(),checks=a.enclosure(0.),
                  conditional_probability_error=a.d_error,maximum_moment_test_error=max(errors),
                  b0_delta=a.identity_error)
    else:
        b=spec["b"]
        goal,v,cert=a.prepare(b)
        _,simple,_=team_law.tables(a.q,a.anchor,1.)
        core=dict(b=b,forecast_version=spec["forecast_version"],wdl_draw=v.tolist(),
                 wdl_anchor=a.anchor_wdl.tolist(),anchor_goals=array(a.anchor),goal_pair=array(goal),
                 simple_goal_pair=array(simple),q=array(a.q),draw_given_n=array(a.draw),
                 check=cert, goal_pair_sha256=team_law.hashed_array(goal),draw_given_n_sha256=team_law.hashed_array(a.draw))
    return identities | core | {"worker_seconds":perf_counter()-start}


def shared_draw(law,b,version,size,stream=0):
    seed,rng=initialize(c.SEED,version,law.forecast.id,stream,0)
    z=law.forecast.draw(size,seed)
    m,proposals=new_totals(law.team,z.volume,z.goal_volume,b,rng)
    sides=[]
    for i,side in enumerate(z.sides):
        u=rng.random(side.shots.shape)
        g,_=scenarios.allocate_checked(side.shots,z.conversion[i],m[:,i],u,marginal=False)
        check(np.array_equal(g.sum(axis=1),m[:,i]),"R6_SCENARIO_NEW_GOAL_COUNT")
        side.validate(z.volume[:,i])
        sides.append((g,u))
    return z,m,sides,proposals


def new_totals(team,n,old,b,rng):
    """Отбор из C0 при том же n. Значение X сохраняем при каждом повторе."""
    m=old.copy()
    waiting=np.arange(len(n))
    proposals=0
    envelope=max(0.,b)
    if b==0.:
        return m,len(m)
    while len(waiting)>0:
        proposals+=len(waiting)
        p=m[waiting]
        accept=rng.random(len(waiting))<np.exp(b*(p[:,0]==p[:,1])-envelope)
        waiting=waiting[~accept]
        if len(waiting):
            m[waiting]=team.sample(n[waiting],rng)
    check(np.all((m>=0)&(m<=n)),"R6_REJECTION_OUTSIDE_GOAL_SUPPORT")
    return m,proposals


def initialize(seed,identity,g,stream,block):
    master=np.random.SeedSequence([seed,g,stream,block,*bytes.fromhex(identity)])
    a,b=master.spawn(2)
    return int(a.generate_state(1,dtype=np.uint64)[0]),np.random.default_rng(b)
