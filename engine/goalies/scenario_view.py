from math import fsum, isfinite

import numpy as np


def probability(value):
    if not isfinite(value) or not -1e-12 <= value <= 1+1e-12:
        raise ValueError("Invalid scenario probability")
    return min(1., max(0., float(value)))


def diagnostics(weights, trials):
    w = np.asarray(weights,dtype=float)
    if w.ndim!=1 or not len(w) or not np.isfinite(w).all() or (w<0).any():
        raise ValueError("Invalid scenario weights")
    if type(trials) is not int or trials<=0 or len(w) not in (trials,2*trials):
        raise ValueError("Invalid number of source scenarios")
    if not w.any():
        return None
    # Обе части описывают игру стартового и запасного вратарей в одном сценарии
    grouped = (w/w.max()).reshape(-1,trials).sum(axis=0)
    return dict(positive_weights=int(np.count_nonzero(grouped)),
                n_eff=fsum(grouped)**2/fsum(x*x for x in grouped))


def present(law, metric, weights=None):
    if law is None:
        return None
    seconds = metric=="time"
    lower = int(seconds and law["condition"]!="UNCONDITIONAL")
    probabilities = law["probabilities"]
    if (not probabilities or any(not isfinite(x) or x<0 for x in probabilities) or abs(fsum(probabilities)-1)>1e-8
            or law["displayed_support"] != [0,len(probabilities)-1] or lower and probabilities[0]!=0
            or law["units"]!=("REGULATION_SECONDS" if seconds else metric.upper())):
        raise ValueError("Incompatible scenario support")
    support = law["mathematical_support"] | dict(minimum=lower)
    if seconds:
        support["maximum"]=3600
    stats=weights or {k:law.get(k) for k in ("positive_weights","n_eff")}
    thresholds={}
    for key,entry in law["thresholds"].items():
        k=int(key)
        if k<0:
            raise ValueError("Invalid threshold")
        point=probability(fsum(probabilities[k:]))
        prior=entry.get("point_estimate",entry.get("probability"))
        if prior is not None and abs(point-probability(prior))>1e-10:
            raise ValueError("Inconsistent estimate")
        thresholds[key]=entry | dict(upper=None,lower=None,uncertainty="NO_VALIDATED_BOUND",
            zero_status="EMPIRICAL_ZERO" if point==0 else None)
    return law | stats | dict(mathematical_support=support,thresholds=thresholds,
        mode=None,mode_status="NUMERICALLY_UNCERTAIN",precision_status="NO_VALIDATED_BOUND",
        scenario_unit="SOURCE_DRAW",presentation_version="math15-v1")


def _quantile(cum, p, q):
    i=int(np.searchsorted(cum,q))
    return i if i<len(p) else None


def distribution(values, weights, metric, *, conditional=False, absent=0., trials=None):
    w=np.asarray(weights,dtype=float)
    values=np.asarray(values)
    trials=len(w) if trials is None else trials
    stats=diagnostics(w,trials)
    absent=probability(absent)
    if stats is None:
        return None
    seconds=metric=="time"
    if (values.shape!=w.shape or values.dtype.kind not in "iu" or (values<0).any()
            or seconds and (values>3600).any() or conditional and absent):
        raise ValueError("Invalid scenario observations")
    probabilities=np.bincount(values,weights=w,minlength=3601 if seconds else 1)
    probabilities[0]+=absent
    mass=float(probabilities.sum())
    if not isfinite(mass) or mass<=0 or absent and abs(mass-1)>1e-8:
        raise ValueError("Invalid denominator")
    probabilities/=mass
    cum=np.cumsum(probabilities)
    thresholds={}
    for k in ((300,600,900,1200) if seconds else (1,2,3)):
        point=probability(float(probabilities[k:].sum()))
        thresholds[str(k)]=dict(status="OK_APPROXIMATE" if point else "NUMERICALLY_UNCERTAIN",
             probability=point if point else None,point_estimate=point,scenarios=trials)
    law=dict(status="OK_APPROXIMATE",mean=float(np.arange(len(probabilities)) @ probabilities),median=_quantile(cum, probabilities, .5),
        central_intervals={str(n):[_quantile(cum, probabilities, (100-n)/200),_quantile(cum, probabilities, 1-(100-n)/200)] for n in (50,80,95)},
        thresholds=thresholds,units="REGULATION_SECONDS" if seconds else metric.upper(),
        condition=conditional if isinstance(conditional,str) else "T>0" if conditional else "UNCONDITIONAL",
        axis="INTEGER_ASCENDING",mathematical_support=dict(maximum=3600 if seconds else None),
        displayed_support=[0,len(probabilities)-1],displayed_mass=float(probabilities.sum()),tail_mass_upper=None,
        tail_first_moment_upper=None,scenarios=trials,accuracy="SCENARIO_ESTIMATE",
        probabilities=probabilities.tolist(),cdf=cum.tolist())
    return present(law,metric,stats)
