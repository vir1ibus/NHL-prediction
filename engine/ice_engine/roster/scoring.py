from math import isfinite
from .parent import check


def rate(player):
    fallback = player[8]
    per60=fallback[-1] if fallback and isinstance(fallback[-1],(float,int)) else None
    if per60 is None or not isfinite(per60) or per60<0 or player[9]<=0:
        return None
    check(abs(max(0.001,player[9]*per60/3600)-player[4])<1e-12,"BASELINES_SAVED_RATE_NOT_COMPATIBLE_WITH_EXPOSURE")
    return per60/3600
