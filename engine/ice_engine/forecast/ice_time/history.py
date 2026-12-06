from collections import deque
import numpy as np
from ice_engine.forecast.ice_time import contract as c

ROLES=("F","D","U")
FEATURES=("reg_mean_5","reg_mean_20","full_mean_5","full_mean_20","share_pp_20","share_pk_20",
          "F","D","U","reg_count_to_20","days_since_play","club_change","no_reg","no_full","no_strength","no_play")
P=len(FEATURES)
QUIET=np.nan


def medians(x):
    return np.array([np.median(a[np.isfinite(a)]) if np.isfinite(a).any() else 0. for a in x.T])


def imputation(matrix):
    combined=medians(matrix)
    values=[]
    for j in range(3):
        subset=matrix[matrix[:,6+j]==1]
        values.append([float(np.median(a[np.isfinite(a)])) if np.isfinite(a).any() else float(v)
                       for a,v in zip(subset.T,combined,strict=True)])
    return np.array(values)


def transform(matrix,impute):
    return np.where(np.isfinite(matrix), matrix, impute[np.argmax(matrix[:,6:9],axis=1)])


def regression(blocks):
    if not blocks:
        return None
    features=np.concatenate([b[0] for b in blocks])
    labels=np.concatenate([b[1] for b in blocks])
    weights=np.concatenate([b[2] for b in blocks])
    fill=imputation(features)
    x=transform(features,fill)
    w=weights/weights.sum()
    centre=w@x
    x-=centre
    scales=np.sqrt(w@(x*x))
    active=scales>1e-12
    scales[~active]=1
    x[:,active]/=scales[active]
    z=x[:,active]
    ymean=float(w@labels)
    q=z.T*w
    beta=np.zeros(P)
    beta[active]=np.linalg.solve(q@z+c.RIDGE*np.eye(z.shape[1]),q@(labels-ymean))
    return dict(centre=centre.tolist(),scale=scales.tolist(),beta=beta.tolist(),intercept=ymean,
                impute=fill.tolist(),nonconstant=[name for name,ok in zip(FEATURES,active,strict=True) if ok])


def predict(model, matrix):
    if model is None:
        return np.full(len(matrix),np.nan)
    x=transform(np.asarray(matrix,dtype=float),np.array(model["impute"]))
    return model["intercept"]+((x-model["centre"])/model["scale"])@model["beta"]


class Player:
    def __init__(self):
        self.reg=deque(maxlen=20)
        self.full=deque(maxlen=20)
        self.strength=deque(maxlen=20)
        self.last=None
        self.team=None
        self.role="U"

    def row(self, day, team, role):
        reg,full=list(self.reg),list(self.full)
        avg=lambda a,n:np.log1p(sum(a[-n:])/min(n,len(a))) if a else QUIET
        total=sum(a[0] for a in self.strength)
        return [avg(reg,5),avg(reg,20),avg(full,5),avg(full,20),
                sum(a[1] for a in self.strength)/total if total else QUIET,
                sum(a[2] for a in self.strength)/total if total else QUIET,
                *[int(role==r) for r in ROLES],len(reg),(day-self.last).days if self.last else QUIET,
                int(self.team!=team) if self.team is not None else QUIET,int(not reg),int(not full),
                int(not total),int(self.last is None)]

    def add(self,day,row):
        reg,full=row["T"],row["F"]
        if reg:
            self.reg.append(reg)
        if full:
            self.full.append(full)
        if full and row["PP"] is not None and row["PK"] is not None:
            self.strength.append((full,row["PP"],row["PK"]))
        if reg or full:
            self.last,self.team,self.role=day,row["team"],row["role"]


def anonymous(role,model):
    j=ROLES.index(role)
    x=list(model["impute"][j]) if model else Player().row(None,None,role)
    x[6:9]=[int(r==role) for r in ROLES]
    return x


def serial(values):
    return [float(v) if np.isfinite(v) else None for v in values]


def bank_for(errors):
    years=sorted(errors)[-c.ERROR_YEARS:]
    groups={role:[e for year in years for e in errors[year][role]] for role in ROLES}
    combined=[e for role in ROLES for e in groups[role]]
    return dict(seasons=years,roles=groups,pooled=combined)
