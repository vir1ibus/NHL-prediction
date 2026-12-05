from math import sqrt
import numpy as np
from ice_engine.core.files import digest
from .contract import FACTOR, RESIDUALS
from .parent import check


def moment_source(rate,old,times):
    """Моменты распределения бросков J6_RANDOM до расчёта
    реализации и получения результатов."""
    results=[]
    for r,b,t in zip(rate["sides"],old["teams"],times,strict=True):
        names=[v[0] for v in b["players"]]
        check(t.keys==names+list(RESIDUALS) and names==[v[0] for v in r["nodes"]],"INDIVIDUAL_FACTOR_SOURCE_POOL_MISMATCH")
        selected,w,_,_=t.arrays(True)
        all_rates=np.array([v[2] for v in r["nodes"]]+[r["anonymous"][k] for k in ("F","D")])
        skater=selected@all_rates/3600
        rare=sum(row[1] for row in b["residuals"][1:])
        results.append([float(w@skater)+rare,float(w@np.square(skater+rare)),
                        float(w@skater),float(w@np.square(skater))])
    return results


class Past:
    def __init__(self,prior=None):
        self.latest=None
        self.n=0
        self.total=[0.,0.]
        self.squares=[0.,0.]
        self.prefix="9ca107d0a42f01ec2ae50ab3fd37d919ed71dabdbe33d59e3779f6aadb3947dc"
        if prior:
            self.__dict__.update(prior)

    def seal(self):
        return dict(self.__dict__)

    def freeze(self,day):
        check(self.latest is None or self.latest<day,"INDIVIDUAL_FACTOR_READ_CURRENT_DATE")
        raw=[x/self.n if self.n else 0. for x in self.total]
        sd=[sqrt(max(0.,s/self.n-m*m)/self.n) if self.n else 0.
            for s,m in zip(self.squares,raw)]
        v=[]
        for m,error in zip(raw,sd):
            if self.n<FACTOR["history_min"] or m<=FACTOR["minimum_z"]*error:
                v.append(0.)
            else:
                v.append(m*self.n/(self.n+FACTOR["shrink"]))
        a=min(FACTOR["max_amplitude"],sqrt(v[0]/2))
        b=min(FACTOR["max_amplitude"],sqrt(v[1]/(2*(1+a*a))))
        return dict(amplitude=[a,b],n=self.n,raw_tempo_advantage=raw,stderr=sd,seen_through=self.latest,
                    history_prefix=self.prefix,reason=("DEGENERATE_NO_STABLE_POSITIVE_RESIDUAL_MOMENT"
                        if a==b==0 else "CENTERED_PAST_MOMENT_COMPONENT"))

    def update(self,day,rows):
        check(self.latest is None or self.latest<day,"INDIVIDUAL_FACTOR_OUT_OF_ORDER")
        evidence=[]
        for game_id,prediction,truth,stamp in rows:
            if any(s is None for s in truth):
                continue
            x=[]
            moment=[]
            for y,(mu,e2,skater,skater_e2) in zip(truth,prediction,strict=True):
                check(mu>=skater>0 and e2+1e-10>=mu*mu and skater_e2+1e-10>=skater*skater,
                      "INDIVIDUAL_FACTOR_BAD_PREDICTIVE_MOMENT")
                difference=y-mu
                x.append(difference/skater)
                moment.append((difference*difference-mu-max(0.,e2-mu*mu))/skater_e2)
            v=float(np.mean(moment))
            c=x[0]*x[1]
            for i,m in enumerate((v+c,v-c)):
                self.total[i]+=m
                self.squares[i]+=m*m
            self.n+=1
            evidence.append([game_id,stamp,truth])
        if evidence:
            self.latest=day
            self.prefix=digest([self.prefix,day,evidence])
