import numpy as np
from scipy.special import pdtr
from ice_engine.roster import bank as accepted
from .law import logpmf


class Forecast:
    def __init__(self,params,rosters,budget,recipe,law):
        self.source=(params,rosters,budget,recipe)
        self.law=law
        self.keys=law.keys

    def log_p0_N(self,home,away):
        return self.law.log_p0_N(home,away)

    def log_p0_G(self,home,away):
        return self.law.log_p0_G(home,away)

    def log_K0(self,vectors,totals=None):
        return self.law.log_K0(vectors,totals)

    def marginal(self,side,key,n,what="S"):
        """Вероятность и значение функции распределения
        в допустимой неотрицательной целой точке."""
        lam,w=self.law.marginals(side,what,team=key is None)
        col=0 if key is None else self.keys[side].index(key)
        x=lam[:,col]
        return float(w@np.exp(logpmf(n,x))),float(w@pdtr(n,x))

    def attach_clock(self,row):
        state=accepted.conditional_state(*self.source,*[side["R_B"] for side in row["sides"]])
        for current,atoms in zip(row["sides"],state["sides"]):
            label={0:"fixed",1:"plus",-1:"minus"}[current["sign"]]
            current.update(active_mask=atoms["active_mask"],budget=atoms["budget"],slots=atoms["slots"],T=atoms[label])
            current["team_SOG"],current["team_goals"]=sum(current["S"]),sum(current["G"])
        return row

    def sample(self,rng):
        return self.attach_clock(self.law.sample(rng))

    def sample_hidden_given_N(self,totals,rng):
        return self.law.sample_hidden_given_N(totals,rng)

    def sample_allocation_given_N_and_hidden(self,totals,hidden,rng):
        if hidden is None:
            return None
        value=dict(component=hidden[0],sides=self.law.sample_allocation_given_N_and_hidden(totals,hidden,rng))
        return self.attach_clock(value)
