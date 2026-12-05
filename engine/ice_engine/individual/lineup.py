from collections import Counter
from math import fsum, log, log1p

import numpy as np
from ice_engine.baselines.contract import RESIDUALS
from ice_engine.individual import api, timebank
from ice_engine.individual.contract import FIXED, NUMERIC
from ice_engine.individual.law import Joint, logpmf, mixture_grid
from ice_engine.individual.model import vectors as build_vectors
from ice_engine.individual.parent import check
from ice_engine.individual.timebank import quadrature
from scipy.special import gammaln, logsumexp, pdtr, pdtrc
from scipy.stats import poisson

ROLES = ("F", "D")
CAPACITY, SLOT_SECONDS = 18, 3600
ANON_PRIOR = (1, 1)


def np_ints(values):
    a = np.asarray(values)
    if a.ndim!=1 or np.any((a<0)|(a!=np.floor(a))):
        raise ValueError("SUPPORT_EXPECTED_NONNEGATIVE_INTEGER_VECTOR")
    return a.astype(int)


def categorical(logprobs, rng):
    norm = logsumexp(logprobs)
    if not np.isfinite(norm):
        return None
    weights = np.exp(logprobs-norm)
    return int(rng.choice(len(weights),p=weights/weights.sum()))


class Side:
    def __init__(self, doc):
        self.doc = doc
        self.team = doc["team"]
        self.named = doc["named"]
        self.keys = [p[0] for p in self.named]+list(RESIDUALS)
        self.named_count = len(self.named)
        rows = np.asarray(doc["states"],dtype=float)
        self.budget = rows[:,0].astype(int)
        self.quotas = rows[:,1:3].astype(int)
        self.weights = rows[:,3]
        self.log_weights = np.log(self.weights)
        total = self.quotas.sum(axis=1)
        check(np.all(rows[:,:3]==np.floor(rows[:,:3])) and np.all(self.quotas>=0) and np.all(total<=CAPACITY)
              and np.all(total<=self.budget) and np.all(self.budget<=SLOT_SECONDS*total)
              and abs(fsum(self.weights)-1)<1e-10 and np.all(self.weights>0), "SUPPORT_INVALID_FORECAST_STATES")
        self.exposure = np.divide(self.budget,total,out=np.zeros(len(total)),where=total>0)
        self.shots = self.exposure[:,None]*np.asarray([r["rate"] for r in doc["roles"]])[None,:]/SLOT_SECONDS
        self.pi = np.asarray([r["pi"] for r in doc["roles"]])
        self.goals = self.shots*self.pi
        self.rare_shots = np.array([r[1] for r in doc["rare"]])
        self.rare_pi = np.array([r[2] for r in doc["rare"]])
        self.rare_goals = self.rare_shots*self.rare_pi
        self.s = (self.quotas*self.shots).sum(axis=1)+self.rare_shots.sum()
        self.g = (self.quotas*self.goals).sum(axis=1)+self.rare_goals.sum()
        self.roles = []
        self.inclusion = np.zeros((len(self.weights),self.named_count))
        for i,settings in enumerate(doc["roles"]):
            eligible = [(j,row[3]) for j,row in enumerate(self.named) if row[2]==i and row[3] is not None]
            ids,weights = zip(*eligible) if eligible else ([],[])
            role = Role(ids,weights,settings["anonymous_slots"],settings["weight"],int(self.quotas[:,i].max()))
            self.roles.append(role)
            for n in np.unique(self.quotas[:,i]):
                self.inclusion[np.ix_(self.quotas[:,i]==n, role.indices)] = role.inclusion(n)

    def validate_vector(self, obs):
        y = np_ints(obs)
        if len(y)!=len(self.keys):
            raise ValueError("SUPPORT_VECTOR_ORDER_OR_LENGTH_CHANGED")
        return y

    def geometry(self, obs):
        y = self.validate_vector(obs)
        blocked = [j for j,p in enumerate(self.named) if p[3] is None and y[j]>0]
        p = [int(np.count_nonzero(y[r.indices])) for r in self.roles]
        fits = (self.quotas>=p).all(axis=1)
        free = self.quotas-p
        if y[-4]>0:
            feas = (free[:,0]>0)&(self.roles[0].anonymous>0) | (free[:,1]>0)&(self.roles[1].anonymous>0)
        else:
            feas = np.ones(len(fits),dtype=bool)
        rare = np.any((y[-3:]>0)&(self.rare_shots<=0))
        reason = ("PRE_GAME_INELIGIBLE" if blocked else "ROSTER_CAPACITY" if sum(p)>self.quotas.sum(axis=1).max() else
                  "ROLE_CAPACITY" if not fits.any() else "OTHER_NEEDS_ACTIVE_SLOT" if not (fits&feas).any() else
                  "RARE_STRUCTURAL_ZERO" if rare else "ADMISSIBLE")
        return dict(team=self.team, reason=reason, positive_roles=p, positive_other=bool(y[-4]),
                    ineligible=[self.keys[j] for j in blocked],
                    allowed_shapes=np.unique(self.quotas,axis=0).tolist())

    def full(self, obs, *, diagnose=False):
        y = self.validate_vector(obs)
        geometry = self.geometry(y) if diagnose else None
        if any(p[3] is None and v>0 for p,v in zip(self.named,y[:self.named_count])):
            return (-np.inf,geometry) if diagnose else -np.inf
        role_terms = []
        for i,r in enumerate(self.roles):
            obs_named = y[r.indices]
            positive = obs_named>0
            n = self.quotas[:,i]
            anon_choices = np.arange(r.anonymous+1)
            k = n[:,None]-int(positive.sum())-anon_choices
            zeros = log_prefix(r.named[~positive],int(n.max()))[-1]
            lm = self.shots[:,i]
            positive_log = r.named[positive].sum()+logpmf(obs_named[positive],lm[:,None]).sum(axis=1)
            coeff = zeros[np.clip(k,0,len(zeros)-1)]-np.maximum(k,0)*lm[:,None]+r.log_anon[None,:]
            role_terms.append(np.where(k>=0,coeff+positive_log[:,None]-r.prefix[-1,n,None],-np.inf))
        possible_other = (self.shots[:,0,None,None]*np.arange(self.roles[0].anonymous+1)[None,:,None]+
                          self.shots[:,1,None,None]*np.arange(self.roles[1].anonymous+1)[None,None,:])
        weights = self.log_weights[:,None,None]+role_terms[0][:,:,None]+role_terms[1][:,None,:]
        answer = float(logsumexp(weights+logpmf(y[-4],possible_other))+logpmf(y[-3:],self.rare_shots).sum())
        if diagnose:
            check((geometry["reason"]=="ADMISSIBLE")==np.isfinite(answer), "SUPPORT_DP_GEOMETRY_DISAGREEMENT")
            return answer,geometry
        return answer

    def team_log(self, y, what="S"):
        return logpmf(y,self.s if what=="S" else self.g)

    def team_joint(self, s, g):
        return np.logaddexp.reduce(self.log_weights+logpmf(g,self.g)+logpmf(s-g,self.s-self.g))

    def other_means(self, what):
        rates = self.shots if what=="S" else self.goals
        measures,weights = [],[]
        for k,(f,d) in enumerate(self.quotas):
            p,q = (r.anonymous_counts(int(n)) for r,n in zip(self.roles,(f,d)))
            m = np.arange(len(p))[:,None]*rates[k,0]+np.arange(len(q))[None,:]*rates[k,1]
            weights.append((self.weights[k]*p[:,None]*q[None,:]).ravel())
            measures.append(m.ravel())
        return np.concatenate(measures),np.concatenate(weights)

    def marginal(self, key, y, what):
        if key is None:
            rate,w = (self.s if what=="S" else self.g),self.weights
        elif key==RESIDUALS[0]:
            rate,w = self.other_means(what)
        elif key in RESIDUALS[1:]:
            rate = (self.rare_shots if what=="S" else self.rare_goals)[list(RESIDUALS[1:]).index(key)]
            return float(np.exp(logpmf(y,rate))),float(pdtr(y,rate))
        else:
            j = self.keys.index(key)
            rate = (self.shots if what=="S" else self.goals)[:,self.named[j][2]]
            w = self.weights*self.inclusion[:,j]
            inactive = 1.-w.sum()
            return float(w@np.exp(logpmf(y,rate))+(inactive if y==0 else 0.)),float(inactive+w@pdtr(y,rate))
        return float(w@np.exp(logpmf(y,rate))),float(w@pdtr(y,rate))

    def grid(self, what, team, minimum_k):
        if team:
            rates = self.s if what=="S" else self.g
            return mixture_grid(rates[:,None],self.weights,minimum_k=minimum_k)
        rates = self.shots if what=="S" else self.goals
        peak = float(rates.max())
        tail_tol = NUMERIC["tail_arc_tolerance"]
        k = max(minimum_k,1,int(poisson.isf(tail_tol/max(1.,peak),peak))+1)
        while peak*pdtrc(k-1,peak)>tail_tol:
            k += 1
        pm = np.zeros((k+1,self.named_count))
        tail,first,mean,second = np.zeros((4,self.named_count))
        for r,role in enumerate(self.roles):
            idx = role.indices
            w = self.weights[:,None]*self.inclusion[:,idx]
            lm = rates[:,r]
            table = np.exp(logpmf(np.arange(k+1)[:,None],lm))
            pm[:,idx] = table@w
            pm[0,idx] += 1.-w.sum(axis=0)
            tail[idx] = pdtrc(k,lm)@w
            first[idx] = (lm*pdtrc(k-1,lm))@w
            mean[idx] = lm@w
            second[idx] = (lm*lm)@w
        inactive = [j for j,p in enumerate(self.named) if p[3] is None]
        pm[0,inactive] = 1.
        return pm,tail,first,mean,mean+second-mean**2

    def combined_event(self, what, cut):
        team = self.s if what=="S" else self.g
        rates = self.shots if what=="S" else self.goals
        probabilities = np.zeros(self.named_count)
        for r,role in enumerate(self.roles):
            lm = rates[:,r]
            both = pdtrc(cut-1,team)-np.exp(-lm)*pdtrc(cut-1,np.maximum(0.,team-lm))
            probabilities[role.indices] = (self.weights*both)@self.inclusion[:,role.indices]
        return np.clip(probabilities,0.,1.)

    def personal_joint(self, s, g):
        ys,yg = np.asarray(s),np.asarray(g)
        rates_s = self.shots[:,[p[2] for p in self.named]]
        rates_g = self.goals[:,[p[2] for p in self.named]]
        active = self.weights[:,None]*self.inclusion
        with np.errstate(divide="ignore"):
            lp = logsumexp(np.log(active)+logpmf(yg,rates_g)+logpmf(ys-yg,rates_s-rates_g),axis=0)
            lp = np.logaddexp(lp,np.where(ys==0,np.log(np.maximum(0.,1.-active.sum(axis=0))),-np.inf))
        return lp

    def time_atoms(self, index):
        n = self.quotas.sum(axis=1)
        safe = np.maximum(1,n)
        base,rest = np.divmod(self.budget,safe)
        p = self.weights*self.inclusion[:,index]
        return np.r_[base,base+1,0],np.r_[p*(1-rest/safe),p*rest/safe,max(0.,1.-p.sum())]

    def sample_state(self, rng, total=None):
        if total is None:
            return int(rng.choice(len(self.weights),p=self.weights))
        return categorical(self.log_weights+self.team_log(total),rng)

    def sample(self, k, rng, total=None):
        slots, rates, probs, indices = [],[],[],[]
        for i,r in enumerate(self.roles):
            selected = np.flatnonzero(r.choose(self.quotas[k,i],rng)[0])
            for q in selected:
                j = int(r.indices[q]) if q<len(r.indices) else None
                label = self.named[j][0] if j is not None else None
                slot = f"{ROLES[i]}:{q-len(r.indices)+1}" if j is None else None
                slots.append(dict(player=label,role=ROLES[i],anonymous_slot=slot,node="PLAYER" if j is not None else RESIDUALS[0]))
                indices.append(j if j is not None else self.named_count)
                rates.append(self.shots[k,i])
                probs.append(self.pi[i])
        n = len(slots)
        budget = int(self.budget[k])
        clock = np.full(n,budget//max(1,n),dtype=int)
        if n:
            clock[rng.choice(n,budget%n,replace=False)] += 1
        active = np.zeros(self.named_count,dtype=bool)
        for j in indices:
            if j<self.named_count:
                active[j] = True
        indices.extend(range(self.named_count+1,self.named_count+4))
        means = np.r_[rates,self.rare_shots]
        pis = np.r_[probs,self.rare_pi]
        rate = means.sum()
        ss = (rng.poisson(means) if total is None else np.zeros(len(means),dtype=int) if total==0 else
              rng.multinomial(total,means/rate) if rate>0 else None)
        check(ss is not None,"SUPPORT_IMPOSSIBLE_HIDDEN_ALLOCATION")
        gg = rng.binomial(ss,pis)
        s,g = np.zeros((2,len(self.keys)),dtype=int)
        np.add.at(s,indices,ss)
        np.add.at(g,indices,gg)
        named = [v["player"] for v in slots if v["player"] is not None]
        anon = [v["anonymous_slot"] for v in slots if v["player"] is None]
        check(np.all((clock>0)&(clock<=SLOT_SECONDS)) and int(clock.sum())==budget and n<=CAPACITY and
              len(named)==len(set(named)) and len(anon)==len(set(anon)) and np.all(g<=s) and
              not np.any(s[:self.named_count][~active]) and (total is None or s.sum()==total), "SUPPORT_DRAW_INVARIANT")
        return dict(team=self.team,state=k,shape=self.quotas[k].tolist(),slots=slots,active_mask=active.tolist(),
                    budget=budget,T=clock.tolist(),S=s.tolist(),G=g.tolist(),team_SOG=int(s.sum()),team_goals=int(g.sum()))

    def personal_draws(self, n, rng):
        states = rng.choice(len(self.weights),size=n,p=self.weights)
        lam = np.zeros((n,self.named_count))
        goal = np.zeros_like(lam)
        for i,r in enumerate(self.roles):
            active = r.choose(self.quotas[states,i],rng)[:,:len(r.indices)]
            lam[:,r.indices] = active*self.shots[states,i,None]
            goal[:,r.indices] = active*self.goals[states,i,None]
        g = rng.poisson(goal)
        return g+rng.poisson(lam-goal),g


class Support:
    def __init__(self, doc):
        self.sides = [Side(v) for v in doc["sides"]]
        self.keys = [v.keys for v in self.sides]
        self.law = self

    def log_p0_N(self, home, away):
        return sum(float(logsumexp(s.log_weights+s.team_log(n))) for s,n in zip(self.sides,(home,away)))

    def log_p0_G(self, home, away):
        return sum(float(logsumexp(s.log_weights+s.team_log(n,"G"))) for s,n in zip(self.sides,(home,away)))

    def log_team_sg(self, s, g):
        return sum(float(q.team_joint(n,m)) for q,n,m in zip(self.sides,s,g,strict=True))

    def log_full(self, vectors):
        return sum(p.full(v) for p,v in zip(self.sides,vectors,strict=True))

    def log_K0(self, vectors, totals=None):
        decoded = [s.validate_vector(v) for s,v in zip(self.sides,vectors,strict=True)]
        counts = [int(v.sum()) for v in decoded]
        if totals is not None and list(totals)!=counts:
            raise ValueError("SUPPORT_ALLOCATION_TOTAL_MISMATCH")
        volume = self.log_p0_N(*counts)
        return self.log_full(decoded)-volume if np.isfinite(volume) else None

    def marginal(self, side, key, y, what="S"):
        return self.sides[side].marginal(key,y,what)

    def sample_hidden_given_N(self, totals, rng):
        states = tuple(p.sample_state(rng,n) for p,n in zip(self.sides,totals,strict=True))
        return states if None not in states else None

    def sample_allocation_given_N_and_hidden(self, totals, hidden, rng):
        if hidden is None:
            return None
        return dict(component=list(hidden),sides=[p.sample(k,rng,n) for p,k,n in zip(self.sides,hidden,totals,strict=True)])

    def sample(self,rng):
        states = [p.sample_state(rng) for p in self.sides]
        return dict(component=states,sides=[p.sample(k,rng) for p,k in zip(self.sides,states)])

    def joint_draws(self, n, seed):
        rng = np.random.default_rng(seed)
        shot,goal = [],[]
        for p in self.sides:
            states = rng.choice(len(p.weights),size=n,p=p.weights)
            g = rng.poisson(p.g[states])
            shot.append(g+rng.poisson(p.s[states]-p.g[states]))
            goal.append(g)
        return np.column_stack(shot+goal)

    def personal_draws(self, n, seed):
        rng = np.random.default_rng(seed)
        h,a = [p.personal_draws(n,rng) for p in self.sides]
        return np.column_stack((h[0],a[0],h[1],a[1]))


PARENT_BRANCH, RESERVE_BRANCH = "J6_FIXED", "J6_SUPPORT_ONLY"


def log_mix(old, reserve, rho):
    if rho==0:
        return old
    if rho==1:
        return reserve
    return np.logaddexp(log1p(-rho)+old,log(rho)+reserve)


class SupportMixture:
    def __init__(self, old, support, rho):
        check(0<=rho<=1 and old.keys==support.keys,"SUPPORT_MIXTURE_COORDINATES_OR_RHO")
        self.old,self.support,self.rho = old,support,rho
        self.keys = old.keys
        self.law = self

    def log_p0_N(self,home,away):
        return float(log_mix(self.old.log_p0_N(home,away),self.support.log_p0_N(home,away),self.rho))

    def log_p0_G(self,home,away):
        return float(log_mix(self.old.log_p0_G(home,away),self.support.log_p0_G(home,away),self.rho))

    def log_full(self,vectors):
        return float(log_mix(self.old.law.log_full(vectors),self.support.log_full(vectors),self.rho))

    def log_K0(self,vectors,totals=None):
        vec = [np_ints(v) for v in vectors]
        derived = [int(v.sum()) for v in vec]
        n = derived if totals is None else list(totals)
        if len(vec)!=2 or n!=derived or any(len(v)!=len(k) for v,k in zip(vec,self.keys)):
            raise ValueError("SUPPORT_ALLOCATION_TOTAL_OR_KEYS_MISMATCH")
        if self.rho==0:
            return self.old.log_K0(vec,n)
        volume = self.log_p0_N(*n)
        return self.log_full(vec)-volume if np.isfinite(volume) else None

    def marginal(self,side,key,n,what="S"):
        a = self.old.marginal(side,key,n,what)
        b = self.support.marginal(side,key,n,what)
        return tuple((1-self.rho)*x+self.rho*y for x,y in zip(a,b))

    def branch_posterior(self,totals):
        log_probabilities = (self.old.log_p0_N(*totals),self.support.log_p0_N(*totals))
        log_weights = np.array([log1p(-self.rho)+log_probabilities[0] if self.rho<1 else -np.inf,
                      log(self.rho)+log_probabilities[1] if self.rho>0 else -np.inf])
        norm = np.logaddexp.reduce(log_weights)
        return np.exp(log_weights-norm) if np.isfinite(norm) else None

    def sample_hidden_given_N(self,totals,rng):
        if self.rho in (0.,1.):
            branch,label = (self.support,RESERVE_BRANCH) if self.rho else (self.old,PARENT_BRANCH)
            state = branch.sample_hidden_given_N(totals,rng)
            return dict(branch=label,state=state) if state is not None else None
        prob = self.branch_posterior(totals)
        if prob is None:
            return None
        select = int(rng.choice(2,p=prob/prob.sum()))
        branch = self.support if select else self.old
        return dict(branch=RESERVE_BRANCH if select else PARENT_BRANCH,
                    state=branch.sample_hidden_given_N(totals,rng))

    def sample_allocation_given_N_and_hidden(self,totals,hidden,rng):
        if hidden is None:
            return None
        check(hidden["branch"] in (PARENT_BRANCH,RESERVE_BRANCH),"SUPPORT_UNKNOWN_HIDDEN_BRANCH")
        which = self.support if hidden["branch"]==RESERVE_BRANCH else self.old
        out = which.sample_allocation_given_N_and_hidden(totals,hidden["state"],rng)
        check(out is not None,"SUPPORT_CONDITIONAL_STATE_MISSING")
        return out|dict(branch=hidden["branch"])

    def sample(self,rng):
        reserve = self.rho==1. or (self.rho>0. and rng.random()<self.rho)
        return (self.support if reserve else self.old).sample(rng)|dict(branch=RESERVE_BRANCH if reserve else PARENT_BRANCH)


def old_fixed(component, clock, base):
    """Компиляция исходной ветви J6_FIXED с индивидуальными ядрами."""
    expanded = timebank.expansion(*clock,component["time_order"],component["time_seed"])
    group = [build_vectors(*rows,FIXED) for rows in zip(expanded,component["rate"]["sides"],
                                                component["pi"]["sides"],base["teams"],strict=True)]
    original = Joint([t.keys for t in expanded],[group],[1.])
    return api.Forecast(*clock,original),expanded


def log_prefix(log_weights, capacity):
    """Строка i содержит логарифмы e_k для первых i позиций."""
    values = np.full((len(log_weights)+1, capacity+1), -np.inf)
    values[:, 0] = 0.0
    for i, value in enumerate(log_weights, 1):
        k = min(i, capacity)
        values[i, 1:k+1] = np.logaddexp(values[i-1, 1:k+1], value+values[i-1, :k])
    return values


class Role:
    def __init__(self, indices, weights, anonymous, anonymous_weight, n_max):
        self.indices = np.asarray(indices, dtype=int)
        self.anonymous = anonymous
        self.named = np.log(np.asarray(weights, dtype=float))
        self.slots = np.r_[self.named, np.full(anonymous, np.log(anonymous_weight))]
        self.prefix = log_prefix(self.slots, n_max)
        self.suffix = log_prefix(self.slots[::-1], n_max)[::-1]
        self.named_prefix = log_prefix(self.named, n_max)[-1]
        a = np.arange(anonymous+1)
        self.log_anon = gammaln(anonymous+1)-gammaln(a+1)-gammaln(anonymous-a+1)+a*np.log(anonymous_weight)
        self.size = len(self.slots)

    def inclusion(self, n):
        denomin = self.prefix[-1, n]
        if not n:
            return np.zeros(len(self.named))
        terms = self.prefix[:len(self.named), :n]+self.suffix[1:len(self.named)+1, :n][:, ::-1]
        return np.clip(np.exp(self.named+logsumexp(terms, axis=1)-denomin), 0., 1.)

    def anonymous_counts(self, n):
        a = np.arange(min(n, self.anonymous)+1)
        return np.exp(self.log_anon[a]+self.named_prefix[n-a]-self.prefix[-1, n])

    def choose(self, n, rng):
        """Обратная выборка по строкам с заданной для каждой строки квотой."""
        left = np.array(n, dtype=int, ndmin=1, copy=True)
        check(np.all((left>=0)&(left<=self.size)&(left<self.prefix.shape[1])), "SUPPORT_QUOTA_OUTSIDE_DP")
        picked = np.zeros((len(left), self.size), dtype=bool)
        uniforms = rng.random(picked.shape)
        for j in range(self.size-1, -1, -1):
            active = np.flatnonzero(left>0)
            k = left[active]
            p = np.where(k==j+1, 1., np.clip(np.exp(self.slots[j]+self.prefix[j, k-1]-self.prefix[j+1, k]), 0., 1.))
            use = active[uniforms[active, j]<p]
            picked[use, j] = True
            left[use] -= 1
        check(not left.any(), "SUPPORT_DP_SUBSET_SAMPLE_LOST_SEAT")
        return picked


def side_projection(src, clocks, prior_rate, prior_pi, base, gid, index, order, seed):
    names = [p[0] for p in src["nodes"]]
    pools = [src["pool_sha256"], prior_rate["pool"], prior_pi["pool"], base["pool_sha256"]]
    check(len(set(pools))==1 and src["team"]==clocks["team"]==prior_rate["team"]==prior_pi["team"]==base["team"] and
          names==sorted(set(names))==[p[0] for p in prior_rate["nodes"]]==[p[0] for p in prior_pi["nodes"]]==[p[0] for p in base["players"]],
          f"SUPPORT_PARENT_COORDINATES_CHANGED. {gid}/{src['team']}")
    shapes = Counter()
    outside, totals = [0,0], [0,0]
    for (nf,nd,af,ad), w in src["shapes"]:
        check(all(type(q) is int and q>=0 for q in (nf,nd,af,ad)) and af<=nf and ad<=nd and
              0<nf+nd<=CAPACITY and w>0, f"SUPPORT_INVALID_PARENT_ROLE_PROFILE. {gid}")
        shapes[nf,nd] += w
        for r,(n,a) in enumerate(((nf,af),(nd,ad))):
            outside[r] += w*a
            totals[r] += w*n
    check(shapes, f"SUPPORT_EMPTY_PAST_PROFILE. {gid}")
    named = [[p[0],p[1],ROLES.index(p[2]),p[4] if p[7] else None] for p in src["nodes"]]
    roles = []
    for i,r in enumerate(ROLES):
        count = max(profile[i] for profile in shapes)
        existing = [v[3] for v in named if v[2]==i and v[3] is not None]
        fraction = (outside[i]+ANON_PRIOR[0])/(totals[i]+sum(ANON_PRIOR))
        total_named = fsum(existing) if existing else 1.
        anon_weight = total_named*fraction/(1-fraction)/max(1,count)
        rate, pi = prior_rate["anonymous"][r], prior_pi["anonymous"][r]
        check(rate>0 and 0<pi<1 and all(np.isfinite(w) and w>0 for w in existing), "SUPPORT_INVALID_PAST_ROLE_PARAMETERS")
        roles.append(dict(anonymous_slots=count, weight=anon_weight, outside_fraction=fraction,
                          earlier_outside=outside[i], earlier_slots=totals[i], rate=rate, pi=pi))
    q, exact = quadrature(clocks, order, seed, gid, index)
    states = []
    removed = 0.
    for b, mass in zip(clocks["atoms"], q, strict=True):
        if not mass:
            continue
        compatible = [(shape,w) for shape,w in sorted(shapes.items()) if sum(shape)<=b<=SLOT_SECONDS*sum(shape)]
        if b==0:
            compatible = [((0,0),1)]
        normalizer = fsum(w for _,w in compatible)
        if normalizer==0:
            removed += float(mass)
        states.extend([b,*shape,float(mass*w/normalizer)] for shape,w in compatible)
    check(states, f"SUPPORT_NO_FEASIBLE_BUDGET_SHAPE. {gid}/{src['team']}")
    z = fsum(x[-1] for x in states)
    for row in states:
        row[-1] /= z
    rare = [[r[0],r[1],r[2]] for r in base["residuals"][1:]]
    check([r[0] for r in rare]==list(RESIDUALS[1:]) and all(0<r[1] and 0<r[2]<1 for r in rare),
          "SUPPORT_RARE_PARENT_LAW_NOT_POSITIVE")
    return dict(team=src["team"], pool=pools[0], named=named, roles=roles, states=states, rare=rare,
                original_B_mean=float(q@np.asarray(clocks["atoms"])), B_mean=fsum(b*w for b,_,_,w in states),
                removed_B_mass=removed, exact_B=exact, shape_source=src["source"], shape_day=src["max_shape_day"])


def projection(component, time, budget, base):
    game_id, day = component["id"], component["day"]
    check(game_id==time["id"]==budget["id"]==base["game_id"] and day==time["day"]==base["as_of_date"] and
          component["source_baseline"]==time["baseline_id"]==budget["baseline_id"]==base["forecast_id"] and
          component["pool"]==time["pool_version"], "SUPPORT_PREGAME_SOURCES_MISALIGNED")
    dates = [time["latest_history"],time["max_feature_day"],time["baseline_history_day"],
             component["rate"]["last_read_date"],component["pi"]["last_read_date"],
             *(x["max_shape_day"] for x in time["sides"])]
    check(all(d is None or d<day for d in dates), f"SUPPORT_FUTURE_SOURCE. {game_id}")
    sides = [side_projection(*rows,game_id,i,component["time_order"],component["time_seed"]) for i,rows in enumerate(
        zip(time["sides"],budget["sides"],component["rate"]["sides"],component["pi"]["sides"],base["teams"],strict=True))]
    owned = [{v[0] for v in s["named"] if v[3] is not None} for s in sides]
    check(len(sides)==2 and not owned[0]&owned[1], f"SUPPORT_DUPLICATE_ACTIVE_OWNERSHIP. {game_id}")
    return dict(id=game_id,day=day,year=component["year"],split=component["split"],sides=sides,
                latest=max((d for d in dates if d),default=None),pool=component["pool"],
                source_history=time["history_prefix"],rate_prefix=component["rate"]["fit_prefix"],
                conversion_prefix=component["pi"]["fit_prefix"])


ETA, AP_D = .05, 1/3
FLEX, RESERVE = "J6_FLEX_ONLY", "J6_SUPPORT_ONLY"
BRANCHES = (FIXED,RESERVE,FLEX)


def weights(rho,eta):
    check(0.<=rho<=1. and 0.<=eta<=1., "FLEX_INVALID_MIXTURE_WEIGHTS")
    return (1.-rho,rho*(1.-eta),rho*eta)


def role_probability(profile):
    rows = [(a,b,float(w)) for (a,b,*_),w in profile if a+b>0]
    z = fsum(w for _,_,w in rows)
    if not z:
        return AP_D
    check(all(0<=f and 0<=d and 0<f+d<=CAPACITY and w>0 for f,d,w in rows),"FLEX_INVALID_R1_ROLE_PROFILE")
    return (1.+fsum(w*d/z for f,d,w in rows))/(2.+fsum(w*(f+d)/z for f,d,w in rows))


def role_mass(n,p):
    d = np.arange(n+1)
    scores = gammaln(n+1)-gammaln(d+1)-gammaln(n-d+1)+d*log(p)+(n-d)*log1p(-p)
    result = np.exp(scores-logsumexp(scores))
    check(np.all(result>0) and abs(fsum(result)-1.)<1e-12,"FLEX_ROLE_MASS_NOT_NORMALIZED")
    return result


def budget_mass(side):
    masses = Counter()
    for b,f,d,w in side["states"]:
        check(type(b) is int and 0<=b and f+d<=CAPACITY and w>0,"FLEX_R1_BUDGET_STATES_INVALID")
        masses[b] += w
    check(masses and abs(fsum(masses.values())-1.)<1e-10,"FLEX_R1_EFFECTIVE_BUDGET_MASS_INVALID")
    return dict(sorted(masses.items()))


def verify_budget(side,profile,law,gid,index,order,seed):
    q,_ = quadrature(law,order,seed,gid,index)
    eff = budget_mass(side)
    n = [a+b for (a,b,*_),w in profile if w>0]
    original = {b:float(w) for b,w in zip(law["atoms"],q,strict=True) if w>0}
    dropped = [b for b in original if b and not any(k<=b<=SLOT_SECONDS*k for k in n)]
    removed = fsum(original[b] for b in dropped)
    retained = {b:w/(1.-removed) for b,w in original.items() if b not in dropped}
    check(set(eff)==set(retained) and all(abs(w-eff[b])<1e-11 for b,w in retained.items()) and
          abs(removed-side["removed_B_mass"])<1e-11,"FLEX_EFFECTIVE_R1_BUDGET_REPLAY_FAILED")
    return dropped,removed


def flex_side_projection(side,profile):
    p = role_probability(profile)
    states = []
    quotas = {}
    eff = budget_mass(side)
    for b,mass in eff.items():
        n = min(CAPACITY,b)
        check(n<=b<=SLOT_SECONDS*n,"FLEX_NO_FEASIBLE_ACTIVE_COUNT")
        if n not in quotas:
            quotas[n] = role_mass(n,p)
        states.extend((b,n-d,d,float(mass*w)) for d,w in enumerate(quotas[n]))
    roles = []
    for role in side["roles"]:
        total = max(1,role["anonymous_slots"])*role["weight"]
        check(total>0 and role["rate"]>0 and 0<role["pi"]<1,"FLEX_MISSING_POSITIVE_R1_ROLE_PARAMETERS")
        roles.append(role|dict(anonymous_slots=CAPACITY,weight=total/CAPACITY))
    result = side|dict(states=states,roles=roles,p_D=p,admitted_n=sorted(quotas),effective_B_atoms=len(eff))
    other = budget_mass(result)
    check(eff.keys()==other.keys() and all(abs(w-other[b])<1e-11 for b,w in eff.items()),"FLEX_EFFECTIVE_BUDGET_CHANGED")
    return result


def project(r1,time):
    day = r1["day"]
    check(r1["id"]==time["id"] and r1["pool"]==time["pool_version"] and (r1["latest"] is None or r1["latest"]<day),
          "FLEX_PREMATCH_CUTOFF_OR_PARENT_KEY_CHANGED")
    parts = []
    for side,clock in zip(r1["sides"],time["sides"],strict=True):
        eligible = [row[0] for row in side["named"] if row[3] is not None]
        check(side["team"]==clock["team"] and eligible==[p[0] for p in clock["nodes"] if p[7]] and
              (clock["max_shape_day"] is None or clock["max_shape_day"]<day),"FLEX_R1_OWNERSHIP_OR_PAST_PROFILE_CHANGED")
        parts.append(flex_side_projection(side,clock["shapes"]))
    own = [{p[0] for p in o["named"] if p[3] is not None} for o in parts]
    check(len(own)==2 and not own[0]&own[1],"FLEX_DOUBLE_TEAM_ELIGIBILITY")
    return r1|dict(sides=parts)


def probability_sum(values,mass):
    return sum(w*v for w,v in zip(mass,values,strict=True) if w)


def log_probability_sum(values,mass):
    active = [(v,w) for v,w in zip(values,mass,strict=True) if w]
    if len(active)==1:
        return active[0][0]
    if len(active)==2:
        return log_mix(active[0][0],active[1][0],active[1][1])
    return logsumexp([v+np.log(w) for v,w in active],axis=0)


class Mixture:
    def __init__(self, old, reserve, flex, rho, eta=ETA):
        self.parts = (old,reserve,flex)
        self.mass = weights(rho,eta)
        check(old.keys==reserve.keys==flex.keys and abs(sum(self.mass)-1.)<1e-14,"FLEX_MIXTURE_COORDINATES_OR_MASS_CHANGED")
        self.keys = old.keys
        self.law = self
        self.rho,self.eta = rho,eta

    def log_p0_N(self,home,away):
        return float(log_probability_sum([p.log_p0_N(home,away) if w else None for p,w in zip(self.parts,self.mass)],self.mass))

    def log_p0_G(self,home,away):
        return float(log_probability_sum([p.log_p0_G(home,away) if w else None for p,w in zip(self.parts,self.mass)],self.mass))

    def log_full(self,vectors):
        return float(log_probability_sum([p.law.log_full(vectors) if w else None for p,w in zip(self.parts,self.mass)],self.mass))

    def log_K0(self,vectors,totals=None):
        s = [np_ints(v) for v in vectors]
        n = [int(v.sum()) for v in s]
        if len(s)!=2 or any(len(v)!=len(k) for v,k in zip(s,self.keys)) or (totals is not None and n!=list(totals)):
            raise ValueError("FLEX_INVALID_VECTOR_COORDINATES_OR_TOTAL")
        if self.eta==0 or self.rho==0:
            return SupportMixture(*self.parts[:2],self.rho).log_K0(s,n)
        volume = self.log_p0_N(*n)
        return self.log_full(s)-volume if np.isfinite(volume) else None

    def marginal(self,side,key,n,what="S"):
        out = [np.array(p.marginal(side,key,n,what)) if w else None for p,w in zip(self.parts,self.mass)]
        return tuple(map(float,probability_sum(out,self.mass)))

    def branch_posterior(self,totals):
        n = np_ints(totals)
        if len(n)!=2:
            raise ValueError("FLEX_EXPECTED_TWO_TEAM_TOTALS")
        value = np.array([np.log(w)+p.log_p0_N(*n) if w else -np.inf for p,w in zip(self.parts,self.mass)])
        norm = logsumexp(value)
        return np.exp(value-norm) if np.isfinite(norm) else None

    @staticmethod
    def choose(masses,rng):
        active = np.flatnonzero(masses)
        return int(active[0]) if len(active)==1 else int(rng.choice(len(masses),p=np.asarray(masses)/sum(masses)))

    def sample_hidden_given_N(self,totals,rng):
        p = self.branch_posterior(totals)
        if p is None:
            return None
        j = self.choose(p,rng)
        state = self.parts[j].sample_hidden_given_N(totals,rng)
        check(state is not None,"FLEX_POSTERIOR_SELECTED_IMPOSSIBLE_STATE")
        return dict(branch=BRANCHES[j],state=state)

    def sample_allocation_given_N_and_hidden(self,totals,hidden,rng):
        if hidden is None:
            return None
        j = BRANCHES.index(hidden["branch"])
        check(self.mass[j]>0,"FLEX_HIDDEN_BRANCH_HAS_ZERO_PRIOR")
        row = self.parts[j].sample_allocation_given_N_and_hidden(totals,hidden["state"],rng)
        return row|dict(branch=BRANCHES[j])

    def sample(self,rng):
        j = self.choose(self.mass,rng)
        return self.parts[j].sample(rng)|dict(branch=BRANCHES[j])
