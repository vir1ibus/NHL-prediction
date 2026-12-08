from dataclasses import replace

import numpy as np
from ice_engine.forecast.personal import forecast, kernel
from ice_engine.forecast.score import draw as draw_release
from ice_engine.forecast.score import scenarios
from ice_engine.forecast.score.draw import load_array
from ice_engine.forecast.score.goals import allocate_goals
from ice_engine.forecast.versions import PlayerGoals as c
from ice_engine.team.parent import check


def allocate_retaining_residual(shots,parent_pi,original,options,random):
    n=shots.shape[1]-4
    r=original[:,n:].copy()
    k=original[:,:n].sum(axis=1)
    if not n:
        return original.copy()
    p=kernel.effective(parent_pi[:,:n],options)
    sampled,_=scenarios.allocate_checked(shots[:,:n],p,k,random[:,:n],marginal=False) if np.all(
        (shots[:,:n]==0)|((p>0)&(p<1))) else general_alloc(shots[:,:n],p,k,random[:,:n])
    out=np.column_stack([sampled,r])
    check(np.array_equal(out[:,n:],r) and np.array_equal(out.sum(axis=1),original.sum(axis=1))
          and np.all((0<=out)&(out<=shots)),"R7_FULL_SCENARIO_RESIDUAL_CHANGED")
    return out


def general_alloc(shots,p,k,rng):
    return allocate_goals(shots,p,k,rng,False)


class Allocation:
    def __init__(self,parent,rate,method,version,record):
        self.parent,self.rate,self.method,self.version,self.record=parent,rate,method,version,record
        self.p,_,_=forecast.roster_inputs(parent.forecast,rate)

    def team(self):
        return self.parent.prepare(c.B)

    def personal_pmf(self,side,player):
        if side not in (0,1) or player not in self.record["keys"][side][:-4]:
            raise ValueError("R7_OUTSIDE_NAMED_SUPPORT")
        j=self.record["keys"][side].index(player)
        p=assemble(self.record,side).mean(axis=(0,1))[c.METHODS.index(self.method),:,j]
        return dict(probabilities=p.tolist(),status="OK_APPROXIMATE",budget=self.record["budget"],version=self.version)

    def conditional_log_probability(self,side,shots,parent_pi,goals):
        if side not in (0,1) or len(shots)!=self.p[side].shape[1]+4 or len(goals)!=len(shots):
            raise ValueError("R7_COORDINATE_MISMATCH")
        m=sum(goals)
        rest=kernel.residual_kernel_parent(shots,parent_pi,m,goals[-4:])
        if np.isneginf(rest):
            return rest
        p=kernel.effective(parent_pi[:-4],self.p[side][c.METHODS.index(self.method)])
        return rest+kernel.conditional_log(shots[:-4],goals[:-4],p)

    def sample(self,size,stream=0):
        q,m,draw,proposals=draw_release.shared_draw(self.parent,c.B,c.DRAW_VERSION,size,stream)
        i=c.METHODS.index(self.method)
        a=[]
        for side,((current,u),old) in enumerate(zip(draw,q.sides,strict=True)):
            goals=current if self.method==c.DRAW else allocate_retaining_residual(
                old.shots,q.conversion[side],current,self.p[side][i],u)
            v=replace(old,goals=goals)
            v.validate(q.volume[:,side])
            check(np.array_equal(v.goals.sum(axis=1),m[:,side]),"R7_PUBLIC_SCENARIO_TOTALS")
            a.append(v)
        return dict(volume=q.volume,team_goals=m,sides=tuple(a),version=self.version,proposals=proposals)


def assemble(d,side):
    raw=sorted(d["blocks"],key=lambda q:(q["stream"],q["block"]))
    check([(x["stream"],x["block"]) for x in raw]==[(s,j) for s in (0,1) for j in range(c.BLOCKS)],
          "R7_STREAM_BLOCK_KEYS_CHANGED")
    q=[load_array(x["pmf"][side]) for x in raw]
    width=max(p.shape[1] for p in q)
    m,_,n=q[0].shape
    full=np.stack([np.pad(p,((0,0),(0,width-p.shape[1]),(0,0))) for p in q]).reshape(2,c.BLOCKS,m,width,n)
    check(np.max(np.abs(full.sum(axis=3)-1),initial=0.)<=1e-8,"R7_PMF_NOT_NORMALIZED")
    return full
