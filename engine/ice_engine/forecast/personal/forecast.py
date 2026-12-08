import numpy as np
from ice_engine.core.files import digest
from ice_engine.forecast.score import draw as draw_random
from ice_engine.forecast.score import draw as draw_work
from ice_engine.forecast.score import mixture as predictions
from ice_engine.forecast.score import scenarios
from ice_engine.forecast.score.team import hashed_array
from ice_engine.team.parent import check
from ice_engine.forecast.versions import PlayerGoals as c
from ice_engine.forecast.personal import kernel


def probabilities(side):
    if not side["players"]:
        return np.empty((len(c.METHODS),0))
    return np.asarray([[p["pi6"] for p in side["players"]],
                       [.5 for _ in side["players"]],
                       [p["role_p"] for p in side["players"]],
                       [p["personal"][0] for p in side["players"]]],dtype=float)


def roster_inputs(parent,rate):
    keys=[d["keys"] for d in rate["sides"]]
    check((rate["game_id"],rate["coordinate"],keys)==(parent.id,parent.coordinate,[list(s) for s in parent.keys])
        and not parent.fallback and rate["date"]==parent.law.issued["date"] and
        rate["latest_fact"]<rate["date"] and rate["pregame_role_max_date"]<rate["date"],
        "R7_ODDS_OR_ROSTER_COULD_NOT_BIND")
    original=[next((j for j,p in enumerate(s["players"]) if p["free"]),None) for s in rate["sides"]]
    check(original==predictions.first_names(parent),"R7_COMPOUND_PREGAME_PARTICIPANT_CHANGED")
    names=[s["players"][j]["player"] if j is not None else None for s,j in zip(rate["sides"],original,strict=True)]
    return [probabilities(s) for s in rate["sides"]],original,names


def sample(parent, rate, identity, stream, block, size, *, measure=scenarios.measure_pregame):
    p,chosen,_=roster_inputs(parent,rate)
    seed,rng=draw_random.initialize(c.SEED,identity,parent.id,stream,block)
    x = measure(parent, size, seed)
    totals,proposals=draw_random.new_totals(parent.team,x.n,x.old_m,c.B,rng)
    masses,events,residual,retained=[],[],[],[]
    for i,(shots,pi) in enumerate(zip(x.shots,x.conversions,strict=True)):
        names=shots.shape[1]-4
        check(p[i].shape==(len(c.METHODS),names) and np.array_equal(pi[:,:names],np.broadcast_to(p[i][0],pi[:,:names].shape)),
              "R7_PARENT_PI6_ACTUAL_NAMED_CONVERSION_DIFFERS")
        drawn,_=scenarios.allocate_checked(shots,pi,totals[:,i],x.goal_rng.random(shots.shape),marginal=False)
        rem=drawn[:,-4:]
        k=totals[:,i]-rem.sum(axis=1)
        pmf,event=kernel.named_probabilities(shots[:,:names],k,p[i],chosen[i] if chosen[i] is not None else -1)
        check(np.array_equal(k,drawn[:,:names].sum(axis=1)) and np.all(rem<=shots[:,-4:]),
              "R7_PARENT_RESIDUAL_OR_NAMED_SUM_CHANGED")
        masses.append(pmf)
        events.append(event)
        residual.append(hashed_array(rem))
        retained.append(hashed_array(k))
    compound=None
    if None not in chosen:
        # При заданных общих X, командном m и полном r распределения по игрокам
        # двух команд независимы во всех вариантах
        joint=events[0]*events[1]
        win=totals[:,0]>totals[:,1]
        compound=np.stack([joint.mean(axis=1),(events[0]*win).mean(axis=1),events[0].mean(axis=1),
                          events[1].mean(axis=1),np.full(len(c.METHODS),win.mean())],axis=1).tolist()
    return dict(stream=stream,block=block,seed=seed,pmf=[draw_work.array(z) for z in masses],compound=compound,
        volume_sha256=hashed_array(x.n),team_goals_sha256=hashed_array(totals),shot_sha256=[hashed_array(s) for s in x.shots],
        roster_sha256=x.roster_signatures,residual_sha256=residual,named_totals_sha256=retained,draw_proposals=proposals,
        volume_proposals=x.proposals,shared_signature=digest([hashed_array(x.n),hashed_array(totals),residual,retained]))
