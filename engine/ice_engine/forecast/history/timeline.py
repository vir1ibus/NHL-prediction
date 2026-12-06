import numpy as np

from ice_engine.baselines import model as baseline
from ice_engine.core.files import digest
from ice_engine.forecast.history import contract as c
from ice_engine.forecast.ice_time import history as clock_history
from ice_engine.individual import contract as individual_contract
from ice_engine.individual import factor
from ice_engine.individual import lineup as flex_geometry
from ice_engine.individual import lineup as support_roster
from ice_engine.individual import timebank
from ice_engine.roster import bank as rb, contract as rc, inputs as roster_input
from ice_engine.source_archive import api, contract as sc
from ice_engine.source_archive.index import CLOCK
from ice_engine.team import contract as tc, fit as team_fit
from ice_engine.team.law import forecast_law
from ice_engine.team.parent import check
from ice_engine.team.partitions import new_law

ALLOWED_HISTORY = (*tc.FIT_SPLITS, c.OUTER)


def monthly_params(state, cutoff):
    ns = list(team_fit.eligible(state.team, cutoff, tc.SOG, ALLOWED_HISTORY))
    gs = list(team_fit.eligible(state.team, cutoff, tc.GOALS, ALLOWED_HISTORY))
    s = team_fit.regression(ns,cutoff,tc.SOG,allowed_roles=ALLOWED_HISTORY)
    g = team_fit.regression(gs,cutoff,tc.GOALS,allowed_roles=ALLOWED_HISTORY)
    lo, sequential=team_fit.factor_rows(state.issued,state.team,cutoff,allowed_roles=ALLOWED_HISTORY)
    q=team_fit.dispersion(sequential,lo,cutoff)
    clock=state.time.checkpoint(cutoff,clock_history.regression(state.time.blocks))
    return dict(date=cutoff, team_s=s, team_g=g, team_factor=q, time=clock)


def checkpoints(state):
    return dict(baseline=state.baseline.prefix, roster=state.roster.prefix, rate=state.rate.prefix,pi=state.pi.prefix,
                roles=digest([state.role.latest, state.role.totals]), d1_t1=state.time.training,tempo=state.factor.prefix)


def prepared(state, fixture, data, fit, versions):
    frame,pools,snapshot,team_frame=data
    game_id,day=fixture.game_id,fixture.day
    b=state.baseline.predict(baseline.Frame.load(frame))
    fixed,_=roster_input.frame(b,digest(b),pools,snapshot,day,fixture.split,fixture.season,[fixture.home,fixture.away])
    frozen_roster=state.roster.freeze(fixed)
    roster_document=rb.roster_doc(frozen_roster,rc.ROSTER["budgets"][-1],rc.ROSTER["seed"])
    budget=rb.budget_doc(b)
    clock=rb.recipe(frozen_roster,roster_document,budget,rc.RANDOM["seed"])
    rate=state.rate.freeze(frame,digest(frame))
    pi=state.pi.freeze(frame,digest(frame))
    h=state.factor.freeze(day)|dict(id=game_id,day=day,split=fixture.split)
    comp=dict(id=game_id,day=day,split=fixture.split,year=fixture.season,pool=frozen_roster["pool_version"],
                source_baseline=b["forecast_id"],clock_feature=b["feature_version"], rate=rate,pi=pi,factor=h,
                source_hashes=[digest(q) for q in (b,rate,pi,h,frozen_roster)],methods=list(individual_contract.MAIN),
                time_seed=individual_contract.NUMERIC["budget_seed"],time_order=individual_contract.NUMERIC["production_nodes"])
    reserve=support_roster.projection(comp,frozen_roster,budget,b)
    flex=flex_geometry.project(reserve,frozen_roster)
    for i,(source,shape,bc,new) in enumerate(zip(reserve["sides"],frozen_roster["sides"],budget["sides"],flex["sides"],strict=True)):
        gone,_=flex_geometry.verify_budget(source,shape["shapes"],bc,game_id,i,comp["time_order"],comp["time_seed"])
        new["excluded_R1_atoms"]=gone
    control=dict(day=day,teams=[frozen_roster["team"] for frozen_roster in b["teams"]],id=b["forecast_id"], split=b["split"],
                 season=b["season"],feature=b["feature_version"],scope=b["stat_scope"],channel=b["target_channel"],
                 scales=b["common_joint_scales"], laws={m:list(map(list,zip(*(s[k][:2] for s in b["teams"]))))
                            for m,k in ((tc.BASE,"b0_team"),(tc.BOTTOM,"b0_bu"))})
    t_reg=team_fit.predict(team_frame,fit["team_s"],fit["team_g"],control)
    t_law,kernel=new_law(t_reg,fit["team_factor"],49,dict(versions=versions))
    forecast=state.time.freeze(frame,rate,fit["time"])
    coords=[dict(team=s["team"],named=[p[0] for p in s["players"]],residuals=list(sc.RESIDUALS)) for s in b["teams"]]
    cid=digest([game_id,day,coords])
    priors=state.role.priors()
    rates=dict(game_id=game_id,cutoff=day,max_fact=state.role.latest,split=fixture.split,priors=priors,coordinate_set_id=cid,
               sides=[dict(team=s["team"],nodes=[state.role.estimate(p,roster_document,day,priors) for p,roster_document,*_ in s["nodes"]])
                      for s in rate["sides"]])
    docs=dict(baseline=b, component=comp, reserve=reserve, flex=flex, team=t_law)
    docs.update(zip(CLOCK,(frozen_roster,roster_document,budget,clock),strict=True))
    return dict(game_id=game_id,date=day,season=fixture.season,split=fixture.split,docs=docs,coordinates=dict(id=cid,sides=coords),
                t1=forecast, team_reg=t_reg, team_kernel=kernel, roles=rates, histories=checkpoints(state),
                max_history=b["max_history_date"], source_feature=frame["feature"])


class SingleArchive:
    """Читаем распределения по описанию предматчевого расчёта."""
    def __init__(self, data, versions):
        self.data,self.records,self.cache=data,{},{}
        for name in (sc.P0,sc.MIX,sc.BASE,sc.BOTTOM,sc.IND):
            reference=digest([data["game_id"],data["source_feature"],versions.get(name),name,
                        data["histories"]])
            self.records[name]=dict(source_version=versions.get(name,name),forecast_sha256=reference)
        self.docs=data["docs"]

    def load(self,gid,name,version):
        rec=self.records[name]
        check(self.data["game_id"]==gid and rec["source_version"]==version,"FORECAST_PRE_GAME_QUERY_ADDRESS")
        if name not in self.cache:
            d=self.docs
            coord=self.data["coordinates"] if name in (sc.P0,sc.BOTTOM) else None
            if name==sc.P0:
                law=api.individual(d["baseline"],d["component"],[d[k] for k in CLOCK],d["reserve"],d["flex"])
                check(np.allclose(law.mass,sc.BRANCH_MASS,rtol=0,atol=1e-15),"FORECAST_PRE_GAME_BRANCH_MASS_CHANGED")
            elif name in (sc.MIX,sc.IND,sc.BASE):
                law=forecast_law(d["team"],name,self.data["team_kernel"])
            else:
                keys=[s["named"]+s["residuals"] for s in coord["sides"]]
                law=api.baseline_law(name,d["baseline"],keys)
            self.cache[name]=api.FrozenLaw(name,law,rec,coord)
        return self.cache[name]

    def read_documents(self,gid,name):
        check(gid==self.data["game_id"] and name in self.records,"FORECAST_PRE_GAME_QUERY_ADDRESS")
        return dict(game_id=gid,game_date=self.data["date"]),self.docs


def _trace_history(rows, day, key):
    return [(day,x["game_id"],digest(x["history"][key]),x["history"][key]) for x in rows if x["history"][key] is not None]


def add_history(state, day, forecasts, rows, fitted):
    base=[(x["game_id"],x["history"]["baseline"],c.OUTER) for x in rows if x["history"]["baseline"] is not None]
    state.baseline.add(day,base)
    state.roster.add_day(day,_trace_history(rows, day, "roster"),allowed_roles=ALLOWED_HISTORY)
    state.rate.update(day,_trace_history(rows, day, "rate"),allowed_roles=ALLOWED_HISTORY)
    state.pi.update(day,_trace_history(rows, day, "pi"),allowed_roles=ALLOWED_HISTORY)
    by_gid={r["game_id"]:r for r in forecasts}
    moments=[]
    for row in rows:
        game_id=row["game_id"]
        fixture=by_gid[game_id]
        docs=fixture["docs"]
        v2=row["v2"]
        sides=v2["legacy"]["N"]
        if None not in sides:
            history=docs["component"]
            clocks=timebank.expansion(*(docs[k] for k in CLOCK),history["time_order"],history["time_seed"])
            m=factor.moment_source(history["rate"],docs["baseline"],clocks)
            moments.append((game_id,m,sides,digest(m)))
        role_lookup={(s["team"],n["player"]):n["role"] for s in fixture["roles"]["sides"] for n in s["nodes"]}
        for t,p,role,s,sec in row["history"]["role_increments"]:
            # До расчёта интенсивностей исключаем игроков,
            # заявленных сразу за обе команды
            state.role.advance(day,game_id,p,role_lookup.get((t,p),role),s,sec)
        state.time.put(v2,model=fitted["time"]["model"])
        if row["team_training"]:
            state.team.append(row["team_training"])
        state.issued[game_id]=fixture["team_reg"]
    state.factor.update(day,moments)
    state.time.finish_day()
