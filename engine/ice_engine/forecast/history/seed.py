import json
import zlib
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date
from itertools import groupby

import numpy as np

from ice_engine.baselines.parent import confirmed
from ice_engine.baselines.storage import restore as restore_baseline, unpacked
from ice_engine.core.files import digest, read_json
from ice_engine.core.state import inside
from ice_engine.forecast.allocation import history as role_history
from ice_engine.forecast.counts.shape import PARENT_ROOT as CLOCK_RUN
from ice_engine.forecast.ice_time import history as clocks
from ice_engine.individual import fit as individual
from ice_engine.individual import fit as fit_rate
from ice_engine.individual import storage as individual_storage
from ice_engine.recovery.store import reader
from ice_engine.roster.history import restore as restore_roster
from ice_engine.roster.inputs import row_stream
from ice_engine.team import data as team
from ice_engine.team.parent import check
from ice_engine.team.partitions import documents

APRIL = "2024-04"


def latest(objects, label):
    values = [(p,r) for p,r in objects.items() if r.get("descriptor",{}).get("kind")==label
              and r["descriptor"].get("month")==APRIL]
    check(len(values)==1, f"FORECAST_MISSING_ACCEPTED_CHECKPOINT_{label}")
    return values[0]


def pinned_json(run, directory, name):
    m = read_json(directory/"manifest.json")
    path=directory/name

    return read_json(confirmed(run.project,path,m["output_sha256"][name],run.parents["protected"]))


class TimePast:
    def __init__(self):
        self.rate=fit_rate.Rate()
        self.people=defaultdict(clocks.Player)
        self.errors=defaultdict(lambda: defaultdict(list))
        self.blocks=[]
        self.latest=None
        self.counts=Counter()
        self.training="FORECAST_T1_SEQUENTIAL_SEED"
        self.pending=[]
        self.daily=[]

    def put(self, obs, entries=None, model=None):
        if not obs["history_allowed"]:
            return
        day, game_id=obs["date"],obs["game_id"]
        today=date.fromisoformat(day)
        keys=[a for a in obs["actors"] if a["kind"]=="SKATER" and not a["duplicate_team"]
              and (a["D1"] or a["T1"] or a["F"])]
        n=sum(a["T1"] for a in obs["actors"])
        old={(r["team"],r["player"]):r for r in (entries or [])} if entries is not None else None
        rate_by_team=defaultdict(list)
        observed=[]
        roles=[]
        for a in keys:
            t,p=a["team"],a["player"]
            prev=self.people[p]
            role=a["old_rate"][0] if a["old_rate"] else a["role"]
            if a["D1"]:
                rate_by_team[t].append([p,role,a["S"],a["T"]])
                self.counts.update(rate_rows=1,rate_seconds=a["T"],rate_sog=a["S"],rate_zeros=a["S"]==0)
            if a["T1"]:
                if old is None:
                    x=clocks.serial(prev.row(today,t,prev.role))
                    actual_role=prev.role
                else:
                    r=old[t,p]
                    check(r["time_used"] and r["reg_seconds"]==a["T"], "FORECAST_SAVED_T1_ADMISSION_CHANGED")
                    x=r["features"]
                    actual_role=prev.role
                observed.append((x,np.log1p(a["T"]),1./n))
                roles.append(actual_role)
                self.counts.update(time_rows=1,time_seconds=a["T"])
        if observed:
            xv,y,w=zip(*observed,strict=True)
            self.pending.extend(observed)
            if model and obs["season"]>=2021:
                error=np.asarray(y)-clocks.predict(model,xv)
                for role,value in zip(roles,error,strict=True):
                    if np.isfinite(value):
                        self.errors[obs["season"]][role].append(float(value))
        if rate_by_team:
            self.rate.add(dict(sides=[[s["team"],s["N"],rate_by_team[s["team"]]] for s in obs["sides"]]))
        self.daily.extend((today,a) for a in keys)
        if keys:
            self.latest=day
            self.training=digest([self.training,day,game_id,[[a["team"],a["player"],a["S"],a["T"],a["D1"],a["T1"]]
                                                        for a in keys]])

    def finish_day(self):
        for when,a in self.daily:
            self.people[a["player"]].add(when,a)
        self.daily=[]

    def finish_month(self):
        if self.pending:
            x,y,w=zip(*self.pending,strict=True)
            self.blocks.append((np.asarray(x,dtype=float),np.asarray(y),np.asarray(w)))
            self.pending=[]

    def checkpoint(self, cutoff, model):
        check(self.latest and self.latest<cutoff, "FORECAST_T1_FIT_NOT_STRICTLY_PAST")
        bank=clocks.bank_for(self.errors)
        return dict(cutoff=cutoff, model=model, errors=bank, bank_sha256=digest(bank),
                    max_fact=self.latest, training_sha256=self.training, prior=dict(self.counts))

    def freeze(self, frame, old, fitted):
        today=date.fromisoformat(frame["day"])
        rows=[]
        model=fitted["model"]
        check(self.latest<frame["day"] and fitted["cutoff"]<=frame["day"], "FORECAST_D1_T1_FUTURE_INPUT")
        for src in old["sides"]:
            t=src["team"]
            names={p:self.people[p].row(today,t,r) for p,r,*_ in src["nodes"]}
            anon={r:clocks.anonymous(r,model) for r in ("F","D")}
            x=[*names.values(),*anon.values()]
            rows.append(dict(team=t,keys=list(names),roles=[p[1] for p in src["nodes"]],
                   features=[clocks.serial(q) for q in x],mu=clocks.serial(clocks.predict(model,x)),anonymous=list(anon),
                   rates=[self.rate.conditional(p,r)[0] for p,r,*_ in src["nodes"]],
                   anonymous_rates=[self.rate.rates(r)[0] for r in anon]))
        return dict(game_id=frame["id"],date=frame["day"],split=frame["split"],sides=rows,before=self.latest,
                    cutoff=fitted["cutoff"], components=digest(old), rate_training_sha256=self.training,
                    clock_training_sha256=self.training,bank_sha256=fitted["bank_sha256"])


def time_past(run, objects):
    state=TimePast()
    e=run.project/CLOCK_RUN/"evidence"
    sources=run.parents["older"]["parent_sources"]
    old=read_json(e/"partition_reuse.json")
    inputs=[r for r in old if r["descriptor"]["kind"]=="revised_observation"]

    with closing(reader(inside(run.project, sources["training"]["file"]))) as db:
        admissions=iter(row_stream(db,"admissions"))
        current=next(admissions,None)
        for obj in sorted(inputs,key=lambda r:r["descriptor"]["month"]):
            month=obj["descriptor"]["month"]
            check(month<=APRIL,"FORECAST_EXISTING_TIME_BANK_FUTURE_MONTH")
            r=db.execute("SELECT sha256,body FROM fitted WHERE day=?", (month+"-01",)).fetchone()
            model=unpacked(r[1],r[0])["model"] if r else None
            for _,day in groupby(documents(inside(run.project, obj["file"]),"obs_v2"),key=lambda v:v["date"]):
                for v in day:
                    if v["history_allowed"]:
                        key=(v["date"],v["game_id"])
                        check(current is None or current[:2]>=key,"FORECAST_SAVED_ADMISSION_HAS_NO_OBSERVATION")
                        records=[]
                        if current is not None and current[:2]==key:
                            records=current[-1]
                            current=next(admissions,None)
                        state.put(v,records,model)
                state.finish_day()
            state.finish_month()
        check(current is None,"FORECAST_SAVED_TRAINING_HAS_LEFTOVER_ADMISSION")
    check(state.counts["time_rows"]==524887 and state.counts["rate_rows"]==524790,
          "FORECAST_TRAINING_EXPOSURE_CLOSURE_MISMATCH")
    return state


def team_past(run, archive):
    objects=archive.manifest["objects"]
    catalogs=defaultdict(dict)
    for path,entry in objects.items():
        d=entry.get("descriptor",{})
        mon=d.get("month")
        k=d.get("kind")
        if mon and mon<=APRIL and k in ("data_gate","history","team_reg"):
            check(k not in catalogs[mon],"FORECAST_DUPLICATE_PREVIOUS_T7_INPUT")
            catalogs[mon][k]=path
    past=[]
    prior={}
    for month, refs in sorted(catalogs.items()):
        if "data_gate" not in refs:
            continue
        if month>="2023-10" and "team_reg" in refs:
            for d in documents(archive.files.get(refs["team_reg"]),"team_reg"):
                prior[d["id"]]=d
        with closing(reader(archive.files.get(refs["data_gate"]))) as t, closing(
                reader(archive.files.get(refs["history"]))) as h:
            for game_id, a, b in t.execute("SELECT t.game_id,t.payload,f.payload FROM training t JOIN frames f USING(game_id) ORDER BY t.day,t.game_id"):
                frame=json.loads(b)
                claim,form,body=h.execute("SELECT sha256,format,body FROM snapshots WHERE game_id=?",(game_id,)).fetchone()
                check(frame["feature"]==claim,"FORECAST_T7_PRIOR_FEATURE_RECEIPT_CHANGED")
                document=team.project_snapshot(json.loads(zlib.decompress(body)),frame)
                sides=json.loads(a)
                past.append(dict(frame=document,values=[team.checked_counts(s,g) for _,s,g,*_ in sides]))
    check(past and len(prior)>1000 and max(r["frame"]["day"] for r in past)<"2024-10-01",
          "FORECAST_MISSING_T7_STRICTLY_PAST_ROWS")
    return past,prior


class Initial:
    def __init__(self,run):
        arc=run.parents["older"]["archive"]
        objects=arc.manifest["objects"]
        b,bref=latest(objects,"fit")
        r,rref=latest(objects,"roster_history")
        a,aref=latest(objects,"rate_fit")
        p,pref=latest(objects,"conversion_fit")
        self.baseline=restore_baseline(arc.files.get(b),bref["descriptor"]["calculation_model"])
        self.roster=restore_roster(arc.files.get(r),rref["descriptor"]["model"])
        self.rate=individual.History("rate_obs",aref["descriptor"]["model"],individual.read_state(arc.files.get(a)))
        self.pi=individual.History("pi_obs",pref["descriptor"]["model"],individual.read_state(arc.files.get(p)))
        individual_folder=run.project/"models/training/individual/2026-11-28_c05a5fb22ff34f12ac4aee0acb4b892a"
        factors=pinned_json(run,individual_folder,"evidence/factor_fit_manifest.json")["partitions"]
        source=next(x for x in factors if x["descriptor"]["month"]==APRIL)

        fx=confirmed(run.project,source["file"],source["sha256"],run.parents["protected"])
        self.factor=individual_storage.factor_previous(fx)
        role_folder=run.parents["older"]["stage10"]
        history=pinned_json(run,role_folder,"role_fit_manifest.json")["histories"][APRIL]
        rl=confirmed(run.project,history["file"],history["sha256"],run.parents["protected"])
        with closing(reader(rl)) as db:
            self.role=role_history.History(role_history.checkpoint(db))
        self.time=time_past(run,objects)
        self.team,self.issued=team_past(run,arc)
        self.lineage=dict(baseline=bref["sha256"],roster=rref["sha256"],rate=aref["sha256"],pi=pref["sha256"],
                          factor=source["sha256"],role=history["sha256"],time=self.time.training,
                          team_rows=digest([[x["frame"]["day"],x["frame"]["id"],x["values"]] for x in self.team]))
