#!/usr/bin/env python3
import csv
import gzip
import json
from argparse import ArgumentParser
from ast import literal_eval
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import date, datetime
from hashlib import file_digest, sha256
from io import BytesIO, TextIOWrapper
from itertools import product
from math import comb, exp, fsum, isclose, log, log1p
from pathlib import Path
from statistics import median
from struct import iter_unpack, unpack
from zipfile import ZipFile

SPEC="03db7df3478cb795e90fe4863be7735d7e241546d98679bac0f5bc7e78fb6343"
ORIGIN="119e98967cc67392ce59aef8122b4f64fa7e35ff429afe0f56a88c50be6bcbcd"
R7_PANEL="3d46fb56a9a3b502799de837403439b18def2041648253d5b1509d1ba95c79fe"
R7_BANKS="7d8b5466b08e69d63b5245679a0b9f64d8de818fc68b3a131c97163a07176468"
R7_EXAMPLES={
    2024020001:"e184fde8c2674a9a73faa79016a3915c3bd7ca25d29ee31a8d46fc1ad94b0795",
    2025020001:"ab4fc8bdac45dcad69c2d5a92776862e3e9f5ef6bfc690260d4d403fa20ed056",
}
B=.40248225440080077
DRAW="DIRECT_SG_DRAW"
PERSONAL="DRAW_GOAL_PERSONAL"
LAW="4b0b082da58618cd3d825aebb830a277ba7f511e0ccac07d16aaec17f66e9dfd"
METHODS=(DRAW,"DRAW_GOAL_EQUAL","DRAW_GOAL_ROLE",PERSONAL)
CANDIDATE="EQUIVALENT_OPTIMIZATION_CANDIDATE"
NO_SPEED="EQUIVALENT_NO_SPEED_GAIN"
UNCERTAIN="PERFORMANCE_UNCERTAIN"
OLD="OLD_EXACT_FROZEN"


def must(ok,label):
    if not ok:
        raise ValueError(label)


def canonical(v):
    return json.dumps(v,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(",",":")).encode()


def digest(v):
    return sha256(canonical(v)).hexdigest()


def near(a,b,tol=1e-10):
    return isclose(a,b,abs_tol=tol,rel_tol=0.)


class Proof:
    def __init__(self, path=None, archive=None, replacements=None):
        self.path,self.archive=path,archive
        self.replacements=replacements or {}

    def open(self,key):
        if key in self.replacements:
            return BytesIO(self.replacements[key])
        return self.archive.open(key) if self.archive else (self.path/key).open("rb")

    def body(self,key):
        with self.open(key) as data:
            return data.read()

    def sha(self,key):
        with self.open(key) as data:
            return file_digest(data,"sha256").hexdigest()

    def json(self,name):
        raw=self.body("evidence/"+name)
        return json.loads(gzip.decompress(raw) if name.endswith(".gz") else raw)

    def rows(self,name,top=False):
        key=name if top else "evidence/"+name
        with self.open(key) as source:
            raw=gzip.GzipFile(fileobj=source) if name.endswith(".gz") else source
            with TextIOWrapper(raw,encoding="utf-8-sig",newline="") as stream:
                yield from csv.DictReader(stream)

    def replaced(self,name,doc,outer=None):
        d={"evidence/"+name:canonical(doc)}
        if outer:
            key,value=next(iter(d.items()))
            new=deepcopy(outer)
            new["output_sha256"][key]=sha256(value).hexdigest()
            d["manifest.json"]=canonical(new)
        return Proof(self.path,self.archive,d)


def manifest(evidence):
    m=json.loads(evidence.body("manifest.json"))
    names=evidence.archive.namelist()
    members=m["output_sha256"]
    must(len(set(names))==len(names) and set(names)==set(members)|{"manifest.json"},"manifest membership")
    must(m["stage_id"]==evidence.json("authorization.json")["stage_id"] and m["spec_sha256"]==SPEC,"manifest protocol")
    for k,h in members.items():
        must(not k.startswith(("/", "\\")) and ".." not in k.split("/") and evidence.sha(k)==h,f"manifest checksum {k}")
    return m


def fixed(evidence):
    protocol=evidence.json("benchmark_protocol.json")
    payload=protocol["payload"]
    a=evidence.json("authorization.json")
    must(evidence.sha("evidence/"+a["stage_id"]+".md")==SPEC and digest(payload)==protocol["sha256"] and payload["b"]==a["b"]==B and
         payload["tau"]==a["tau"]==150 and a["parent_manifest"]==ORIGIN and payload["all_laws"][PERSONAL]==LAW and
         tuple(payload["methods"])==METHODS and payload["settings"]["seed"]==20261207 and payload["settings"]["streams"]==[0,1] and
         payload["settings"]["blocks"]==8 and payload["settings"]["budget"]==32768,"fixed parameters")
    must(payload["thresholds"]==dict(dev_min_gain=.05,median_ratio=.8,at_least_pairs=2,
         max_match_p95_ratio=1.05,no_pair_slowdown_above=1.05),"registered speed rules")
    must(evidence.sha("evidence/parent_r7_numerical_panel.csv")==R7_PANEL and
         evidence.sha("evidence/parent_r7_forecast_manifest.json")==R7_BANKS,"R7 proof inputs")
    panel=sorted((z["date"],int(z["game_id"]),int(z["season"])) for z in evidence.rows("parent_r7_numerical_panel.csv"))
    key_list=[(z["date"],int(z["game_id"]),int(z["season"])) for z in evidence.rows("benchmark_panel.csv")]
    must(panel==key_list and len(set(key_list))==60 and [g for _,g,_ in panel]==payload["development"]+payload["confirmation"]
         and Counter(y for _,_,y in panel)=={2023:20,2024:20,2025:20},"registered panel")
    banks=evidence.json("parent_r7_forecast_manifest.json")["partitions"]
    b=list(evidence.rows("input_bank_audit.csv"))
    found=set()
    byte_count=0
    for q in b:
        z=banks[q["partition"]]
        games=json.loads(q["games"])
        must((q["path"],q["sha256"],int(q["bytes"]))==(z["file"],z["sha256"],z["bytes"]) and
             set(games)==set(z["descriptor"]["games"]) and len(games)==int(q["game_count"]) and
             not found.intersection(games),"bank lineage or duplicate")
        found.update(games)
        byte_count+=int(q["bytes"])
    must(len(b)==len(banks)==239 and len(found)==3936 and byte_count==817106944 and
         Counter(k//1000000 for k in found)=={2023:1312,2024:1312,2025:1312},"bank census")
    return protocol,payload,found


def qtile(values,q):
    a=sorted(values)
    i=(len(a)-1)*q
    j=int(i)
    return a[j]+(i-j)*(a[min(j+1,len(a)-1)]-a[j])


def read_measurements(evidence,d):
    matches=defaultdict(list)
    cold={}
    warm=[]
    for z in evidence.rows("benchmark_match_times.csv.gz"):
        g=int(z["game_id"])
        must(z["mode"]=="COLD_COMPUTE" and z["input_sha256"]==d["input_digests"][str(g)] and
             int(z["scenario_count"])==65536 and int(z["thread_max"])==1,"per-match work denominator")
        work=json.loads(z["work"])
        must(work["pregame_calls"]==16 and work["roster_sides"]==131072 and work["named_tasks"]==524288 and
             z["logical_output_sha256"]==z["parent_logical_output_sha256"] and float(z["seconds"])>0.,
             "whole matched calculation")
        matches[z["phase"]].append(z)
    for z in evidence.rows("benchmark_runs.csv"):
        mode,phase=z["mode"],z["phase"]
        if mode=="RESUME":
            must(int(z["scenarios"])==0 and z["status"]=="VERIFIED_ARCHIVE_RECEIPT","separate cache measurement")
            continue
        if mode=="WARM_READ":
            must(int(z["scenarios"])==0 and int(z["games"])==60,"materialized card workload")
            warm.append(z)
            continue
        xx=matches[phase]
        keys=[int(x["game_id"]) for x in xx]
        times=[float(x["seconds"]) for x in xx]
        n=len(keys)
        must(mode=="COLD_COMPUTE" and phase not in cold and n==len(set(keys))==int(z["games"]) and
             int(z["scenarios"])==n*65536 and (int(z["budget"]),int(z["methods"]),int(z["streams"]),int(z["blocks"]))==(32768,4,2,8)
             and z["input_sha256"]==digest([[int(x["game_id"]),x["input_sha256"]] for x in xx])
             and z["output_sha256"]==digest([[int(x["game_id"]),x["logical_output_sha256"]] for x in xx])
             and z["status"]=="VALID","measured work/result receipts")
        duration=float(z["seconds"])
        dt=(datetime.fromisoformat(z["finished_at"])-datetime.fromisoformat(z["started_at"])).total_seconds()
        must(near(dt,duration,.10) and duration>=max(times) and near(qtile(times,.5),float(z["p50_match_seconds"]))
             and near(qtile(times,.95),float(z["p95_match_seconds"])) and
             0<int(z["observed_peak_rss_bytes"])<=16*1024**3,"duration/RSS and latency percentiles")
        if phase.startswith(("development-","pair-","scale-")):
            scope=d["development"] if phase.startswith("development-") else d["confirmation"] if phase.startswith("pair-") else d["scale"]
            must(keys==scope and int(z["workers"])==d["workers"],"paired package keys")
        cold[phase]=z
    must(cold.keys()==matches.keys() and len(warm)==3,"mode inventory")
    ready=defaultdict(list)
    for z in evidence.rows("warm_card_times.csv"):
        ready[z["phase"]].append(z)
    for a in warm:
        q=ready[a["phase"]]
        must([int(v["game_id"]) for v in q]==d["development"]+d["confirmation"]
             and near(qtile([float(v["seconds"]) for v in q],.95),float(a["p95_match_seconds"]))
             and a["output_sha256"]==digest([[int(v["game_id"]),v["card_sha256"]] for v in q]),"warm sample/order")
    return cold,matches,warm


def _matched_modes(cold, matches, a,b):
    x,y=cold[a],cold[b]
    must(x["algorithm"]=="REFERENCE" and y["algorithm"]=="OPTIMIZED","development implementations")
    names=("input_sha256","output_sha256","games","streams","budget","blocks","methods","workers","scenarios")
    must(all(x[k]==y[k] for k in names) and all(t["work"]==u["work"] for t,u in zip(matches[a],matches[b],strict=True)),
         "different work on paired inputs")
    return x,y


def compare_modes(evidence,d,cold,matches):
    v,w=_matched_modes(cold, matches, "development-reference","development-optimized")
    dev=float(w["seconds"])/float(v["seconds"])
    status=NO_SPEED
    result=None
    if dev<=.95:
        pairs=[]
        for n in range(1,4):
            x,y=_matched_modes(cold, matches, f"pair-{n}-reference",f"pair-{n}-optimized")
            elapsed=[r["started_at"] for r in (x,y)]
            must((elapsed[0]<elapsed[1])==(n!=2),"alternating order")
            pairs.append((x,y))
        a=[float(x["seconds"]) for x,_ in pairs]
        b=[float(y["seconds"]) for _,y in pairs]
        each=[t/u for u,t in zip(a,b,strict=True)]
        ratio=median(b)/median(a)
        p95a=median(float(x["p95_match_seconds"]) for x,_ in pairs)
        p95b=median(float(y["p95_match_seconds"]) for _,y in pairs)
        pass_gate=ratio<=.8 and sum(x<=.8 for x in each)>=2 and max(each)<=1.05
        status=CANDIDATE if pass_gate and p95b/p95a<=1.05 else NO_SPEED if ratio>.8 else UNCERTAIN
        result=dict(reference_median=median(a),optimized_median=median(b),ratio=ratio,speedup=1/ratio,reduction=1-ratio,
                    paired_ratios=each,p95_ratio=p95b/p95a,pairs_passing=sum(x<=.8 for x in each),status=status)
    else:
        must(not any(k.startswith("pair-") for k in cold),"late scope despite development stop")
    if status==CANDIDATE:
        must("scale-60" in cold and int(cold["scale-60"]["games"])==60,"sustained scale")
    return status,dev,result


def fixed_enumeration(doc):
    p,s,k=doc["odds_input_probabilities"],doc["shots"],doc["k"]
    raw={}
    for y in product(*(range(n+1) for n in s)):
        if sum(y)==k:
            raw[y]=fsum((0. if g==n*q else float("-inf")) if q in (0.,1.) else
                        log(comb(n,g))+g*log(q)+(n-g)*log1p(-q) for n,g,q in zip(s,y,p,strict=True))
    peak=max(raw.values(),default=float("-inf"))
    log_z=peak+log(fsum(exp(v-peak) for v in raw.values())) if peak!=float("-inf") else None
    marginal=[[0.]*(n+1) for n in s]
    states={tuple(z["goals"]):z for z in doc["states"]}
    must(states.keys()==raw.keys() and len(states)==len(doc["states"]),"small support")
    rare=[]
    for y,x in raw.items():
        logp=x-log_z if x!=float("-inf") else None
        v=states[y]
        if logp is None:
            must(v["probability"]==0 and all(v[k] is None for k in ("reference_log","optimized_log","log_probability")),"structural zero")
        else:
            must(all(v[k] is not None and near(logp,v[k],1e-8) for k in ("reference_log","optimized_log","log_probability"))
                 and isclose(v["probability"],exp(logp),abs_tol=0.,rel_tol=1e-8),"analytic conditional probability/log")
            if 0<v["probability"]<1e-85:
                rare.append(v)
        for j,g in enumerate(y):
            marginal[j][g]+=v["probability"]
    must(all(near(x,y,1e-12) for a,b in zip(marginal,doc["marginals"],strict=True) for x,y in zip(a,b,strict=True)) and
         near(fsum(z["probability"] for z in states.values()),doc["normalization"],1e-12),"small marginals")
    return rare


def arr(npz,name):
    with npz.open(name+".npy") as f:
        must(f.read(8)==b"\x93NUMPY\x01\x00","expected numpy layout")
        meta=literal_eval(f.read(unpack("<H",f.read(2))[0]).decode("ascii"))
        raw=f.read()
    fmt={"<i4":"<i","<i8":"<q","<f8":"<d"}
    must(not meta["fortran_order"] and len(meta["shape"]) in (1,2),"array shape")
    n,m=(*meta["shape"],1)[:2]
    a=[t[0] for t in iter_unpack(fmt[meta["descr"]],raw)]
    must(len(a)==n*m,"array length")
    return [a[i:i+m] for i in range(0,len(a),m)],sha256(raw).hexdigest()


def real(evidence,scenario_records=None):
    totals=0
    for g,sha in R7_EXAMPLES.items():
        folder=f"serving_examples/{g}"
        d=evidence.json(folder+".json")
        n=d["scenarios"]
        if scenario_records is not None:
            must(scenario_records[g]==n,"scenario witness denominator")
        must(n==96 and d["b"]==B and d["game_id"]==g and d["last_fact"]<d["date"] and
             not d["known_outcome_used"] and evidence.sha("evidence/"+folder+".npz")==sha,"real scenario provenance")
        with ZipFile(BytesIO(evidence.body("evidence/"+folder+".npz"))) as archive:
            q,qh=arr(archive,"q")
            p,ph=arr(archive,"goal_pair_new")
            wdl=[fsum(v for i,row in enumerate(p) for j,v in enumerate(row) if (i>j,i==j,i<j)[k]) for k in range(3)]
            must(qh==d["q_sha256"] and ph==d["team_goals_sha256"] and all(near(x,y) for x,y in zip(wdl,d["wdl"],strict=True))
                 and near(fsum(map(fsum,q)),1.) and near(fsum(map(fsum,p)),1.),"actual shared team laws")
            st,_=arr(archive,"shot_total")
            gt,_=arr(archive,"goal_total_new")
            for side in (0,1):
                pref=f"side{side}_"
                s,_=arr(archive,pref+"shots")
                ti,_=arr(archive,pref+"time")
                an,_=arr(archive,pref+"anonymous")
                bu,_=arr(archive,pref+"budget")
                base,_=arr(archive,pref+"goals_0")
                for mi in range(4):
                    go,_=arr(archive,pref+f"goals_{mi}")
                    for j in range(n):
                        T=ti[j]+an[j]
                        must(all(0<=v<=3600 for v in T) and sum(T)==bu[j][0] and sum(v>0 for v in T)<=18 and
                             all(x or not t for x,t in zip(ti[j],s[j][:-4],strict=True)) and sum(s[j])==st[j][side] and
                             sum(go[j])==gt[j][side] and go[j][-4:]==base[j][-4:] and
                             all(0<=x<=y for x,y in zip(go[j],s[j],strict=True)),"joint physical constraints")
        totals+=n
    return totals


def stream_evidence(evidence,d):
    groups=defaultdict(dict)
    maxima=Counter()
    numeric=evidence.json("numerical_accuracy.json")
    for z in evidence.rows("numerical_stream_checks.csv.gz"):
        a=(int(z["game_id"]),z["algorithm"])
        key=(int(z["stream"]),int(z["block"]))
        entries=float(z["array_entries"])
        must(key not in groups[a] and entries.is_integer() and entries>0 and
             z["original_block"]==z["generated_block"],"paired streams")
        vals=[float(z[k]) for k in ("max_probability","max_moment","max_log","max_event","max_cdf")]
        must(max(vals)<=1e-9 and all(v>=0. for v in vals),"numerical difference")
        maxima.update(blocks=1)
        groups[a][key]=(int(z["seed"]),z["state_sha256"],z["roster_sha256"],z["residual_sha256"])
    for k in d["development"]+(d["confirmation"] if len(groups)>60 else []):
        a,b=groups[k,"REFERENCE"],groups[k,"OPTIMIZED"]
        must(a and a==b and set(a)==set(product((0,1),range(8))) and len({v[0] for v in a.values()})==16,
             "identical distinct block seeds and states")
    must(numeric["inherited_seed"]==20261207 and numeric["budget_per_stream"]==32768 and
         numeric["parent"]["status"]=="PASS" and numeric["different_outputs"]==numeric["physical_violations"]==0,"numerical policy")
    return maxima["blocks"]


def full_scenarios(evidence,d,confirmed):
    seen=set()
    stream=defaultdict(list)
    actual=0
    expected=set(d["development"]+(d["confirmation"] if confirmed else []))
    for z in evidence.rows("numerical_stream_checks.csv.gz"):
        g=int(z["game_id"])
        if z["algorithm"]=="OPTIMIZED" and g in expected:
            stream[g].append([int(z["stream"]),int(z["block"]),int(z["seed"]),z["state_sha256"],json.loads(z["roster_sha256"])])
    for z in evidence.rows("physical_panel_checks.csv"):
        g=int(z["game_id"])
        must(g in expected and g not in seen and z["input_sha256"]==d["input_digests"][str(g)] and
             int(z["scenario_count"])==65536 and int(z["clock_sides"])==131072 and int(z["goal_method_sides"])==524288 and
             int(z["physical_violations"])==0 and z["verified_blocks"]==digest(stream[g]) and z["fixed_rng_and_shared_states"]=="True",
             "full clocks and named allocations on the same registered scenarios")
        seen.add(g)
        actual+=int(z["scenario_count"])
    p=evidence.json("physical_panel_audit.json")
    must(seen==expected and p["summary_cases"]==len(expected) and p["scenarios"]==actual and p["physical_violations"]==0 and
         p["measured_separately_from_cold_benchmark"],"physical panel totals")
    return actual


def historical_interval(pair,plan,days):
    sums=defaultdict(lambda:defaultdict(list))
    for _,day,y,a,b in pair:
        sums[y][(date.fromisoformat(day)-date(y,9,1)).days//days].append((a,b))
    sampled=[]
    for y, part in sorted(sums.items()):
        x=plan[str(y)]
        ordered=sorted(part)
        must(x["blocks"]==ordered and len(x["indices"])==1000,"bootstrap schedule")
        cells=[(len(part[k]),fsum(a for a,_ in part[k]),fsum(a-b for a,b in part[k])) for k in ordered]
        sampled.append([tuple(fsum(cells[i][j] for i in row) for j in range(3)) for row in x["indices"]])
    total=[tuple(fsum(x[j] for x in runs) for j in range(3)) for runs in zip(*sampled,strict=True)]
    abs_= [v/n for n,_,v in total]
    rel_= [v/a for _,a,v in total]
    return sum(map(len,sums.values())),[qtile(abs_,p) for p in (.025,.975)],[qtile(rel_,p) for p in (.025,.975)]


def historical(evidence):
    lead="R9_original/"
    dist=evidence.json("evaluation_reproduction.json")
    must(evidence.sha("evidence/"+lead+"origin_manifest.json")==ORIGIN and dist["source_manifest_sha256"]==ORIGIN,"R9 source manifest")
    source=evidence.json(lead+"origin_manifest.json")["output_sha256"]
    for k,h in dist["preserved_members"].items():
        must(h==source["evidence/"+k]==evidence.sha("evidence/"+lead+k),"frozen original R9 artifact")
    mask={}
    for z in evidence.rows(lead+"evaluation_masks.csv.gz"):
        key=int(z["game_id"]),z["target"]
        must(key not in mask,"unique old mask")
        mask[key]=(z["original_mask"],len(json.loads(z["old_supported"])))
    must(len(mask)==55104,"old evaluation masks")
    series=defaultdict(dict)
    n=0
    for z in evidence.rows(lead+"match_losses.csv.gz"):
        n+=1
        game_id,target=int(z["game_id"]),z["target"]
        m,k=mask[game_id,target]
        actual=int(z["n"])
        must(z["mask"]==m and (actual==k or z["metric"]=="MAE_MODE" and 0<actual<k) and z["area"]==OLD,"old loss keys")
        if target=="PLAYER_GOALS" and z["metric"]=="CRPS" and z["method"] in (DRAW,PERSONAL) and int(z["season"]) in (2024,2025):
            must(z["method"] not in series[game_id] and z["status"]=="OK","unique R9 goal loss")
            series[game_id][z["method"]]=z
    coordinates=0
    paired=[]
    keys=[]
    for game_id, item in sorted(series.items()):
        a,b=item[DRAW],item[PERSONAL]
        must((a["n"],a["mask"],a["date"])==(b["n"],b["mask"],b["date"]),"paired R9 coordinates")
        y=int(a["season"])
        coordinates+=int(a["n"])
        paired.append((game_id,a["date"],y,float(a["loss"]),float(b["loss"])))
        keys.append([game_id,a["date"],y,a["mask"],int(a["n"])])
    m=len(paired)
    a,b=(fsum(q[k] for q in paired)/m for k in (3,4))
    primary_distribution=dist["primary"]
    must(n==409179 and (m,coordinates)==(primary_distribution["games"],primary_distribution["coordinates"])==(2622,114450)
         and digest(keys)==primary_distribution["pair_sha256"] and near(a,primary_distribution["draw"]) and near(b,primary_distribution["personal"])
         and near(a,.1125625514365778) and near(b,.11220566794221383),"R9 primary averages")
    plan=evidence.json(lead+"primary_bootstrap_schedule.json.gz")
    for length in (14,28):
        k=str(length)
        size,x,y=historical_interval(paired,plan[k],length)
        claim=primary_distribution["intervals"][k]
        must(size==claim["blocks"] and all(near(i,j) for i,j in zip(x+y,claim["gain"]+claim["relative_gain"],strict=True)),
             "historical blocks")
    matches=0
    seen=set()
    for row in evidence.rows("evaluation_comparison.csv.gz"):
        game_id,method=int(row["game_id"]),row["method"]
        old=series[game_id][method]
        must((game_id,method) not in seen and row["reference_loss"]==row["preserved_loss"]==old["loss"]
             and row["mask"]==old["mask"] and row["coordinates"]==old["n"] and row["status"]==old["status"],
             "unchanged R9 loss values")
        seen.add((game_id,method))
        matches+=1
    must(matches==5244 and all(sum(1 for _ in evidence.rows(lead+k))==n for k,n in
        (("scores.csv",1087),("paired_differences.csv",784),("confidence_intervals.csv",1528))),"R9 mirrored outputs")
    return primary_distribution


def verdict(evidence,expected,dev,result,d,override=None):
    claim=override or evidence.json("decision.json")
    policy=evidence.json("application_model_policy.json")
    must(claim["status"]==expected and near(claim["development_ratio"],dev) and
         claim["law_version"]==LAW and claim["policy"]==policy and
         policy["automatic_next_stage"] is policy["automatic_default_switch"] is False and
         policy["current_demonstration_default"]=="DIRECT_SG_ANCHOR" and policy["independent_evaluation"]=="NOT_EVALUATED",
         "evidence-derived outcome")
    if result:
        c=claim["confirmation"]
        for k in ("ratio","speedup","reference_median","optimized_median","p95_ratio","reduction"):
            must(near(c[k],result[k]),"speed summary")
        must(c["pairs_passing"]==result["pairs_passing"] and all(near(a,b) for a,b in
             zip(c["paired_ratios"],result["paired_ratios"],strict=True)),"all paired ratios")
    return claim


def _expect_denial(evidence, m, tests, label,name,doc,check):
    bad=evidence.replaced(name,doc,m)
    if m:
        new=json.loads(bad.body("manifest.json"))
        key="evidence/"+name
        must(new["output_sha256"][key]==bad.sha(key),"rebuilt envelope")
    try:
        check(bad)
    except (ValueError,KeyError):
        tests[label]=True
    else:
        raise ValueError("accepted tampered "+label)


def deliberate(evidence,m,d,expected,dev,result):
    tests={}
    a=evidence.json("authorization.json")
    a["tau"]=151
    _expect_denial(evidence, m, tests, "parameter","authorization.json",a,fixed)
    a=evidence.json("serving_examples/2024020001.json")
    a["scenarios"]=95
    _expect_denial(evidence, m, tests, "scenarios","serving_examples/2024020001.json",a,real)
    p=evidence.json("benchmark_protocol.json")
    p["payload"]["development"][0]+=1
    p["sha256"]=digest(p["payload"])
    _expect_denial(evidence, m, tests, "match_key","benchmark_protocol.json",p,fixed)
    rare=evidence.json("comparison_examples/rare_analytic.json")
    row=next(z for z in rare["states"] if 0<z["probability"]<1e-85)
    row["probability"]=0
    _expect_denial(evidence, m, tests, "rare_probability","comparison_examples/rare_analytic.json",rare,
         lambda v:fixed_enumeration(v.json("comparison_examples/rare_analytic.json")))
    claim=evidence.json("decision.json")
    wrong=dict(claim,status=NO_SPEED if expected!=NO_SPEED else CANDIDATE)
    _expect_denial(evidence, m, tests, "status","decision.json",wrong,lambda v:verdict(v,expected,dev,result,d))
    audit=evidence.json("evaluation_reproduction.json")
    audit["primary"]["coordinates"]-=1
    _expect_denial(evidence, m, tests, "loss_denominator","evaluation_reproduction.json",audit,historical)
    if result:
        changed=deepcopy(claim)
        changed["confirmation"]["reference_median"]*=1.1
        _expect_denial(evidence, m, tests, "elapsed","decision.json",changed,lambda v:verdict(v,expected,dev,result,d))
    return tests


def verify(evidence,m=None,tamper=False):
    p,d,bank_keys=fixed(evidence)
    cold,match,warm=read_measurements(evidence,d)
    expected,dev,result=compare_modes(evidence,d,cold,match)
    claim=verdict(evidence,expected,dev,result,d)
    rare=fixed_enumeration(evidence.json("comparison_examples/rare_analytic.json"))
    must(bool(rare),"rare positive example missing")
    for k in ("two_names","three_names","zero_totals","zero_selected","full_capacity","forced_coordinates","impossible","equal_odds"):
        fixed_enumeration(evidence.json("comparison_examples/"+k+".json"))
    witness={int(z["game_id"]):int(z["scenarios"]) for z in evidence.rows("scenario_invariants.csv")}
    cases=real(evidence,witness)
    histories=historical(evidence)
    stream_rows=stream_evidence(evidence,d)
    physical_count=full_scenarios(evidence,d,result is not None)
    applied=deliberate(evidence,m,d,expected,dev,result) if tamper else {}
    if m:
        x=json.loads(evidence.body("summary.json"))
        facts=evidence.json("test_results.json")
        acceptance=list(evidence.rows("acceptance_checks.csv",top=True))
        must(x["status"]==m["status"]==expected and x["calculation_key"]==m["calculation_key"] and
             x["benchmark_protocol_version"]==m["benchmark_protocol_version"]==p["sha256"] and x["law_version"]==m["law_version"]==LAW and
             x["technical_acceptance"]==claim["technical_acceptance"] and x["exit_code"]==0 and
             facts["required"]==30 and facts["passed"]+facts["not_applicable"]==30 and
             len(acceptance)==22 and {r["check_id"] for r in acceptance}=={f"AC{i:02d}" for i in range(1,23)},"final publication")
    return dict(status="PASS",research_status=expected,benchmark=result,dev_ratio=dev,scenario_examples=cases,stream_rows=stream_rows,
        historical=histories,archive_keys=len(bank_keys),cold_packages=len(cold),warm_p95=median(float(z["p95_match_seconds"]) for z in warm),
        physical_scenarios=physical_count,tamper=applied)


def main():
    parser=ArgumentParser(description="Reproduce the R10 verdict from portable evidence using the standard library.")
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("archive",nargs="?",type=Path)
    mode.add_argument("--evidence",type=Path)
    parser.add_argument("--tamper-tests",action="store_true")
    a=parser.parse_args()
    if a.evidence:
        proof=verify(Proof(path=a.evidence.parent),tamper=a.tamper_tests)
    else:
        with ZipFile(a.archive) as z:
            e=Proof(archive=z)
            proof=verify(e,manifest(e),a.tamper_tests)
    print(json.dumps(proof,ensure_ascii=False,sort_keys=True))


if __name__=="__main__":
    main()
