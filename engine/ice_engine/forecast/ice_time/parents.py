from contextlib import closing
from json import loads
from zipfile import ZipFile

from ice_engine.baselines import parent as selection
from ice_engine.baselines.parent import confirmed
from ice_engine.core.artifacts import artifact_store
from ice_engine.core.files import file_hash, read_json
from ice_engine.core.state import TABLES, inside
from ice_engine.forecast.counts import adaptive as before
from ice_engine.forecast.ice_time import contract as c
from ice_engine.recovery.raw import immutable_snapshot
from ice_engine.recovery.store import reader
from ice_engine.team.parent import check


def allowed_month(m):
    return len(m)==7 and "2008-09"<=m<="2024-07"


def actual_rate_inputs(project,rate,pi,protected):
    roots = {}
    with artifact_store(project,namespace=f"{TABLES}/individual") as idx:
        rows=idx.db.execute("SELECT path,sha256 FROM committed WHERE artifact_id LIKE 'joint_input-%'").fetchall()
        for rel,sha in rows:
            p=inside(project,f"{idx.namespace}/{rel}")
            if not p.is_file():
                continue
            with closing(reader(p)) as db:

                d=loads(db.execute("SELECT document FROM partition_meta").fetchone()[0])
            m=d["descriptor"]["month"]
            if not allowed_month(m):
                continue
            spec=d["summary"]["days"]
            if (spec.get("rate_obs",{})==rate.get(m,{}).get("descriptor",{}).get("train",{})
                    and spec.get("pi_obs",{})==pi.get(m,{}).get("descriptor",{}).get("train",{})):
                if m not in roots:
                    roots[m]=dict(file=confirmed(project,p,sha,protected),sha256=sha)
    check(set(rate)|set(pi)<=set(roots),"T11R1_SAVED_INDIVIDUAL_TRAINING_INPUT_MISSING")
    return roots


def release(project, *, catalogs=True):
    p=before.release(project)
    protected=p["protected"]
    confirmed(project,c.SPEC,c.SPEC_SHA,protected)
    confirmed(project,c.REVIEW,c.REVIEW_SHA,protected)
    confirmed(project,"specs/vkr_recon_v1/adaptive.md","5b6473779972f236fb19fa8e8045f3d8459265727b5a3e27141cb4546023fa88",protected)
    parked=inside(project,f"models/training/adaptive/{c.DEFERRED}")
    m=confirmed(project,parked/"manifest.json",c.DEFERRED_MANIFEST,protected)
    z=confirmed(project,parked/"result_bundle.zip",c.DEFERRED_ZIP,protected)
    with ZipFile(z) as archive:
        check(archive.read("manifest.json")==m.read_bytes(),"T11R1_SEPARATE_ADAPTIVE_RELEASE_CHANGED")
    info=dict(parent=p["record"],review_sha256=c.REVIEW_SHA,deferred=dict(run_id=c.DEFERRED,
              archive_sha256=c.DEFERRED_ZIP,manifest_sha256=c.DEFERRED_MANIFEST,used_for_experiment=False))
    p["input_record"]=info
    if not catalogs:
        return p
    normalized=inside(project,c.NORMAL)
    protected[c.NORMAL]=immutable_snapshot(normalized)
    p["normal"]=normalized
    p["normal_sha256"]=file_hash(normalized)
    paths={}
    for prefix,name,wanted in ((selection.PARENT_PATH,"recovery_manifest.json",("facts","evaluation")),
            (c.RATE_RUN,"rate_fit_manifest.json",("rate_fit",)),(c.RATE_RUN,"conversion_fit_manifest.json",("conversion_fit",))):
        directory=inside(project,prefix)
        published=read_json(directory/"manifest.json")
        rel="evidence/"+name
        entry=confirmed(project,directory/rel,published["output_sha256"][rel],protected)
        report=read_json(entry)
        for kind in wanted:
            paths[kind]={d["descriptor"]["month"]:d for d in report["partitions"]
                          if d["descriptor"]["kind"]==kind and allowed_month(d["descriptor"]["month"])}
    check(set(p["archive"].manifest["months"])<=set(paths["facts"]),"T11R1_R2_MONTHS_CHANGED")
    p.update(paths)
    p["historical_individual"]=actual_rate_inputs(project,paths["rate_fit"],paths["conversion_fit"],protected)
    return p
