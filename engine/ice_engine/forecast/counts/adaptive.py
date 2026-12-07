from zipfile import ZipFile

from ice_engine.audit.checks import verify_bundle
from ice_engine.baselines.parent import confirmed
from ice_engine.core.files import digest, read_json
from ice_engine.core.state import inside
from ice_engine.forecast.allocation import lineup as before
from ice_engine.forecast.allocation import lineup as previous
from ice_engine.forecast.allocation import lineup as prior
from ice_engine.source_archive import contract as source
from ice_engine.team.parent import check


def first_attempt(project, accepted, protected):
    folder = inside(project, f"models/training/feasible/{PARENT_FAILURE}")
    names = ("summary.json","run.log","evidence/traceback.txt","evidence/partition_reuse.json")
    if not (folder/"manifest.json").is_file() or not all((folder/n).is_file() for n in names):
        return dict(status="LOCAL_JOURNAL_UNAVAILABLE",run_id=PARENT_FAILURE)
    manifest = read_json(folder/"manifest.json")
    files = {n:confirmed(project,folder/n,manifest["output_sha256"][n],protected) for n in names}
    s = read_json(files["summary.json"])
    trace = files["evidence/traceback.txt"].read_text(encoding="utf-8")
    errors = [x for x in s["errors"] if "not JSON compliant: nan" in x]
    check(s["status"]=="BLOCKED_INPUT" and len(errors)==1 and "scenario_bank.py" in trace
          and 'packed(out, "feasible_scenarios"' in trace,"T11_UNEXPLAINED_PARENT_FAILURE")
    fresh = read_json(files["evidence/partition_reuse.json"])
    latest = {r["descriptor"]["artifact_id"]:r for r in accepted}
    kinds = {}
    for r in fresh:
        p = latest[r["descriptor"]["artifact_id"]]
        check(p["sha256"]==r["sha256"] and p["file"]==r["file"]
              and p["producer_run_id"]==PARENT_FAILURE,"T11_INTERRUPTED_PARENT_CALCULATION_CHANGED")
        k = r["descriptor"]["kind"]
        kinds[k] = kinds.get(k,0)+1
    check(kinds=={"feasible_calibration":1,"feasible_count":33,"feasible_oof_fit":26},"T11_FIRST_RECEIPTS_CHANGED")
    return dict(status="VERIFIED_LOCAL_JOURNAL",run_id=PARENT_FAILURE,cause=errors[0],
                detail="The mean zero-time fraction of a side with an empty named pool was NaN in the scenario summary. "
                       "The accepted scenario bank encodes that missing fraction as null.",
                message_hash=digest(trace),log_sha256=manifest["output_sha256"]["run.log"],
                preserved_partitions=kinds,preserved_receipt_hash=digest([r["sha256"] for r in fresh]),
                next_calculated=66,repeat_calculated=0)


def release(project):
    old = previous.release(project)
    protected = old["protected"]
    confirmed(project,SPEC,SPEC_SHA,protected)
    base = inside(project,PARENT_ROOT)
    manifest = confirmed(project,base/"manifest.json",PARENT_MANIFEST,protected)
    archive = confirmed(project,base/"result_bundle.zip",PARENT_ZIP,protected)
    check(verify_bundle(archive)==62,"T11_PARENT_ZIP_ENTRIES_CHANGED")
    with ZipFile(archive) as package:
        check(package.read("manifest.json")==manifest.read_bytes(),"T11_PARENT_MANIFEST_CHANGED")
    m = read_json(manifest)
    pinned = m["output_sha256"]
    names = ("summary.json","feasible_forecast_manifest.json","evidence/feasible.md",
             "evidence/partition_reuse.json","evidence/portable_verification.json","evidence/guard_intervals.json",
             "evidence/scores.csv","evidence/evaluation_keys.csv","evidence/feasibility_pilot.json")
    paths = {n:confirmed(project,base/n,pinned[n],protected) for n in names}
    confirmed(project,paths["evidence/feasible.md"],before.SPEC_SHA,protected)
    summary,forecast_manifest = (read_json(paths[n]) for n in names[:2])
    verification = read_json(paths["evidence/portable_verification.json"])
    ar = old["archive"]
    check(summary["status"]==m["status"]=="NO_PRACTICAL_GAIN" and summary["run_id"]==m["run_id"]==PARENT
          and m["calculation_key"]==summary["calculation_key"]==PARENT_KEY and summary["exit_code"]==0
          and summary["H1"]=="NOT_EVALUATED" and summary["model_selection"]=="NOT_PERFORMED"
          and all(summary[k]==0 for k in ("computed_units","source_fit_calls","parent_objects_changed","original_volume_grids_rebuilt"))
          and summary["reused_units"]==126 and summary["versions"]==m["versions"]==ar.manifest["versions"]==forecast_manifest["inherited_versions"]
          and forecast_manifest["archive_version"]==ar.manifest["archive_version"] and forecast_manifest["observation_version"]==OBSERVATIONS
          and forecast_manifest["unchanged_volume_grids"]=={month:v["sha256"] for month,v in old["grids"]["months"].items()}
          and len(forecast_manifest["games"])==5886 and all([x["date"],x["split"]]==ar.manifest["games"][g] for g,x in forecast_manifest["games"].items())
          and all(tuple(summary["coverage"][k][i] for i in MASKS)==v for k,v in COUNTS.items())
          and verification["status"]=="PASS" and (verification["comparisons"],verification["panel_rows"],verification["match_losses"])==(1162,29430,10546317),
          "T11_ACCEPTED_PARENT_CONTRACT_CHANGED")
    receipts = read_json(paths["evidence/partition_reuse.json"])
    ev = {q["descriptor"]["month"]:q for q in receipts if q["descriptor"]["kind"]=="feasible_evaluation"}
    check(len(receipts)==126 and set(ev)==set(ar.manifest["months"]) and all(
          q["descriptor"]["split"]==ar.manifest["months"][month]["split"] for month,q in ev.items()),
          "T11_PARENT_PARTITIONS_CHANGED")
    for q in receipts:
        confirmed(project,q["file"],q["sha256"],protected)
    record = dict(status="TECHNICALLY_ACCEPTED",original_result=summary["status"],decision_document=SPEC+" §1",
                  accepted_run_id=PARENT,bundle_sha256=PARENT_ZIP,manifest_sha256=PARENT_MANIFEST,
                  calculation_key=PARENT_KEY,files_verified=62,versions=summary["versions"],coverage=summary["coverage"],
                  portable=verification,earlier_release=old["record"],first_attempt=first_attempt(project,receipts,protected),
                  diagnostics=summary["practical_decisions"],H1=summary["H1"],model_selection=summary["model_selection"],
                  archive_version=forecast_manifest["archive_version"],observation_version=forecast_manifest["observation_version"],
                  p0=source.P0,pT=source.MIX)
    return old | dict(stage10r1=base,accepted_paths=paths,accepted_manifest=m,accepted_summary=summary,old_scores=ev,
                      accepted_release=forecast_manifest,record=record)


STAGE, VERSION = "adaptive", "1.0"
SERIES, PROTOCOL = prior.SERIES, prior.PROTOCOL
SPEC = f"specs/{SERIES}/{STAGE}.md"
SPEC_SHA = "5b6473779972f236fb19fa8e8045f3d8459265727b5a3e27141cb4546023fa88"
PARENT = "2026-11-28_7c7a9c2707e0412aa09518c5a07b3b36"
PARENT_ROOT = f"models/training/feasible/{PARENT}"
PARENT_ZIP = "3a0298160798209126ba559480fbbb92958c71a18f9e2a03dd7b1126d3cb06e5"
PARENT_MANIFEST = "5c3f5854f8d24c315470576e448544d34d5f350ea31a1ec9aeddc7650de3137d"
PARENT_KEY = "6ac16c7b22d6ad4900716ee1e3754d979be47436eaa8bafb5bac0246ab8714e9"
PARENT_FAILURE = "2026-11-28_e38da8afe4a340e888fcd77b00fe40df"
SOG, G, SG, FULL, TIME = prior.SOG, prior.G, prior.SG, prior.FULL, prior.TIME_TARGET
COUNTS, MASKS = prior.COUNTS, prior.MASKS
OBSERVATIONS, VOLUME, SEED = prior.OBSERVATIONS, prior.VOLUME, prior.SEED
