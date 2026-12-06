from zipfile import ZipFile
from ice_engine.audit.checks import verify_bundle
from ice_engine.baselines import parent as r2
from ice_engine.baselines.parent import confirmed
from ice_engine.core.files import file_hash, read_json
from ice_engine.core.state import inside, read_state
from ice_engine.forecast.ice_time import contract as repair_contract
from ice_engine.forecast.counts import shape as shape
from ice_engine.forecast.counts import shape as preceding
from ice_engine.team.parent import check
from ice_engine.forecast.history import contract as c


def pinned(project, relative, protected, expected=None):
    loc = inside(project, relative)
    return confirmed(project, loc, expected or file_hash(loc), protected)


def parent_acceptance(project, protected):
    folder = inside(project, c.PARENT_ROOT)
    bundle = pinned(project, folder / "result_bundle.zip", protected, c.PARENT_ZIP)
    manifest_path = pinned(project, folder / "manifest.json", protected, c.PARENT_MANIFEST)
    check(bundle.stat().st_size == c.PARENT_SIZE and verify_bundle(bundle) == 54, "FORECAST_PARENT_ZIP_CHANGED")
    with ZipFile(bundle) as f:
        check(f.read("manifest.json") == manifest_path.read_bytes(), "FORECAST_WRONG_PARENT_MANIFEST")
    manifest = read_json(manifest_path)
    fields = ("summary.json", "evidence/shot_counts.md", "evidence/match_losses.csv.gz", "evidence/time_support.csv",
              "evidence/scores.csv", "evidence/shape_forecast_manifest.json", "evidence/evaluation_coverage.csv",
              "evidence/positive_time_strata.csv", "evidence/freeze_candidate.json", "evidence/guard_intervals.json",
              "evidence/weight_selection.json", "evidence/numerical_freeze.json", "evidence/bootstrap_contract.json",
              "evidence/generation_benchmark.csv", "evidence/mode_diagnostics.csv", "evidence/mode_calibration.csv",
              "evidence/pair_comparisons.csv", "evidence/reuse_and_resume.json", "evidence/portable_verification.json")
    files = {name: pinned(project, folder / name, protected, manifest["output_sha256"][name]) for name in fields}
    summary = read_json(files["summary.json"])
    frozen = read_json(files["evidence/weight_selection.json"])
    check(summary["run_id"] == c.PARENT and summary["calculation_key"] == c.PARENT_KEY
          and summary["status"] == "SHAPE_RESEARCH_ONLY" and summary["forecast_version"] == c.PARENT_FORECAST
          and summary["protocol_id"] == "vkr_recon_v1.protocol.1.3" and summary["parent_versions"] == shape.VERSIONS
          and file_hash(files["evidence/shot_counts.md"]) == shape.SPEC_SHA
          and frozen["choice"]["nu"] == 1.2 and frozen["choice"]["gamma"] == .70
          and (summary["computed_units"], summary["reused_units"], summary["source_fit_calls"]) == (0, 542, 0),
          "FORECAST_PARENT_RELEASE_CONTRACT_CHANGED")
    record = dict(stage_id="shot_counts", run_id=c.PARENT, status="ACCEPTED_WITH_EVALUATION_REPAIR",
                  quality_status=summary["status"], calculation_key=c.PARENT_KEY, forecast=c.PARENT_FORECAST,
                  archive_sha256=c.PARENT_ZIP, manifest_sha256=c.PARENT_MANIFEST, spec_sha256=shape.SPEC_SHA,
                  parent_archive_sha256=shape.PARENT_SHA, parent_manifest_sha256=shape.PARENT_MANIFEST,
                  files_verified=54, issue="V2 time aggregation excluded games with missing metric keys",
                  preserve_existing_forecasts_and_status=True,
                  history=read_json(files["evidence/reuse_and_resume.json"]), versions=shape.VERSIONS)
    return record, {n.removeprefix("evidence/"): p for n, p in files.items()}


def release(project):
    protected = {}
    record, files = parent_acceptance(project, protected)
    older = preceding.release(project)
    protected.update(older["protected"])
    spec = pinned(project, c.SPEC, protected, c.SPEC_SHA)
    review = pinned(project, c.REVIEW, protected, c.REVIEW_SHA)
    # Определяем исходные данные по содержимому файла
    documents = {}
    for path in sorted(inside(project, "spec").glob("*.md")):
        checksum = file_hash(inside(project, path))
        if checksum in c.STUDY_DOCUMENTS:
            documents[checksum] = path.relative_to(project).as_posix()
    check(documents.keys() == c.STUDY_DOCUMENTS, "FORECAST_STUDY_DOCUMENTS_CHANGED")
    study = {name: pinned(project, name, protected, checksum) for checksum, name in documents.items()}
    study.update({n: pinned(project, n, protected) for n in (
        "PROJECT.md", f"research/{c.SERIES}/protocol/research_contract.md", f"research/{c.SERIES}/protocol/decisions.md",
        f"specs/{c.SERIES}/allocation.md", f"specs/{c.SERIES}/ice_time.md",
    )})
    r2_root = inside(project, r2.PARENT_PATH)
    r2_p = pinned(project, r2_root / "manifest.json", protected, r2.PARENT_MANIFEST)
    rm = read_json(r2_p)
    names = ("evidence/split_manifest.json", "evidence/match_selection.csv.gz", "evidence/recovery_manifest.json")
    evidence = {name.split("/")[-1]: pinned(project, r2_root / name, protected, rm["output_sha256"][name]) for name in names}
    split = read_json(evidence["split_manifest.json"])
    check(split["split_id"] == c.SPLIT_ID and split["counts"] == c.POPULATION, "FORECAST_R2_SPLIT_CHANGED")
    historical_status = []
    state = read_state(project)
    for name, older_record in state["acceptance_records"].items():
        if name in ("shot_counts", "forecast"):
            continue
        loc = pinned(project, older_record, protected)
        doc = read_json(loc)
        id_ = doc.get("accepted_run_id") or doc.get("run_id")
        if not id_:
            continue
        prior = inside(project, f"models/training/{name}/{id_}")
        m = read_json(prior / "manifest.json")
        summary = pinned(project, prior / "summary.json", protected, m["output_sha256"]["summary.json"])
        historical_status.append(dict(stage=name, run_id=id_, prior_status=read_json(summary)["status"],
                                      review_status=doc.get("status"), source=summary.relative_to(project).as_posix()))
    for stage, id_ in (("adaptive", repair_contract.DEFERRED), ("shot_counts", c.PARENT)):
        loc = inside(project, f"models/training/{stage}/{id_}/summary.json")
        s = read_json(loc)
        historical_status.append(dict(stage=stage, run_id=id_, prior_status=s["status"],
                                      quality_status=s.get("quality_status"),
                                      source=loc.relative_to(project).as_posix()))
    return dict(record=record, files=files, older=older, protected=protected, review=review, spec=spec,
                calendar=evidence, state=state, historical_status=historical_status, study=study)
