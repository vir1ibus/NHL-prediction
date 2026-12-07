from zipfile import ZipFile

from ice_engine.audit.checks import verify_bundle
from ice_engine.baselines.parent import confirmed
from ice_engine.core.files import read_json
from ice_engine.core.state import inside
from ice_engine.forecast.allocation import distribution as a
from ice_engine.forecast.allocation import distribution as alloc
from ice_engine.team.parent import check


def release(project):
    old = alloc.release(project)
    checked = old["protected"]
    confirmed(project, SPEC, SPEC_SHA, checked)
    root = inside(project, PARENT_ROOT)
    mpath = confirmed(project, root / "manifest.json", PARENT_MANIFEST, checked)
    zip_path = confirmed(project, root / "result_bundle.zip", PARENT_ZIP, checked)
    check(verify_bundle(zip_path) == 66, "T10R1_ACCEPTED_ALLOCATION_MEMBER_COUNT")
    with ZipFile(zip_path) as archive:
        check(archive.read("manifest.json") == mpath.read_bytes(), "T10R1_ALLOCATION_MANIFEST_MISMATCH")
    manifest = read_json(mpath)
    pinned = manifest["output_sha256"]
    wanted = ("summary.json", "role_forecast_manifest.json", "role_fit_manifest.json", "evidence/allocation.md",
              "evidence/partition_reuse.json", "evidence/portable_verification.json", "evidence/weight_selection.json")
    addresses = {name:confirmed(project, root / name, pinned[name], checked) for name in wanted}
    confirmed(project, addresses["evidence/allocation.md"], a.SPEC_SHA, checked)
    for name in ("law", "marginal", "goals", "serve"):
        code = f"engine/ice_engine/forecast/allocation/{name}.py"
        confirmed(project, code, manifest["code_files"][code], checked)
    summary = read_json(addresses["summary.json"])
    archive = read_json(addresses["role_forecast_manifest.json"])
    w = read_json(addresses["evidence/weight_selection.json"])
    portable = read_json(addresses["evidence/portable_verification.json"])
    grids = old["grids"]["months"]
    arc = old["archive"]
    check(summary["status"] == manifest["status"] == "ALLOCATION_READY_WITH_LIMITATIONS" and
          summary["run_id"] == manifest["run_id"] == PARENT and summary["parent_run_id"] == a.PARENT
          and summary["calculation_key"] == manifest["calculation_key"] == PARENT_KEY and summary["exit_code"] == 0
          and summary["H1"] == "NOT_EVALUATED" and summary["model_selection"] == "NOT_PERFORMED"
          and summary["computed_units"] == 0 and summary["reused_units"] == 126
          and summary["parent_grid_partitions_reused"] == 33 and summary["versions"] == manifest["versions"] == archive["inherited_versions"]
          and archive["archive_version"] == a.SOURCE_ARCHIVE and archive["observation_version"] == a.OBSERVATIONS
          and archive["unchanged_volume_grids"] == {m:v["sha256"] for m, v in grids.items()}
          and len(archive["games"]) == 5886 and all([r["date"], r["split"]] == arc.manifest["games"][k] for k, r in archive["games"].items())
          and portable["status"] == "PASS" and portable["comparisons"] == 662 and portable["match_losses"] == 8377758
          and w["concentration"] == 150 and w["tied"] == w["gamma"] == 1. and w["lambda_geo"] == VOLUME
          and w["count_gamma_nll"] == .75 and w["count_gamma_crps"] == .45
          and all(tuple(summary["coverage"][role][k] for k in MASKS) == n for role, n in COUNTS.items()),
          "T10R1_ACCEPTED_ALLOCATION_CONTEXT_CHANGED")
    rec = read_json(addresses["evidence/partition_reuse.json"])
    eval_months = {x["descriptor"]["month"]:x for x in rec if x["descriptor"]["kind"] == "role_evaluation"}
    check(len(rec) == 126 and len(eval_months) == 33 and all(
          x["descriptor"]["split"] == arc.manifest["months"][m]["split"] for m, x in eval_months.items()),
          "T10R1_PARENT_EVALUATION_PARTITIONS_CHANGED")
    record = dict(status="ACCEPTED_WITH_LIMITATIONS", decision_document=SPEC + " §1", accepted_run_id=PARENT,
                  zip_sha256=PARENT_ZIP, manifest_sha256=PARENT_MANIFEST, calculation_key=PARENT_KEY,
                  original_technical_status=summary["status"], members_verified=66, observations=a.OBSERVATIONS,
                  archive=a.SOURCE_ARCHIVE, versions=summary["versions"], evaluation_portable=portable,
                  volume_decision=old["record"], accepted_role_weights=w, measurement_counts=summary["coverage"])
    return old | dict(stage10=root, stage10_zip=zip_path, evaluation=eval_months, role_manifest=archive,
                      role_manifest_path=addresses["role_forecast_manifest.json"], record=record, parent_summary=summary)


STAGE, VERSION = "feasible", "1.0"
SERIES, PROTOCOL = a.SERIES, a.PROTOCOL
SPEC = f"specs/{SERIES}/{STAGE}.md"
SPEC_SHA = "218dd95fcdda5c4a3d75144ec14d6844483c078863e93d53b2f08b0a0178fada"
PARENT = "2026-11-28_ca793b0be2ce4ac9bdbc36fce0b3bf69"
PARENT_ROOT = f"models/training/allocation/{PARENT}"
PARENT_ZIP = "697d5863d44d1f2766490515fc9f85cab1e2a49254cc14e20472bed55248c303"
PARENT_MANIFEST = "967691d613b8e69dfbabe64160760771ca5e448e2084a9fc91d5722538e1c539"
PARENT_KEY = "2a830e501cf9f64d08dfab695b2dbf89717cb2bae39bc3bd0a78b390b2b982b2"
SOG, G, SG, FULL = a.SOG, a.G, a.SG, a.FULL
COUNTS, MASKS = a.COUNTS, a.MASKS
OBSERVATIONS = a.OBSERVATIONS
VOLUME, SEED = a.VOLUME, a.SEED
TIME_TARGET = "PLAYER_POSITIVE_REG_SECONDS"
