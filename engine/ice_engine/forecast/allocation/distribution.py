from zipfile import ZipFile

from ice_engine.audit.checks import verify_bundle
from ice_engine.baselines.parent import confirmed
from ice_engine.core.files import digest, read_json
from ice_engine.core.state import inside
from ice_engine.forecast.counts import volume as vol
from ice_engine.forecast.counts import volume as volume
from ice_engine.source_archive import contract as src
from ice_engine.team.parent import check, receipt_map


def release(project):
    source_path, arc, accepted8, protected = volume.release(project)
    confirmed(project, SPEC, SPEC_SHA, protected)
    folder = inside(project, PARENT_ROOT)
    package = confirmed(project, folder / "result_bundle.zip", ZIP_SHA, protected)
    prior = confirmed(project, folder / "manifest.json", MANIFEST_SHA, protected)
    check(verify_bundle(package) == 55, "T10_VOLUME_BUNDLE_FILE_COUNT")
    with ZipFile(package) as z:
        check(z.read("manifest.json") == prior.read_bytes(), "T10_VOLUME_BUNDLE_MANIFEST")
    manifest = read_json(prior)
    names = ("summary.json", "volume_grid_manifest.json", "volume_forecast_manifest.json",
             "evidence/partition_reuse.json", "evidence/weight_selection.json", "evidence/volume.md",
             "evidence/volume_weight_fit.csv", "evidence/portable_verification.json")
    paths = {n:confirmed(project, folder / n, manifest["output_sha256"][n], protected) for n in names}
    confirmed(project, folder / "evidence/volume.md", vol.SPEC_SHA, protected)
    summary = read_json(paths["summary.json"])
    forecast_manifest = read_json(paths["volume_forecast_manifest.json"])
    grid_manifest = read_json(paths["volume_grid_manifest.json"])
    check(summary["run_id"] == manifest["run_id"] == PARENT and summary["status"] == manifest["status"] == volume_status()
          and summary["calculation_key"] == manifest["calculation_key"] == PARENT_KEY and summary["exit_code"] == 0
          and summary["archive_version"] == SOURCE_ARCHIVE and forecast_manifest["archive_version"] == SOURCE_ARCHIVE
          and forecast_manifest["observation_version"] == OBSERVATIONS and grid_manifest["source_archive_version"] == SOURCE_ARCHIVE
          and forecast_manifest["versions"] == summary["versions"] == arc.manifest["versions"] and not grid_manifest["weights_stored"]
          and len(grid_manifest["months"]) == len(forecast_manifest["month_scores"]) == 33 and len(forecast_manifest["games"]) == 5886
          and summary["reused_units"] == 125 and summary["computed_units"] == 0
          and all([r["date"], r["split"]] == arc.manifest["games"][j] for j, r in forecast_manifest["games"].items())
          and read_json(paths["evidence/weight_selection.json"])["weights"][SOG] == dict(geo=.85, mix=.85),
          "T10_ACCEPTED_VOLUME_SCOPE_OR_VERSION_CHANGED")
    r8 = source_path.parent
    rest = read_json(r8 / "manifest.json")["output_sha256"]
    refs = [r for r in read_json(confirmed(project, r8 / "evidence/partition_reuse.json",
            rest["evidence/partition_reuse.json"], protected)) if r["descriptor"]["kind"] == "archive_review"]
    review = {x["descriptor"]["month"]:x for x in refs}
    check(len(review) == 33 and all(x["descriptor"]["split"] == arc.manifest["months"][m]["split"]
                                   for m, x in review.items()), "T10_ARCHIVE_REVIEW_ADDRESSES_CHANGED")
    r2 = inside(project, f"models/training/individual_flex/{R2_RUN}")
    rr = read_json(confirmed(project, r2 / "manifest.json", R2_MANIFEST, protected))["output_sha256"]
    support = confirmed(project, r2 / "evidence/support_transition.csv.gz",
                        rr["evidence/support_transition.csv.gz"], protected)
    pilot = confirmed(project, r2 / "evidence/numerical_checks.csv", rr["evidence/numerical_checks.csv"], protected)
    record = dict(status="ACCEPTED_NUMERICS_REPAIR_REQUIRED", decision_source=SPEC + " §§1–2",
                  accepted_run_id=PARENT, bundle_sha256=ZIP_SHA, manifest_sha256=MANIFEST_SHA,
                  calculation_key=PARENT_KEY, parent_zip_status=summary["status"], source_archive=accepted8,
                  source_versions=arc.manifest["versions"], arithmetic_weight=.85, volume_geometric_weight=VOLUME,
                  producer_receipts_sha256=digest(receipt_map(read_json(paths["evidence/partition_reuse.json"]))),
                  repair_gate="Mandatory before dependent allocation work. Source ZIP kept byte-for-byte.")
    return dict(source_path=source_path, archive=arc, parent=folder, package=package, protected=protected,
                record=record, grids=grid_manifest, forecasts=forecast_manifest, review=review, support=support, pilot=pilot)


def volume_status():
    return "VOLUME_RECON_READY_WITH_LIMITATIONS"


STAGE = "allocation"
SERIES, PROTOCOL = vol.SERIES, vol.PROTOCOL
SPEC = f"specs/{SERIES}/{STAGE}.md"
SPEC_SHA = "6c95ea4a8691533f751e7fb76fa00f86ac7dbb282938d23ea45fe0aa839ea2bb"
PARENT = "2026-11-28_3b0aa2133a7546db9448693adf01ef8c"
PARENT_ROOT = f"models/training/volume/{PARENT}"
ZIP_SHA = "bd7ce1a5bcae1d5269c17ecb74fe6c487fd820213b72ff3509ff066d4b3b515c"
MANIFEST_SHA = "4503f0c7256185c38b19bedaed409082188975f2a336c1ff202f6e098aa36fe0"
PARENT_KEY = "f4393a5c5ba260fd3f69b0627d685d9fd5491481a1afd447a6a1407c549cb808"
SOURCE_ARCHIVE, OBSERVATIONS = vol.ARCHIVE_VERSION, vol.OBSERVATION_VERSION
OOF, DEV, INITIAL = src.OOF, src.DEV, src.INITIAL
SOG, G, SG, FULL = src.SOG, src.GOALS, src.JOINT, src.FULL
MASKS = vol.MASKS + ("positive_time",)
COUNTS = {OOF: (*vol.COUNTS[OOF], 3536), DEV: (*vol.COUNTS[DEV], 1040)}
R2_RUN = "2026-11-28_547122d3e3ce4eee89867ac679c0cf57"
R2_MANIFEST = "80be2dbc44e49ccd84436ea5b6de279c9116a3ae1e096582466693555b12a439"
VOLUME = .85
RATE_WINDOW, PRIOR_SECONDS = 20, 7200
TIE, SEED = 1e-8, vol.SEED
