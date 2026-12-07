from bisect import bisect_right
from contextlib import ExitStack, closing
from functools import lru_cache, partial
from hashlib import sha256
from io import BufferedReader, RawIOBase
from zipfile import ZipFile

from ice_engine.baselines.parent import confirmed
from ice_engine.core.files import read_json
from ice_engine.core.state import inside
from ice_engine.forecast.ice_time import parents as clocks
from ice_engine.forecast.ice_time.calibration import sealed_fit
from ice_engine.individual.storage import read_game
from ice_engine.recovery.raw import immutable_snapshot
from ice_engine.recovery.store import reader
from ice_engine.source_archive import api
from ice_engine.team.parent import check


@lru_cache(maxsize=2)
def archive(project, archive_file):
    return archive_at(project, archive_file)


def fit_issue(files, day, gid, db=None):
    if db is None:
        with closing(reader(files["training"])) as opened:
            issued = read_game(opened, "issued", gid)
    else:
        issued = read_game(db, "issued", gid)
    fitted = sealed_fit(files["training"], day[:7])
    check(issued["date"] == day and issued["before"] < day and issued["cutoff"] == fitted["cutoff"] <= day
          and issued["bank_sha256"] == fitted["bank_sha256"], "SHOT_COUNTS_PREGAME_CUTOFF_OR_BANK_CHANGED")
    return issued, fitted


class Volumes(RawIOBase):
    def __init__(self, files, ends):
        self.files, self.ends, self.position = files, ends, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        origin = (0, self.position, self.ends[-1])[whence]
        if origin + offset < 0:
            raise OSError("Negative offset in split ZIP")
        self.position = origin + offset
        return self.position

    def readinto(self, b):
        length = 0
        while length < len(b) and self.position < self.ends[-1]:
            j = bisect_right(self.ends, self.position)
            n = min(len(b) - length, self.ends[j] - self.position)
            f = self.files[j]
            f.seek(self.position - (self.ends[j - 1] if j else 0))
            read = f.readinto(b[length:length + n])
            if not read:
                raise OSError("Truncated volume in parent ZIP")
            self.position += read
            length += read
        return length


def stream_hash(stream):
    h = sha256()
    while block := stream.read(2**20):
        h.update(block)
    return h.hexdigest()


def _confirmed_evidence(project, folder, expected_members, protected, name):
    return confirmed(project, folder / name, expected_members[name], protected)


def planner_release(project, protected):
    folder = inside(project, PARENT_ROOT)
    manifest_file = confirmed(project, folder / "manifest.json", PARENT_MANIFEST, protected)
    confirmed(project, SPEC, SPEC_SHA, protected)
    manifest = read_json(manifest_file)
    ends, paths = [], []
    expected_members = manifest["output_sha256"]
    ends_at = 0
    with ExitStack() as stack:
        for i in range(1, 6):
            p = inside(project, folder / f"{PARENT}.zip.{i:03d}")
            snap = immutable_snapshot(p)
            protected[p.relative_to(project).as_posix()] = snap
            ends_at += p.stat().st_size
            ends.append(ends_at)
            paths.append(stack.enter_context(p.open("rb", buffering=0)))
        with BufferedReader(Volumes(paths, ends), 2**20) as stream:
            check(ends_at == PARENT_BYTES and stream_hash(stream) == PARENT_SHA, "SHOT_COUNTS_PARENT_SPLIT_ZIP_CHANGED")
            with ZipFile(stream) as z:
                names = [i.filename for i in z.infolist() if not i.is_dir()]
                check(len(names) == 87 and set(names) == set(expected_members) | {"manifest.json"}
                      and z.read("manifest.json") == manifest_file.read_bytes(), "SHOT_COUNTS_PARENT_MANIFEST_CHANGED")
                for key, value in expected_members.items():
                    with z.open(key) as data:
                        check(stream_hash(data) == value, f"SHOT_COUNTS_PARENT_ZIP_MEMBER_CHANGED {key}")
    check(manifest["calculation_key"] == PARENT_KEY and manifest["protocol_id"] == "vkr_recon_v1.protocol.1.2"
          and manifest["spec_sha256"] == PARENT_SPEC, "SHOT_COUNTS_WRONG_PARENT_RELEASE")

    evidence = partial(_confirmed_evidence, project, folder, expected_members, protected)

    summary = read_json(evidence("summary.json"))
    check(all(summary[k] == v for k, v in VERSIONS.items()) and summary["status"] == "COVERAGE_REPAIRED"
          and summary["quality_status"] == "QUALITY_RESEARCH_ONLY" and summary["H1"] == "NOT_EVALUATED"
          and summary["model_selection"] == "NOT_PERFORMED", "SHOT_COUNTS_WRONG_RELEASE_OR_V2_VERSION")
    refs = read_json(evidence("evidence/source_forecast_manifest.json"))
    check((refs["observation_version"], refs["training_version"], refs["features"], refs["source_version"]) ==
          tuple(VERSIONS.values()), "SHOT_COUNTS_WRONG_SOURCE_OBJECT_VERSIONS")
    record = dict(stage_id="ice_time", run_id=PARENT, archive_sha256=PARENT_SHA, bytes=ends_at,
                  manifest_sha256=PARENT_MANIFEST, spec_sha256=PARENT_SPEC, calculation_key=PARENT_KEY,
                  protocol_id=summary["protocol_id"], versions=VERSIONS, verified_members=len(expected_members),
                  status=summary["status"], quality_status=summary["quality_status"],
                  independent_H1="NOT_EVALUATED", model_selection="NOT_PERFORMED",
                  limitations=["AC03", "AC10", "AC18", "AC21"], sizes=[ends[0]] +
                  [b - a for a, b in zip(ends[:-1], ends[1:], strict=True)],
                  prior_empty_pool=dict(run=FAILED, game_id=2021020002, date="2021-10-12",
                                        error="cannot reshape array of size 0 into shape (0)"))
    return record, refs, evidence


def release(project, *, local=True):
    protected = {}
    record, refs, evidence = planner_release(project, protected)
    if not local:
        return record
    check(read_json(inside(project, DECISION)) == record, "SHOT_COUNTS_PARENT_ACCEPTANCE_CHANGED")
    earlier = clocks.release(project, catalogs=False)
    protected.update(earlier["protected"])
    receipts = read_json(evidence("evidence/partition_reuse.json"))
    check(len(receipts) == 379 and all(row["status"] == "REUSED" for row in receipts), "SHOT_COUNTS_INHERITED_PARTITIONS_CHANGED")
    for receipt in receipts:
        confirmed(project, receipt["file"], receipt["sha256"], protected)
    keys = {row["file"]: row["sha256"] for row in receipts}
    for row in (refs["training"], *refs["evaluation"].values()):
        check(keys.get(row["file"]) == row["sha256"], "SHOT_COUNTS_LOCAL_RECEIPT_MISMATCH")
    sections = [(d["descriptor"]["split"], game_id) for d in refs["evaluation"].values() for game_id in d["descriptor"]["games"]]
    check(len(sections) == len(set(sections)) == 5886 and
          [sum(s == k for s, _ in sections) for k in SPLITS] == [4574, 1312], "SHOT_COUNTS_CALENDAR_OR_SPLIT_CHANGED")
    prior = read_json(earlier["accepted_paths"]["evidence/partition_reuse.json"])
    count_inputs = {r["descriptor"]["month"]: r for r in prior if r["descriptor"]["kind"] == "feasible_count"}
    check(len(count_inputs) == 33, "SHOT_COUNTS_FEAS_BANK_MISSING")
    failed = inside(project, f"models/training/ice_time/{FAILED}")
    journal_state = dict(status="LOCAL_JOURNAL_UNAVAILABLE", run_id=FAILED)
    names = ("summary.json", "run.log", "evidence/traceback.txt")
    if (failed / "manifest.json").is_file() and all((failed / name).is_file() for name in names):
        fs = read_json(failed / "manifest.json")["output_sha256"]
        for name in names:
            confirmed(project, failed / name, fs[name], protected)
        err = read_json(failed / names[0])["errors"]
        check(any("2021020002/2021-10-12" in message and "reshape" in message for message in err),
              "SHOT_COUNTS_PRIOR_EMPTY_POOL_ERROR_CHANGED")
        journal_state = dict(status="VERIFIED_LOCAL_JOURNAL", run_id=FAILED, errors=err,
                             files= {n: fs[n] for n in names})
    return earlier | dict(protected=protected, accepted=record, parent_sources=refs, parent_receipts=keys,
                          count_inputs=count_inputs, failed_journal=journal_state,
                          inherit={name: evidence(f"evidence/{name}") for name in
                                   ("bootstrap_contract.json", "evaluation_coverage.csv", "time_numeric_pilot.json",
                                    "evaluation_mask_policy.json", "versions.json")})


SERIES = "vkr_recon_v1"
STAGE = "shot_counts"
SPEC = f"specs/{SERIES}/{STAGE}.md"
SPEC_SHA = "69afb1f682925ca9da3eabe11e78037656d764d33ece8dd10946f0c888cc8fb6"
PARENT = "2026-11-28_0767a417540e451f90296b4f1ba0181f"
FAILED = "2026-11-28_80b26638fa9440a1b813ed861cfebdf0"
PARENT_ROOT = f"models/training/ice_time/{PARENT}"
PARENT_SHA = "03adb5b0eb8c603900129435c086ab3e1a1d583f049d62d6eed4f36c718cec1c"
PARENT_BYTES = 500360383
PARENT_MANIFEST = "b137c9a595c180034f55003521f2075d88713c2fb526faf2184a8488c277a0e3"
PARENT_SPEC = "b8efa6c550819df1c9152a4700389d9e39b497a919e0cbaa66c9cce8c1beb25c"
PARENT_KEY = "e9d5f143e686c1e1e2f9e83e443c76b0a011a42ae85eaa793bf6c15becccd8f5"
VERSIONS = dict(observation_version="90989c3239074dfaf21226b1fd931f75876b6019a3b49d6b626b9d2f216dd89e",
                component_training_version="6720ddbeeb6c9704fe05ae9225c5ad5266ce31de650e189cfddf39d6edbec1fd",
                feature_version="75a3e6bf8e036f683e8b9f98d3e2006ff1dc163ed6d51e890cd78906727237d4",
                forecast_law_version="774e38f84150b4ffc88ef4db5284e904a637f29e8aefe6a0ffa22a44a946b0b6")
DECISION = f"research/{SERIES}/decisions/ice_time_acceptance.json"
SPLITS = ("OOF_GATE_TRAIN", "DEV_VALIDATION")
SEED = 120291126


@lru_cache(maxsize=2)
def archive_at(project, manifest):
    return api.open_archive(project, manifest)
