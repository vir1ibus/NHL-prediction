import csv
import gzip
import io
import json
import platform
import sys
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from uuid import uuid4
from zipfile import ZipFile

import numpy as np
import psutil
import scipy
import sklearn
from ice_engine.core.artifacts import artifact_store
from ice_engine.core.files import atomic_write, digest, file_hash, json_bytes, read_json, state_lock, utc_now
from ice_engine.core.state import TABLES, inside
from ice_engine.forecast.direct import model as direct
from ice_engine.forecast.score import goals as anchor
from ice_engine.recovery.store import Publisher
from ice_engine.team.partitions import documents, receipt
from threadpoolctl import threadpool_limits

from . import DETAIL_INPUT_DIRECTORY as WORK
from .model_registry import InputError, inspect_direct, matches_direct

STORE = f"{TABLES}/upcoming_joint_r2"
PARENT = f"{direct.c.ROOT}/{anchor.PARENT}"
PARENT_SHA = "351a1bac96e0bd7fa5f6efd5302bd4de9794d034b89a63500c59958e1b816e0f"
SEALED_DIRECT = "engine/ice_engine/forecast/direct/model.py"


def accepted_sources(project):
    root = project / PARENT

    # Читаем наборы в памяти. Каждый раздел сверяем с сохранённым реестром
    archive = root / "training.zip"
    if file_hash(archive) != PARENT_SHA:
        raise InputError("TRAINING_PARENT_HASH_MISMATCH", PARENT)
    values = {}
    with ZipFile(archive) as source:
        receipts = json.loads(source.read("manifest.json"))["output_sha256"]
        for name in ("feature_manifest", "partition_reuse", "experiment_protocol", "direct_fit_manifest"):
            rel = f"evidence/{name}.json"
            raw = source.read(rel)
            if sha256(raw).hexdigest() != receipts[rel]:
                raise InputError("TRAINING_PARENT_HASH_MISMATCH", f"{PARENT}/{rel}")
            values[name] = json.loads(raw)
    return values


def training_parts(project, season, sources):
    training = season - 1
    features = sources["feature_manifest"].get(str(training), {})
    labels = {p["descriptor"]["month"]: p for p in sources["partition_reuse"]
              if p["descriptor"]["kind"] == "direct_label_projection" and p["descriptor"]["year"] == training}
    if not features or set(features) != set(labels):
        raise InputError("PREVIOUS_SEASON_TRAINING_PARTS_UNAVAILABLE",
                         f"DIRECT_V2/{season}; training_season={training}; "
                         f"features={','.join(sorted(features))}; labels={','.join(sorted(labels))}")
    parts = {}
    for month in sorted(features):
        x, y = features[month], labels[month]
        if x["descriptor"]["year"] != training or y["descriptor"]["after_features"] != x["sha256"]:
            raise InputError("TRAINING_PARTS_JOIN_MISMATCH", month)
        for reference in (x, y):
            path = inside(project, reference["file"])
            if not path.is_file() or file_hash(path) != reference["sha256"]:
                raise InputError("TRAINING_PARTS_HASH_MISMATCH", reference["file"])
        parts[month] = (x, y)
    return parts


def training_keys(project, season, parts):
    output = io.StringIO(newline="")
    csv_writer = csv.writer(output)
    csv_writer.writerow(("game_id", "date", "side", "coordinate", "sog", "label_sha256", "feature_sha256"))
    counts = Counter()
    seen = set()
    for x, y in parts.values():
        features = documents(inside(project, x["file"]), "features")
        labels = documents(inside(project, y["file"]), "labels")
        for feature_row, label_row in zip(features, labels, strict=True):
            game_id, day = label_row["game_id"], label_row["date"]
            if (game_id // 1000000 != season - 1 or day >= f"{season}-08-01" or game_id in seen
                or (feature_row["game_id"], feature_row["date"], feature_row["coordinate"]) != (game_id, day, label_row["coordinate"])):
                raise InputError("TRAINING_SOURCE_SCOPE_MISMATCH", str(game_id))
            seen.add(game_id)
            targets = label_row["groups"][direct.SOG][direct.c.V2]
            keys = {(side, key) for side, key, fields in feature_row["features"]
                    if len(fields) == len(direct.c.FEATURES)}
            if len(keys) != len(feature_row["features"]) or len(set((side, key) for side, key, _ in targets)) != len(targets):
                raise InputError("TRAINING_COORDINATE_MISMATCH", str(game_id))
            for side, key, count in targets:
                if (side, key) not in keys or type(count) is not int or count < 0:
                    raise InputError("TRAINING_COORDINATE_MISMATCH", str(game_id))
                counts[count] += 1
                csv_writer.writerow((game_id, day, side, key, count, label_row["hashes"][direct.SOG][direct.c.V2],
                                     feature_row["feature_sha256"]))
    return gzip.compress(output.getvalue().encode("utf-8"), mtime=0), counts, len(seen)


@contextmanager
def publisher(project, identifier, key):
    target = project / WORK / "work" / identifier
    target.mkdir(parents=True)
    with artifact_store(project, writable=True, namespace=STORE) as storage:
        storage.start(identifier, key)
        try:
            yield Publisher(project, storage, target, identifier)
        except BaseException:
            storage.finish(identifier, "INTERRUPTED")
            raise
        else:
            storage.finish(identifier, "COMPLETED")
        finally:
            target.rmdir()


def tree_proof(model, project, parts):
    probe = next(documents(inside(project, next(iter(parts.values()))[0]["file"]), "features"))["features"]
    matrix = np.asarray([fields for _, _, fields in probe[:12]], dtype=float)
    matrix = np.vstack((matrix, np.full((1, matrix.shape[1]), np.nan)))
    with threadpool_limits(limits=1):
        probabilities = direct.Predictor(model["tree"]).predict(matrix)
    law = direct.Geometric(probabilities, model["q"])
    cap = 80
    mass = law.pmf(cap)
    left = probabilities[:, 3] * (1 - law.q) ** (cap - 2)
    error = float(np.max(np.abs(mass.sum(axis=0) + left - 1)))
    if error > 2e-14 or not np.all(mass[-1] > 0) or not np.isfinite(law.log_r):
        raise InputError("TRAINING_TAIL_PROBE_FAILED", str(model["season"]))
    return dict(export_probability_max_error=model["probe_error"], normalization_max_error=error,
                missing_all_class_probabilities=probabilities[-1].tolist(),
                minimum_probability_at_80=float(mass[-1].min()), maximum_tail_after_80=float(left.max()))


def prepare_direct(project, season):
    """Загружаем сохранённую модель. Если её нет,
    обучаем и сохраняем новую."""
    project = Path(project).resolve()
    sources = accepted_sources(project)
    accepted = sources["direct_fit_manifest"].get(f"{season}/{anchor.DIRECT}")
    if accepted:
        if not matches_direct(inspect_direct(inside(project, accepted["file"]), accepted["sha256"]), season):
            raise InputError("INCOMPATIBLE_PREGAME_INPUT", f"DIRECT_V2/{season}")
        return dict(direct_fit=accepted, origin="ACCEPTED_RESEARCH")
    target = project / WORK / "direct"
    target.mkdir(parents=True, exist_ok=True)
    with state_lock(target, wait=False):
        elapsed = perf_counter()
        parts = training_parts(project, season, sources)
        hashes = {month: [x["sha256"], y["sha256"]] for month, (x, y) in parts.items()}
        code = digest([file_hash(project / SEALED_DIRECT)])
        key = digest([season, hashes, code, sklearn.__version__, sources["experiment_protocol"]["sha256"]])
        registered = target / f"{season}-{key}.json"
        if registered.is_file():
            saved = read_json(registered)
            reference = saved["direct_fit"]
            if (matches_direct(inspect_direct(inside(project, reference["file"]), reference["sha256"]), season)
                and file_hash(inside(project, saved["coordinate_registry"]["file"])) == saved["coordinate_registry"]["sha256"]):
                return saved
            raise InputError("TRAINING_REGISTRATION_MISMATCH", str(registered.name))

        started = utc_now()
        rows, counts, games = training_keys(project, season, parts)
        features = {month: SimpleNamespace(path=x["file"], sha256=x["sha256"]) for month, (x, _) in parts.items()}
        labels = {month: SimpleNamespace(path=y["file"], sha256=y["sha256"]) for month, (_, y) in parts.items()}
        with publisher(project, f"upcoming-{season}-{uuid4().hex}", key) as output:
            run = SimpleNamespace(project=project, publisher=output, s=Counter(),
                                  version=lambda name: code, parents={"protocol": sources["experiment_protocol"]})
            item, model = direct.fit(run, season, anchor.DIRECT, features, labels)
        if (not matches_direct(inspect_direct(project / item.path, item.sha256), season)
            or model["coordinate_count"] != counts.total() or model["game_count"] > games):
            raise InputError("TRAINING_FIT_REGISTRATION_REJECTED", f"DIRECT_V2/{season}")
        probe = tree_proof(model, project, parts)
        rows_path = target / f"{season}-{key}.csv.gz"
        atomic_write(rows_path, rows)
        memory = psutil.Process().memory_info()
        result = dict(origin="UPCOMING_R2", calculation_key=key, direct_fit=receipt(item),
                      started_at=started, registered_at=utc_now(), elapsed_seconds=perf_counter() - elapsed,
                      peak_rss_bytes=getattr(memory, "peak_wset", memory.rss), input_parts=parts,
                      coordinate_registry=dict(file=rows_path.relative_to(project).as_posix(), sha256=file_hash(rows_path)),
                      fit={k: v for k, v in model.items() if k not in ("tree", "rows")}, probe=probe,
                      available_games=games, observed_zeros=counts[0], observed_max=max(counts), numerical_threads=1,
                      environment=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                                       sklearn=sklearn.__version__, architecture=platform.machine()))
        atomic_write(registered, json_bytes(result, pretty=True))
        return result
