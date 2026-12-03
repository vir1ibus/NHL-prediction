import gzip
import json
from contextlib import contextmanager
from os import replace
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from engine.compat.roster import cpu_compatibility
from ice_engine.core.files import file_hash, read_json
from ice_engine.core.state import inside
from ice_engine.forecast.runtime import projection, registry
from ice_engine.forecast.runtime.cli import installed_runtime
from ice_engine.forecast.runtime.compute import PreparedGuard


def read_compressed(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def address(project, path):
    return {"file": path.relative_to(project).as_posix(), "sha256": file_hash(path), "bytes": path.stat().st_size}


def checked(project, ref):
    path = inside(project, ref["file"])
    if not path.is_relative_to(project) or not path.is_file() or file_hash(path) != ref["sha256"]:
        raise ValueError(f"TRAINING_OBJECT_ADDRESS_CHANGED/{ref['file']}")
    return path


def archive_index(project):
    _, runtime = installed_runtime(project)
    path = runtime / "index.json"
    expected = read_json(runtime / "runtime_manifest.json")["sha256"]["index"]
    if file_hash(path) != expected:
        raise ValueError("PERSONAL_ARCHIVE_INDEX_CHANGED")
    return read_json(path), address(project, path)


# Для прогноза берём проверенные таблицы и профиль на дату матча
@contextmanager
def archived_card(project, index, sources, gid):
    game = index["calendar"][str(gid)]
    task = registry.prepared_task(index, game, sources)
    bank = index["banks"][game["personal_partition"]]
    sources.address(bank)
    allowed = task["allow"] | {bank["file"]: bank | {"tables": ["personal"]}}
    guard = PreparedGuard(project, task | {"allow": allowed})
    with guard.active():
        card = projection.Card(project, game, task, "PERSONAL", "PLAYER_ZERO_REPLAY", index["producer"]["PERSONAL"],
                               archive_ref=bank, compatibility=cpu_compatibility())
        if card.f.fallback or not card.rate["pregame_role_max_date"] < game["date"]:
            raise ValueError("PLAYER_ZERO_PREGAME_RATE_NOT_CERTIFIED")
        yield card, task, bank
    if guard.attempts or guard.network_attempts:
        raise ValueError("PLAYER_ZERO_OUTCOME_FREE_SOURCE_VIOLATION")


def save_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        temp = Path(handle.name)
        try:
            np.savez_compressed(handle, **arrays)
        except BaseException:
            handle.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
