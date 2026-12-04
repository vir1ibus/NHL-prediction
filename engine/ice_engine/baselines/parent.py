from ice_engine.core.files import file_hash
from ice_engine.core.state import SERIES, SELECTION_STAGE, inside
from ice_engine.recovery.raw import immutable_snapshot

PARENT_RUN = "2026-11-27_445b03eb3be040a9b0e42c49d4eecb02"
PARENT_PATH = f"models/training/{SELECTION_STAGE}/{PARENT_RUN}"
PARENT_MANIFEST = "4891a5e597bf7330a1f681ff527ed59c914528676177221fdf22239758a47cb3"


def confirmed(project, path, expected, protected):
    path = inside(project, path)
    relative = path.relative_to(project).as_posix()
    before = immutable_snapshot(path)
    if file_hash(path) != expected or immutable_snapshot(path) != before:
        raise ValueError(f"PARENT_SHA256_MISMATCH. {relative}")
    protected[relative] = before
    return path
