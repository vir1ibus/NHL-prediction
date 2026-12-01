import csv
import gzip
import hashlib
import io
import json
import os
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

if os.name == "nt":
    import msvcrt
else:
    import fcntl


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def json_bytes(value, pretty=False):
    options = dict(ensure_ascii=False, allow_nan=False, sort_keys=True)
    if pretty:
        return (json.dumps(value, indent=2, **options) + "\n").encode("utf-8")
    return json.dumps(value, separators=(",", ":"), **options).encode("utf-8")


def digest(value):
    return hashlib.sha256(json_bytes(value)).hexdigest()


def file_hash(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


# Ищем JSON по пути, сохранённому при публикации прогноза
def input_path(path):
    if path.suffix == ".json" and path.parent.name in {"sources", "historical_inputs"} and not path.is_file():
        packed = path.with_suffix(".json.gz")
        if packed.is_file() and not packed.is_symlink():
            return packed
    return path


# Сверяем контрольную сумму исходных байтов независимо от сжатия на диске
def input_hash(path):
    if path.name.endswith(".json.gz") and path.parent.name in {"sources", "historical_inputs"}:
        with gzip.open(path, "rb") as source:
            return hashlib.file_digest(source, "sha256").hexdigest()
    return file_hash(path)


def read_json(path):
    if path.name.endswith(".json.gz"):
        with gzip.open(path, "rt", encoding="utf-8-sig") as source:
            return json.load(source)
    return json.loads(path.read_text(encoding="utf-8-sig"))


def csv_bytes(fields, rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode("utf-8")


def atomic_write(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            handle.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def state_lock(directory, wait=True):
    # При завершении процесса система освобождает блокировку
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".state.lock").open("a+b") as handle:
        if os.name == "nt":
            if handle.seek(0, os.SEEK_END) == 0:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK if wait else msvcrt.LK_NBLCK, 1)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
