import json
import os
import re
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from uuid import uuid4

from .files import atomic_write, file_hash, json_bytes, utc_now
from .state import TABLES, inside

STORE = f"{TABLES}/probe"
FILE_LIMIT = 64 * 1024
COLUMNS = "calculation_key, artifact_id, path, sha256, size_bytes, producer_run_id"


@dataclass(frozen=True)
class Artifact:
    value: int
    path: str
    sha256: str
    size_bytes: int
    producer_run_id: str


@dataclass(frozen=True)
class PublishedPartition:
    path: str
    sha256: str
    size_bytes: int
    producer_run_id: str
    metadata: dict


@contextmanager
def artifact_store(project, writable=False, *, namespace=STORE):
    directory = inside(project, namespace)
    path = inside(project, directory / "index.sqlite")
    if not writable and not path.is_file():
        yield ArtifactStore(project, None, False, namespace)
        return
    if writable:
        directory.mkdir(parents=True, exist_ok=True)
    # Журналы относятся к локальному реестру
    for suffix in ("-journal", "-wal", "-shm"):
        inside(project, path.with_name(path.name + suffix))
    with_connection = sqlite3.connect(path.as_uri() + ("?mode=rwc" if writable else "?mode=ro"),
                                      uri=True, timeout=4)
    with_connection.row_factory = sqlite3.Row
    try:
        version = with_connection.execute("PRAGMA user_version").fetchone()[0]
        if version == 0 and writable:
            with_connection.executescript("""
                BEGIN;
                CREATE TABLE IF NOT EXISTS committed (
                    calculation_key TEXT PRIMARY KEY, artifact_id TEXT UNIQUE NOT NULL,
                    path TEXT UNIQUE NOT NULL, sha256 TEXT NOT NULL, size_bytes INTEGER NOT NULL,
                    producer_run_id TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS publishing AS SELECT * FROM committed WHERE 0;
                CREATE UNIQUE INDEX IF NOT EXISTS publishing_key ON publishing(calculation_key);
                CREATE TABLE IF NOT EXISTS attempts (
                    run_id TEXT PRIMARY KEY, calculation_key TEXT NOT NULL,
                    status TEXT NOT NULL, started_at TEXT NOT NULL);
                PRAGMA user_version = 1;
                COMMIT;
            """)
        elif version != 1:
            raise ValueError(f"Несовместимая версия индекса артефактов {version}.")
        yield ArtifactStore(project, with_connection, writable, namespace)
    finally:
        with_connection.close()


class ArtifactStore:
    def __init__(self, project, db, writable, namespace=STORE):
        self.project = project
        self.db = db
        self.writable = writable
        self.namespace = namespace

    def _verify(self, record, unit, parent_hashes):
        if record["artifact_id"] != unit.artifact_id:
            return None, "ARTIFACT_ID_MISMATCH"
        try:
            relative = record["path"]
            if not re.fullmatch(r"objects/[0-9a-f]{32}\.json", relative):
                return None, "ARTIFACT_PATH_MISMATCH"
            path = inside(self.project, f"{STORE}/{relative}")
            if not path.is_file():
                return None, "MISSING_ARTIFACT_FILE"
            size = path.stat().st_size
            if size != record["size_bytes"] or size > FILE_LIMIT:
                return None, "SIZE_MISMATCH"
            with path.open("rb") as stream:
                payload = stream.read(FILE_LIMIT + 1)
            if len(payload) != size or sha256(payload).hexdigest() != record["sha256"]:
                return None, "HASH_MISMATCH"
            content = json.loads(payload)
            if (content["descriptor"] != unit.descriptor() or content["dependency_sha256"] != parent_hashes
                    or type(content["value"]) is not int or not 0 <= content["value"] <= 2_000_000_000):
                return None, "FORMAT_SCOPE_OR_DEPENDENCY_MISMATCH"
            return Artifact(content["value"], f"{STORE}/{relative}", record["sha256"], size,
                            record["producer_run_id"]), None
        except (OSError, ValueError, KeyError, TypeError):
            return None, "ARTIFACT_UNREADABLE"

    def lookup(self, unit, parent_hashes):
        if any(source.get("status") != "VERIFIED_CONTENT" for source in unit.basis["inputs"]):
            return None, "UNVERIFIED_INPUT"
        if self.db is None:
            return None, "NOT_PUBLISHED"
        return self._lookup(unit.calculation_key, lambda row: self._verify(row, unit, parent_hashes))

    def _lookup(self, key, verify):
        pending = self.db.execute("SELECT * FROM publishing WHERE calculation_key=?", (key,)).fetchone()
        recovered = None
        if pending is not None and self.writable:
            artifact, issue = verify(pending)
            if artifact:
                self._commit(pending)
                return artifact, "RECOVERED_VERIFIED_PUBLICATION"
            with self.db:
                self.db.execute("DELETE FROM publishing WHERE calculation_key=?", (key,))
            recovered = "INCOMPLETE_PUBLICATION/" + issue

        record = self.db.execute("SELECT * FROM committed WHERE calculation_key=?", (key,)).fetchone()
        if record is None:
            return None, recovered or ("UNFINISHED_PUBLICATION" if pending is not None else "NOT_PUBLISHED")
        artifact, issue = verify(record)
        return artifact, ((recovered or "CACHE_HIT") if artifact else issue)

    def _verify_partition(self, artifact_id, inspect, descriptor, record):
        if record["artifact_id"] != artifact_id or not re.fullmatch(r"objects/[0-9a-f]{32}\.sqlite", record["path"]):
            return None, "ARTIFACT_DESCRIPTOR_MISMATCH"
        relative = f"{self.namespace}/{record['path']}"
        path = inside(self.project, relative)
        try:
            if not path.is_file() or path.stat().st_size != record["size_bytes"]:
                return None, "MISSING_OR_INCOMPLETE_FILE"
            origin = self.db.execute("SELECT status FROM attempts WHERE run_id=?", (record["producer_run_id"],)).fetchone()
            if origin and origin[0] == "INPUT_CHANGED":
                return None, "SOURCE_SNAPSHOT_WAS_INVALIDATED"
            if file_hash(path) != record["sha256"]:
                return None, "HASH_MISMATCH"
            metadata = inspect(path, descriptor)
            return PublishedPartition(relative, record["sha256"], record["size_bytes"],
                                      record["producer_run_id"], metadata), None
        except (OSError, ValueError, KeyError, sqlite3.Error):
            return None, "ARTIFACT_METADATA_MISMATCH"

    def partition(self, key, artifact_id, descriptor, inspect):
        if self.db is None:
            return None, "NOT_PUBLISHED"
        verify = partial(self._verify_partition, artifact_id, inspect, descriptor)
        return self._lookup(key, verify)

    def publish_partition(self, key, artifact_id, descriptor, temp_file, run_id, inspect, hook=None):
        temp_file = inside(self.project, temp_file)
        relative = f"objects/{uuid4().hex}.sqlite"
        path = inside(self.project, f"{self.namespace}/{relative}")
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = inspect(temp_file, descriptor)
        content_hash, size = file_hash(temp_file), temp_file.stat().st_size
        record = dict(calculation_key=key, artifact_id=artifact_id, path=relative, sha256=content_hash,
                      size_bytes=size, producer_run_id=run_id)
        self._reserve(record)
        os.replace(temp_file, path)
        if hook:
            hook("after_partition_file", path=path, key=key)
        self._commit(record)
        return PublishedPartition(f"{self.namespace}/{relative}", content_hash, size, run_id, metadata)

    def _reserve(self, record):
        with self.db:
            self.db.execute(f"INSERT INTO publishing ({COLUMNS}) VALUES (?, ?, ?, ?, ?, ?)", tuple(record.values()))

    def _commit(self, record):
        with self.db:
            self.db.execute(f"""INSERT INTO committed ({COLUMNS}) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(calculation_key) DO UPDATE SET
                artifact_id=excluded.artifact_id, path=excluded.path, sha256=excluded.sha256,
                size_bytes=excluded.size_bytes, producer_run_id=excluded.producer_run_id""",
                            tuple(record[column] for column in COLUMNS.split(", ")))
            self.db.execute("DELETE FROM publishing WHERE calculation_key=?", (record["calculation_key"],))

    def publish(self, unit, value, parent_hashes, run_id, hook):
        # Только координатор записывает счётчик и файл
        # Статус COMMITTED устанавливаем после проверки файла
        if any(source.get("status") != "VERIFIED_CONTENT" for source in unit.basis["inputs"]):
            raise ValueError("UNVERIFIED_INPUT. Публикация запрещена.")
        payload = json_bytes(dict(descriptor=unit.descriptor(), value=value, dependency_sha256=parent_hashes))
        relative = f"objects/{uuid4().hex}.json"
        record = dict(calculation_key=unit.calculation_key, artifact_id=unit.artifact_id, path=relative,
                      sha256=sha256(payload).hexdigest(), size_bytes=len(payload), producer_run_id=run_id)
        path = inside(self.project, f"{STORE}/{relative}")
        path.parent.mkdir(parents=True, exist_ok=True)
        self._reserve(record)
        atomic_write(path, payload)
        hook("after_file", path=path, unit=unit)
        artifact, issue = self._verify(record, unit, parent_hashes)
        if not artifact:
            raise ValueError(f"Не прошла проверка порции {unit.ref}. {issue}")
        self._commit(record)
        return artifact

    def interrupted(self, key):
        row = self.db.execute("""SELECT run_id, status FROM attempts
            WHERE calculation_key=? ORDER BY started_at DESC LIMIT 1""", (key,)).fetchone()
        return row["run_id"] if row and row["status"] in {"INTERRUPTED", "INCOMPLETE"} else None

    def unfinished(self):
        return [dict(row) for row in self.db.execute("SELECT * FROM attempts WHERE status='RUNNING'")]

    def start(self, run_id, key):
        with self.db:
            self.db.execute("INSERT INTO attempts VALUES (?, ?, 'RUNNING', ?)", (run_id, key, utc_now()))

    def finish(self, run_id, status):
        with self.db:
            self.db.execute("UPDATE attempts SET status=? WHERE run_id=?", (status, run_id))
