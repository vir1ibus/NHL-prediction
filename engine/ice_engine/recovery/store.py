from contextlib import closing, contextmanager
from contextvars import ContextVar
from threading import Lock
import sys
from hashlib import sha256
import json
import sqlite3
from ice_engine.core.files import digest, json_bytes
from ice_engine.core.state import inside
FORMAT = 1
_guard = ContextVar("forecast_guard", default=None)
_permitted = ContextVar("forecast_source", default=None)
_lock = Lock()
_installed = False


# Во время расчёта используем проверенное локальное соединение
def _check_connection(event, args):
    if event not in ("socket.connect", "sqlite3.connect"):
        return
    guard = _guard.get()
    if guard is None:
        return
    if event == "socket.connect":
        guard.network_attempts += 1
        raise PermissionError("R10_NETWORK_DISABLED")
    name = str(args[0])
    if name != _permitted.get() and name != guard.output:
        guard.attempt("DATABASE_NOT_ON_READ_ONLY_ALLOWLIST", name)
        raise PermissionError("R10_PREGAME_DATABASE_REFUSED")


@contextmanager
def restricted_sources(guard):
    global _installed
    with _lock:
        if not _installed:
            sys.addaudithook(_check_connection)
            _installed = True
    token = _guard.set(guard)
    try:
        yield
    finally:
        _guard.reset(token)


def reader(path):
    uri = path.as_uri() + "?mode=ro&immutable=1"
    guard = _guard.get()
    if guard is None:
        db = sqlite3.connect(uri, uri=True)
    else:
        authorize = guard.authorizer(path)
        token = _permitted.set(uri)
        try:
            db = sqlite3.connect(uri, uri=True)
        finally:
            _permitted.reset(token)
        db.set_authorizer(authorize)
    db.row_factory = sqlite3.Row
    return db


def descriptor(kind, **basis):
    document = dict(kind=kind, format=FORMAT, **basis)
    key = digest(document)
    return document | dict(calculation_key=key, artifact_id=f"{kind}-{key}")


def inspect(path, expected):
    with closing(reader(path)) as db:
        row = db.execute("SELECT document FROM partition_meta").fetchone()
        if row is None:
            raise ValueError("PARTITION_METADATA_MISSING")
        metadata = json.loads(row[0])
        if metadata["descriptor"] != expected:
            raise ValueError("PARTITION_DESCRIPTOR_MISMATCH")
        return metadata


class Writer:
    def __init__(self, path, spec, schemas):
        self.db = sqlite3.connect(path)
        self.spec = spec
        self.tables = {}
        self.db.execute("PRAGMA journal_mode=OFF")
        self.db.execute("PRAGMA synchronous=OFF")
        self.db.execute("PRAGMA temp_store=FILE")
        self.db.execute("CREATE TABLE partition_meta(document TEXT NOT NULL)")
        for table, (fields, primary) in schemas.items():
            columns = tuple(field.split()[0] for field in fields.split(","))
            query = f"INSERT INTO {table} VALUES ({','.join('?' for _ in columns)})"
            self.tables[table] = [query, 0, sha256(json_bytes(columns) + b"\n")]
            self.db.execute(f"CREATE TABLE {table} ({fields}, PRIMARY KEY ({primary})) WITHOUT ROWID")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.db.close()

    def write(self, table, rows):
        query, count, sha = self.tables[table]
        serialized = []
        for row in rows:
            line = json_bytes(row)
            sha.update(line)
            sha.update(b"\n")
            serialized.append(tuple(json_bytes(v).decode("utf-8") if isinstance(v, (dict, list, tuple)) else v for v in row))
        self.db.executemany(query, serialized)
        self.tables[table][1] = count + len(serialized)

    def finish(self, summary):
        metadata = dict(descriptor=self.spec, summary=summary,
                        tables={k: dict(rows=n, logical_sha256=h.hexdigest()) for k, (_, n, h) in self.tables.items()})
        self.db.execute("INSERT INTO partition_meta VALUES (?)", (json_bytes(metadata),))
        self.db.commit()
        return metadata


class Publisher:
    def __init__(self, project, store, folder, run_id):
        self.project, self.store, self.folder, self.run_id = project, store, folder, run_id
        self.results = []
        self.active = None

    def unit(self, spec, build):
        key, ident = spec["calculation_key"], spec["artifact_id"]
        self.active = ident
        item, reason = self.store.partition(key, ident, spec, inspect)
        status = "REUSED" if item is not None else "COMMITTED"
        if item is None:
            path = inside(self.project, self.folder / f".{key}.sqlite.tmp")
            try:
                build(path, spec)
                item = self.store.publish_partition(key, ident, spec, path, self.run_id, inspect)
            finally:
                path.unlink(missing_ok=True)
        result = dict(descriptor=spec, file=item.path, sha256=item.sha256, size_bytes=item.size_bytes,
                      producer_run_id=item.producer_run_id, status=status, previous_cache_state=reason,
                      tables=item.metadata["tables"])
        self.results.append(result)
        self.active = None
        return item
