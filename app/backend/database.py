import gzip
import json
import sqlite3
from contextlib import closing, contextmanager
from hashlib import sha256
from pathlib import Path
from threading import local

import zstandard as zstd

from app.backend.sections import split
from config.paths import FORECASTS as FILE

TABLE = """CREATE TABLE IF NOT EXISTS forecasts(
    kind TEXT NOT NULL, game_id INTEGER NOT NULL, version TEXT NOT NULL,
    part TEXT NOT NULL, sha256 TEXT NOT NULL, payload BLOB NOT NULL,
    UNIQUE (kind, version, part, game_id))"""


def connect(root, *, write=False):
    path = (root / FILE).resolve()
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(path, timeout=60)
        db.execute("PRAGMA busy_timeout=60000")
        db.execute(TABLE)
        db.execute("CREATE INDEX IF NOT EXISTS by_game ON forecasts(game_id,kind,part)")
        return db
    return sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=30)


# Используем одно соединение на время запроса
_local = local()


@contextmanager
def read_session(root):
    active = getattr(_local, "active", None)
    if active and active[0] == root:
        yield active[1]
        return
    if not (root / FILE).is_file():
        yield None
        return
    with closing(connect(root)) as db:
        _local.active = root, db
        try:
            yield db
        finally:
            _local.active = active


def _lookup(root, kind, version, gid, part, body):
    cols = "sha256,payload" if body else "sha256"
    sql = f"SELECT {cols} FROM forecasts WHERE kind=? AND version=? AND part=?"
    params = [kind, version, part]
    if gid is not None:
        sql += " AND game_id=?"
        params.append(int(gid))
    with read_session(root) as db:
        if db is None:
            return None
        rows = db.execute(sql + " LIMIT 2", params).fetchall()
    if not rows:
        return None
    if len(rows) != 1:
        raise ValueError("Неоднозначная версия матча")
    if not body:
        return rows[0][0]
    expected, packed = rows[0]
    if sha256(packed).hexdigest() != expected:
        raise ValueError(f"Повреждён прогноз {kind}/{version}/{part}")
    return packed


def fetch(root, kind, version, *, gid=None, part="card"):
    return _lookup(root, kind, version, gid, part, True)


def signature(root, kind, version, *, gid=None, part="card"):
    return _lookup(root, kind, version, gid, part, False)


def signatures(root, kind, version, *, gid):
    with read_session(root) as db:
        if db is None:
            return {}
        return dict(db.execute("SELECT part,sha256 FROM forecasts WHERE kind=? AND version=? AND game_id=?",
                               (kind, version, int(gid))))


def store(db, records):
    # Сохраняем состав целиком за одну транзакцию
    with db:
        for kind, game_id, version, part, payload in records:
            key = (kind, int(game_id), version, part)
            checksum = sha256(payload).hexdigest()
            try:
                db.execute("INSERT INTO forecasts VALUES (?,?,?,?,?,?)", (*key, checksum, payload))
            except sqlite3.IntegrityError:
                clause = " WHERE kind=? AND game_id=? AND version=? AND part=?"
                row = db.execute("SELECT sha256 FROM forecasts" + clause, key).fetchone()
                if not row or (row[0] != checksum and part != "summary"):
                    raise ValueError(f"Конфликт данных выпуска {key}") from None
                if row[0] != checksum:
                    db.execute("UPDATE forecasts SET sha256=?,payload=?" + clause, (checksum, payload, *key))


def save(root, records):
    batch = []
    for kind, game_id, version, part, payload in records:
        batch.append((kind, game_id, version, part, payload))
        if kind == "live" and part == "card" and payload.startswith(b"\x1f\x8b"):
            raw = gzip.decompress(payload)
            if b'"players":[' in raw:
                batch.extend(split(kind, game_id, version, raw))
    with closing(connect(root, write=True)) as db:
        store(db, batch)


# Удаляем предыдущие пары после переключения на новую версию
def retain_current(root, accepted):
    if not accepted or not (root / FILE).is_file():
        return
    required = {"live": {"card", "summary", "meta", "team", "roster"},
                "live_r1": {"card", "score", "sample"}}
    with closing(connect(root, write=True)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        for game_id, version in accepted.items():
            for kind, parts in required.items():
                rows = db.execute("SELECT part FROM forecasts WHERE game_id=? AND kind=? AND version=?",
                                  (int(game_id), kind, version))
                if not parts.issubset({row[0] for row in rows}):
                    raise ValueError(f"Неполный выпуск {game_id}, {kind}")
            db.execute("DELETE FROM forecasts WHERE game_id=? AND kind IN ('live','live_r1') AND version<>?",
                       (int(game_id), version))


def read_part(root, kind, gid, version, part):
    packed = fetch(root, kind, version, gid=gid, part=part)
    return json.loads(zstd.ZstdDecompressor().decompress(packed)) if packed else None
