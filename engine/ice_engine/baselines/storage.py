from contextlib import closing
from hashlib import sha256
import json
import zlib
from ice_engine.core.files import json_bytes
from ice_engine.recovery.store import reader
from .model import History


def packed(writer, table, key, content):
    body = json_bytes(content)
    signature = sha256(body).hexdigest()
    query, rows, pat = writer.tables[table]
    pat.update(json_bytes([*key, signature]) + b"\n")
    writer.db.execute(query, (*key, signature, zlib.compress(body, 3)))
    writer.tables[table][1] = rows + 1
    return signature


def unpacked(body, content_sha):
    raw = zlib.decompress(body)
    if sha256(raw).hexdigest() != content_sha:
        raise ValueError("PACKED_BASELINE_CONTENT_MISMATCH")
    return json.loads(raw)


def restore(previous, model_version):
    if previous is None:
        return History(model_version)
    with closing(reader(previous)) as connection:
        sha, body = connection.execute("SELECT sha256,body FROM checkpoint WHERE id=1").fetchone()
        return History(model_version, unpacked(body, sha))
