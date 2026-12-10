import gzip
import json
from ice_engine.core.files import atomic_write, json_bytes
SIDES = ("HOME", "AWAY")

def compressed(path, rows):
    payload = b"".join(json_bytes(r) + b"\n" for r in rows)
    atomic_write(path, gzip.compress(payload, compresslevel=5, mtime=0))


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        yield from map(json.loads, handle)


