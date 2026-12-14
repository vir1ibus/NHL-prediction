import gzip
import json
from hashlib import sha256

import zstandard as zstd

from . import database
from app.backend.sections import BOUNDARY
from app.backend.sections import PLAYERS
from app.backend.sections import split
from app.backend.sections import split_goalies


# Восстанавливаем исходный JSON без округления чисел
def assemble(kind, rows):
    if kind == "goalies":
        text = rows["meta"]
        marker = b'"stats":{'
        index = text.index(marker) + len(marker)
        blocks = [text[:index]]
        for name in sorted(k for k in rows if k != "meta"):
            blocks.extend([b'"' + name.encode("ascii") + b'":', rows[name], b','])
        if len(blocks) > 1:
            blocks.pop()
        blocks.append(text[index:])
        return b"".join(blocks)
    team = rows["team"]
    point = team.index(PLAYERS + b"]") + len(PLAYERS)
    extra = rows.get("residual", b"[]")
    cuts = iter([m.start()+1 for m in BOUNDARY.finditer(extra)] + [len(extra)-1])
    blocks = [memoryview(team)[:point]]
    pos = 1
    for person in json.loads(rows["roster"]):
        if len(blocks) > 1:
            blocks.append(b",")
        player_id = person["player_id"]
        if player_id is not None:
            blocks.append(rows[f"player/{person['side']}/{player_id}"])
        else:
            if pos >= len(extra) - 1:
                raise ValueError("Нет остаточного распределения")
            end = next(cuts)
            blocks.append(extra[pos:end])
            pos = end + 1
    if pos < len(extra)-1:
        raise ValueError("Лишние остаточные распределения")
    blocks.append(memoryview(team)[point:])
    return b"".join(blocks)


# Проверяем контрольные суммы JSON и его упакованной версии
def receipt(kind, gid, version, raw, packed):
    record = dict(sha256=sha256(packed).hexdigest(), raw=sha256(raw).hexdigest(), size=len(packed))
    return kind, int(gid), version, "receipt", json.dumps(record, sort_keys=True).encode()


def archive_rows(kind, gid, version, raw, packed=None):
    if kind not in {"history", "personal", "goalies"}:
        raise ValueError("Недопустимый тип архива")
    rows = split_goalies(gid, version, raw) if kind == "goalies" else split(kind, gid, version, raw)
    decoder = zstd.ZstdDecompressor()
    if assemble(kind, {part: decoder.decompress(data) for *_, part, data in rows}) != raw:
        raise ValueError(f"Неполная сборка выпуска {gid}")
    body = gzip.compress(raw, compresslevel=4 if kind == "history" else 1, mtime=0)
    if packed is None:
        packed = body
    elif body != packed:
        if gzip.decompress(packed) != raw:
            raise ValueError(f"Исходный выпуск отличается {gid}")
        rows.append((kind, int(gid), version, "original", packed))
    rows.append(receipt(kind, gid, version, raw, packed))
    return rows


def restored(root, kind, gid, version, *, expected=None, packed=False):
    key = kind, version, int(gid)
    with database.read_session(root) as db:
        if db is None:
            return None
        rows = {}
        decoder = zstd.ZstdDecompressor()
        proof = original = None
        for part, checksum, data in db.execute(
                "SELECT part,sha256,payload FROM forecasts WHERE kind=? AND version=? AND game_id=?", key):
            if sha256(data).hexdigest() != checksum:
                raise ValueError(f"Повреждён раздел выпуска {gid}/{part}")
            if part == "receipt":
                proof = json.loads(data)
            elif part == "original":
                original = data
            else:
                rows[part] = decoder.decompress(data)
    if not proof:
        return None
    raw = assemble(kind, rows)
    if (sha256(raw).hexdigest() != proof["raw"] or (kind == "history" and proof["raw"] != version)
            or (expected is not None and proof["sha256"] != expected)):
        raise ValueError(f"Не совпала сумма выпуска {gid}")
    if not packed:
        return raw
    body = original or gzip.compress(raw, compresslevel=4 if kind == "history" else 1, mtime=0)
    if len(body) != proof["size"] or sha256(body).hexdigest() != proof["sha256"]:
        raise ValueError(f"Не совпала упаковка выпуска {gid}")
    return body
