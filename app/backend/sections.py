import json
import re
from functools import partial
from hashlib import sha256

import zstandard as zstd

PLAYERS = b'"players":['


BOUNDARY = re.compile(rb'},(?=\{"(?:aliases|club)":)')


GOALIE = re.compile(rb'},(?="(?:HOME|AWAY)--?[0-9]+":\{)')


def encode(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


# При проверке контрольной суммы учитывается порядок полей JSON
# Получаем сводку без округления исходных значений
def short_row(row):
    end = row.index(b',"shots":')
    start = row.find(b',"name":', 0, end)
    if start < 0:
        start = row.index(b',"participation":', 0, end)
    side = row.rindex(b',"side":')
    result = json.loads(b"{" + row[start+1:end] + row[side:side+14] + b"}")
    if row.startswith(b'{"aliases":'):
        result["aliases"] = json.loads(row[:row.index(b',"club":')] + b"}")["aliases"]
    return result


def metadata(kind, team):
    if kind == "personal":
        pos = team.rindex(b',"summary":')
        return json.loads(team[pos+11:-1])
    start = team.index(b'"forecast":{')
    end = team.index(b',"forecast_version":', start)
    left = team.index(b'"regulation_outcomes":', start, end)
    right = team.index(b',"score_pair":', left, end)
    return json.loads(team[:start] + b'"forecast":{' + team[left:right] + b"}" + team[end:])


def _append_section(records, kind, gid, version, compressor, part, data):
    records.append((kind, int(gid), version, part, compressor.compress(data)))


def split(kind, gid, version, raw):
    compressor = zstd.ZstdCompressor(level=1)
    records = []

    add = partial(_append_section, records, kind, gid, version, compressor)

    left = raw.index(PLAYERS) + len(PLAYERS)
    stop = {"personal": b'],"summary":', "history": b'],"prospective_publication_verified":',
            "live": b'],"publication_protocol":'}[kind]
    right = raw.rfind(stop, left)
    if right < left and kind == "live":
        right = raw.rfind(b'],"reconciliation":', left)
    if right < left:
        raise ValueError(f"Неизвестный формат состава {gid}")
    team = raw[:left] + raw[right:]
    meta = metadata(kind, team)
    if meta["game_id"] != int(gid) or (kind == "personal" and meta["release_id"] != version):
        raise ValueError(f"Неверная привязка матча {gid}")
    if kind != "personal" and sha256(raw).hexdigest() != version:
        raise ValueError(f"Не совпала контрольная сумма выпуска {gid}")
    add("team", team)
    add("meta", encode(meta))
    roster = []
    residual = []
    pos = left
    if left < right:
        for end in [m.start()+1 for m in BOUNDARY.finditer(raw, left, right)] + [right]:
            body = raw[pos:end]
            row = short_row(body)
            player_id = row["player_id"]
            if player_id is not None:
                add(f"player/{row['side']}/{player_id}", body)
            else:
                residual.append(body)
            roster.append(row)
            pos = end + 1
    if residual:
        add("residual", b"[" + b",".join(residual) + b"]")
    add("roster", encode(roster))
    return records


def split_goalies(gid, version, raw):
    compressor = zstd.ZstdCompressor(level=1)
    start = raw.index(b'"stats":{') + len(b'"stats":{')
    end = raw.rindex(b'},"unrepresented_score_mass":')
    head = raw[:start] + raw[end:]
    obj = json.loads(head)
    if obj["game_id"] != int(gid) or obj["version"] != version:
        raise ValueError(f"Неверная привязка вратарей {gid}")
    parts = {"meta": head}
    if start < end:
        for stop in [m.start()+1 for m in GOALIE.finditer(raw, start, end)] + [end]:
            key, value = raw[start:stop].split(b":", 1)
            parts[json.loads(key)] = value
            start = stop + 1
    if set(parts) != {"meta", *(f"{r['side']}-{r['player_id'] or 0}" for r in obj["goalies"])}:
        raise ValueError(f"Неполные данные вратарей {gid}")
    return [("goalies", int(gid), version, name, compressor.compress(value)) for name, value in parts.items()]
