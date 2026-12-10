import json
from functools import lru_cache
from hashlib import sha256
from io import BytesIO

import numpy as np

from app.backend import database
from engine.compat.archive import read_compressed
from ice_engine.core.files import digest, read_json

from . import WORK
from .base import RULES, SEED, sample_path
from .facts import SIDES
from .individual import observation
from .law import goalie_components, goalie_marginal, project as project_law
from .learning import OTHER_RELIEF
from .samples import sample_bytes
from .scenario_view import distribution


# Проверка версии выборки и восстановление распределения вратаря
def sample_data(path):
    with np.load(path, allow_pickle=False) as bank:
        return {name: bank[name] for name in bank.files}


@lru_cache(maxsize=2)
def parameters(directory):
    model = read_json(directory / "model.json")
    data = read_compressed(directory / "workload.json.gz")
    return model, {name: {(key if name == "controls" else int(key)): np.array(rows, dtype=float)
                          for key, rows in groups.items()} for name, groups in data.items()}


def read_projection(root, directory, card, repeat=0, limit=None, *, events=False, sample=None):
    game_id = card["gid"]
    if sample is not None:
        if sha256(sample).hexdigest() != card["sample_sha256"]:
            raise ValueError("R1_SAMPLE_HASH")
        data = sample_data(BytesIO(sample))
    elif repeat:
        data = sample_data(sample_path(root, game_id, repeat))
    else:
        source = "archive_r1" if "mode" in card else "live_r1"
        data = sample_data(BytesIO(sample_bytes(root, card, source)))
    if str(data["version"]) != card["version"] or int(data["stream"]) != SEED+repeat:
        raise ValueError(f"Different PERSONAL release {game_id}")
    if limit:
        for k, v in data.items():
            if v.ndim and not k.startswith("ids") and k != "score":
                data[k] = v[:limit]
    model, pools = parameters(directory)
    return data, project_law(data, game_id, card["sides"], model, pools, card["elo"], shot_events=events)


@lru_cache(maxsize=2)
def active(path, timestamp):
    return read_json(path)


def stored_card(root, folder, gid):
    raw = database.fetch(root, "r1_inputs", folder.name, gid=gid)
    return json.loads(raw) if raw is not None else read_json(folder / f"{gid}.json")


def lookup(root, gid, version):
    path = root / WORK / "active.json"
    if not path.exists():
        return None
    release = active(path, path.stat().st_mtime_ns)
    if release.get("schema") != RULES["version"]:
        return None
    item = release["releases"].get(str(gid))
    if not item or item[0] != version:
        return None
    folder = path.parent / "releases" / release["freeze"]
    card = stored_card(root, folder, gid)
    key = digest([folder.name, version, card["sample_sha256"], card["sides"], card["elo"]])
    if card["key"] != key or item[1] != key or card["version"] != version or card["gid"] != gid:
        raise ValueError("Mismatched goalie forecast")
    return folder, card


@lru_cache(maxsize=4)
def loaded(root, folder, gid, key):
    card = stored_card(root, folder, gid)
    if card["key"] != key:
        raise ValueError("Stale goalie forecast")
    return read_projection(root, folder, card)


def display_roster(group):
    return group + [dict(id=OTHER_RELIEF, name="Другой сменщик")]


def goalie_row(group, law, i, j, metric=None):
    person = group[j]
    raw, w, start, play = goalie_marginal(law["paths"][i], law["starter_weights"][i], j)
    clean = float(w[raw["against"] == 0].sum())
    positive = raw["shots"] > 0
    save_rate = float(np.average(raw["saves"][positive]/raw["shots"][positive],
                                 weights=w[positive])) if w[positive].sum() else None
    result = dict(side=SIDES[i], role="G", player_id=person["id"] or None, name=person["name"],
                  residual_category={0: "OTHER_GOALIE", OTHER_RELIEF: "OTHER_RELIEF"}.get(person["id"]),
                  start=start, participation={"probability": play}, relief=max(0., play-start),
                  mean_seconds_if_played=float(w @ raw["time"]/play) if play else None,
                  clean_if_played=clean/play if play else None, played_and_clean=clean,
                  save_fraction_if_faced=save_rate)
    if metric in raw:
        values = raw[metric]
        paths = law["paths"][i]
        s, r = goalie_components(paths, law["starter_weights"][i], j)
        result[metric] = dict(unconditional=distribution(values, w, metric, absent=1-play, trials=len(w)//2),
                              conditional=distribution(values, w, metric, conditional=True, trials=len(w)//2),
                              if_start=distribution(paths["starter"][metric], s, metric, conditional="STARTED"),
                              if_relief=distribution(paths["relief"][metric], r, metric, conditional="ENTERED_IN_RELIEF"))
    return result


def actual_sides(folder, gid):
    path = folder / f"{gid}-actual.json"
    try:
        return read_json(path)
    except FileNotFoundError:
        return ()


def actual(folder, gid, i, pid):
    if pid <= 0 or not (sides := actual_sides(folder, gid)):
        return None
    data = observation(sides[i], pid)
    return data if any(v is not None for v in data.values()) else None
