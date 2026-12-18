import argparse
import contextlib
import copy
import csv
import gzip
import hashlib
import io
import json
import math
import os
import sqlite3
import sys
import time
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

root = Path(__file__).resolve().parents[2]
assert Path.cwd() == root
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / "engine"))
for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[name] = "1"


import numpy as np
import psutil
import zstandard as zs
from threadpoolctl import threadpool_limits

from engine.compat.roster import cpu_compatibility
from engine.goalies import WORK, base as gb, serving as gs, upcoming as gu
from ice_engine.core.files import digest, json_bytes
from ice_engine.forecast.score.inputs import Recipes
from services import moneypuck as money_rosters
from services import results as match_results
from services.forecast_job import project_approved

threadpool_limits(limits=1)


def db(name):
    return sqlite3.connect(
        (root / "data/database" / f"{name}.sqlite").as_uri() + "?mode=ro", uri=True
    )


def read(path):
    return json.loads(Path(path).read_bytes())


fc = db("forecasts")


def part(game_id, p, kind="live"):
    rs = fc.execute(
        "select version,payload from forecasts where game_id=? and kind=? and part=?",
        (game_id, kind, p),
    ).fetchall()
    if not rs:
        return None
    assert len(rs) == 1, (game_id, p, len(rs))
    x = rs[0][1]
    if x[:2] == b"\x1f\x8b":
        return json.loads(gzip.decompress(x))
    return json.loads(
        x if x[:1] in (b"[", b"{") else zs.ZstdDecompressor().decompress(x)
    )


def sourcefile(s):
    fp = Path(s["file"])
    b = (
        fp.read_bytes()
        if fp.is_file()
        else gzip.decompress(Path(str(fp) + ".gz").read_bytes())
    )
    assert hashlib.sha256(b).hexdigest() == s["sha256"]
    return json.loads(b)


def r1alt(game_id, doc, score, cache):
    # Повторяем прогноз вратарей в памяти с теми же параметрами
    # и последовательностью случайных чисел
    version = cache["inputs"]["version"]
    assert (
        version
        == fc.execute(
            "select version from forecasts where kind='live' and game_id=? and part='team'",
            (game_id,),
        ).fetchone()[0]
    )
    task = doc["task"]
    _, forecast = gb.projection.bind(root, task, compatibility=cpu_compatibility())
    rate = gb.engine.addressed(root / task["rates"]["file"], "rates", game_id)
    card = SimpleNamespace(
        f=forecast, rate=rate, draw=gb.ConditionalDraw(forecast), keys=forecast.keys
    )
    sample = gb.store_sample(
        None,
        card,
        np.asarray(score),
        gb.RULES["large_scenarios"],
        gb.SEED,
        version,
        version,
    )
    info = cache["inputs"] | {"sample_sha256": hashlib.sha256(sample).hexdigest()}
    folder = root / WORK / "releases" / cache["seal"]
    assert folder.is_dir()
    data, law = gs.read_projection(root, folder, info, sample=sample)
    newrows = {}
    for i, side in enumerate(info["sides"]):
        group = gs.display_roster(side)
        for j, p in enumerate(group):
            entry = gs.goalie_row(group, law, i, j, "saves")
            if (entry.get("player_id") or 0) > 0:
                newrows[entry["side"], entry["player_id"]] = entry["saves"][
                    "conditional"
                ]
    return newrows


def originalR(game_id, cache):
    if cache:
        return {
            (e["side"], e["player_id"]): part(
                game_id, cache["objects"][e["side"] + "-" + str(e["player_id"])], "live_r1"
            )["saves"]["conditional"]
            for e in cache["goalies"]
            if (e.get("player_id") or 0) > 0
        }
    return {
        (e["side"], e["player_id"]): part(
            game_id, e["side"] + "-" + str(e["player_id"]), "goalies"
        )["saves"]["conditional"]
        for e in part(game_id, "meta", "goalies")["goalies"]
        if (e.get("player_id") or 0) > 0
    }


def _adjust_recipe(recipe, w, self, f):
    arc, t1, ft, direct, caps = recipe(self, f)
    assert f["game_id"] == direct["game_id"]
    money_rosters.apply(arc.docs, direct, w)
    return arc, t1, ft, direct, caps


def intervention(w):
    recipe = Recipes.recipe

    adjust = partial(_adjust_recipe, recipe, w)

    return patch.object(Recipes, "recipe", adjust)


def proj(game_id, w):
    t0 = time.time()
    doc = sourcefile(part(game_id, "meta")["calculation_recipe"])
    cache = part(game_id, "card", "live_r1")
    with intervention(w) if w else contextlib.nullcontext():
        new = project_approved(root, doc)
        nets = (
            r1alt(game_id, doc, new["forecast"]["score_pair"]["probabilities"], cache)
            if cache
            else None
        )
    return new, nets, round(time.time() - t0, 2)


def control(game_id, n, keep):
    saved = part(game_id, "team")
    sk = [p for p in n["players"] if p.get("player_id")]
    return dict(
        team=digest(n["forecast"]) == digest(saved["forecast"]),
        players=all(
            digest(e)
            == digest(part(game_id, "player/" + e["side"] + "/" + str(e["player_id"])))
            for e in sk
        ),
        goalie=(
            all(
                digest(e) == digest(keep[k])
                for k, e in originalR(game_id, part(game_id, "card", "live_r1")).items()
            )
            if keep
            else None
        ),
    )


def target(game_id):
    fact = match_results.lookup(root, game_id, details=True)
    det = fact["detail"]
    ys = {
        (p["side"], p["player_id"]): (p["shots"], p["goals"], p["time"])
        for p in det["players"]
    }
    ng = {
        (p["side"], p["player_id"]): p["saves"]
        for p in det["goalies"]
        if p["time"] and p["saves"] is not None
    }
    return fact["shots"], fact["goals"], ys, ng


def crps(law, y):
    assert y is not None
    p = np.asarray(law["probabilities"], float)
    assert abs(p.sum() - 1.0) < 1e-6 and np.min(p) >= -1e-11
    d = np.cumsum(p)
    return float(
        np.square(d[:y]).sum() + np.square(1 - d[y:]).sum() + max(0, y - len(p))
    )


def score(tt, team, people, nets):
    shots, goals, observed, saves = tt
    outcome = (
        "home_win"
        if goals[0] > goals[1]
        else "away_win" if goals[0] < goals[1] else "draw"
    )
    a = [-math.log(team["regulation_outcomes"]["probabilities"][outcome])]
    for med, actual in [("team_sog", shots), ("team_goals", goals)]:
        a.append(sum(crps(distribution, y) for distribution, y in zip(team[med], actual, strict=True)) / 2)
    points = [[], [], [], []]
    hits = 0
    for side in ["HOME", "AWAY"]:
        r = sorted(
            [p for p in people if p.get("player_id") and p["side"] == side],
            key=lambda p: (-p["participation"]["probability"], p["player_id"]),
        )
        hits += sum((side, p["player_id"]) in observed for p in r[:18])
        for p in r:
            key = (side, p["player_id"])
            truth = observed.get(key, (0, 0, 0))
            for j, distribution in enumerate([p["shots"], p["goals"], p["time"]["unconditional"]]):
                if truth[j] is not None:
                    points[j].append(crps(distribution, truth[j]))
            points[3].append(
                (p["participation"]["probability"] - int(key in observed)) ** 2
            )
    a.extend(float(np.mean(v)) for v in points)
    nums = [len(p) for p in points]
    if nets:
        scores = [crps(nets[k], v) for k, v in saves.items() if k in nets and nets[k]]
        a.append(float(np.mean(scores)) if scores else None)
        nums.append(len(scores))
    else:
        a.append(None)
        nums.append(0)
    return [a, hits, nums]


def trial(game_id, plan, baseline=False):
    start = time.time()
    tm = part(game_id, "team")
    cache = part(game_id, "card", "live_r1")
    before = originalR(game_id, cache) if cache else None
    players = [
        part(game_id, "player/" + e["side"] + "/" + str(e["player_id"]))
        for e in part(game_id, "roster")
        if e.get("player_id")
    ]
    out = {"g": game_id, "strict": plan["strict"], "r1": int(bool(cache))}
    if baseline:
        n, k, t = proj(game_id, None)
        out["identity"] = control(game_id, n, k)
        if cache:
            out["max_diff"] = max(
                np.max(
                    np.abs(
                        np.array(k[key]["probabilities"])
                        - np.array(before[key]["probabilities"])
                    )
                )
                for key in k
            )
            out["gdiff"] = [
                v
                for v in next(iter(k.values()))
                if next(iter(k.values())).get(v) != next(iter(before.values())).get(v)
            ][:3]
        del n, k
    for ix, hurt in enumerate([1.0, 0.50, 0.25, 0.75] if game_id >= 2026020559 else [1.0]):
        w = []
        for i, side in enumerate(("HOME", "AWAY")):
            ids = tm["expected_roster"]["players"][side]
            w.append(
                {
                    player_id: (0.5 + int(sc) / 16)
                    * ([1.0, 0.8, hurt][int(h)] if ix else 1.0)
                    for player_id, sc, h in zip(
                        ids, plan["scores"][i], plan["ill"][i], strict=True
                    )
                }
            )
        a, net, elapsed = proj(game_id, w)
        if not ix:
            assert {(p["side"], p["player_id"]) for p in players} == {
                (p["side"], p["player_id"]) for p in a["players"] if p.get("player_id")
            }
            tt = target(game_id)
            out["base"] = score(tt, tm["forecast"], players, before)
        out[("new", "inj", "soft25", "soft75")[ix]] = score(
            tt, a["forecast"], a["players"], net
        )
        out["stable" + str(ix)] = [
            digest(tm["forecast"][v]) == digest(a["forecast"][v])
            for v in (
                "regulation_outcomes",
                "team_sog",
                "team_goals",
                "score_pair",
                "shots_pair",
            )
        ]
        if cache:
            out["saves_stable" + str(ix)] = all(
                before[key]["probabilities"] == q["probabilities"]
                for key, q in net.items()
            )
        del a, net

    out["seconds"] = round(time.time() - start, 1)
    out["rss"] = int(psutil.Process().memory_info().rss / 2**20)
    return out


def check(game_id):
    plan = read("runtime/comparison/attendance.json")[str(game_id)]
    return trial(game_id, plan, game_id in (2026020476, 2026020542, 2026020564))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=6)
    parser.add_argument("--recent", action="store_true")
    args = parser.parse_args()
    matches = list(range(2026020559 if args.recent else 2026020476, 2026020567))
    output = (
        root
        / "runtime/comparison"
        / ("injury_check.json" if args.recent else "backtest.json")
    )
    data = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for row in executor.map(check, matches):
            data.append(row)
            if len(data) % 10 == 0 or len(data) == len(matches):
                print(len(data), row["g"], flush=True)
                output.write_text(json.dumps(data, indent=2), encoding="utf-8")
