from contextlib import closing
from hashlib import sha256
from pathlib import Path

import numpy as np
from ice_engine.core.files import digest
from ice_engine.core.state import inside
from ice_engine.forecast.counts.shape import archive, fit_issue
from ice_engine.forecast.direct.inputs import coordinates
from ice_engine.forecast.direct.joint import JointForecast
from ice_engine.forecast.history import contract as final
from ice_engine.forecast.history.timeline import SingleArchive
from ice_engine.forecast.score import goals as c
from ice_engine.forecast.score.conditional import Forecast, assess
from ice_engine.individual.storage import read_game
from ice_engine.recovery.store import reader
from ice_engine.release_integrity import archived_identity
from ice_engine.source_archive import contract as sc
from ice_engine.team.parent import check
from ice_engine.team.partitions import documents


class Recipes:
    """Читаем входные данные процесса без доступа к результату матча."""

    def __init__(self, project, p, stack, bounds=None):
        self.p = p
        self.project = Path(project)
        self.stack = stack
        self.direct = self.open(p["direct"])
        self.daily = {}
        self.train = None
        if "training" in p:
            self.train_path = inside(self.project,p["training"]["file"])
            self.train = self.open(p["training"])
            # Читаем исходную выборку по текущему пути, сохраняя прежнюю запись
            source = p["source"]
            identity = archived_identity(self.project)
            if source == identity["stored"]["source"]:
                source = identity["current"]["source"]
            self.arch = archive(self.project, inside(self.project, source["file"]))
            self.bounds = (bounds if bounds is not None else {d["id"]:dict(grid=d["grid"], q=d["q"])
                for d in documents(inside(self.project,p["shape"]["file"]), "match")})
        else:
            self.fitted = next(documents(inside(self.project,p["fit"]["file"]), "monthly"))["time"]

    def open(self, ref):
        return self.stack.enter_context(closing(reader(inside(self.project, ref["file"]))))

    def recipe(self, f):
        game_id, day = f["game_id"], f["date"]
        direct = read_game(self.direct, "direct", game_id)
        check(direct["date"] == day and direct["coordinate"] == f["coordinate"], "R3_WRONG_DIRECT_COORDINATES")
        if self.train is not None:
            t1, fitted = fit_issue({"training":self.train_path}, day, game_id, self.train)
            arc, caps = self.arch, self.bounds[game_id]["grid"]
        else:
            if day not in self.daily:
                self.daily[day] = self.open(self.p["days"][day])
            raw = read_game(self.daily[day], "pregame", game_id)
            check(coordinates(raw) == f["coordinate"] and raw["split"] == final.OUTER
                  and raw["date"] == day, "R3_WRONG_OUTER_COORDINATES")
            arc, t1, fitted, caps = SingleArchive(raw, self.p["versions"]), raw["t1"], self.fitted, None
        return arc, t1, fitted, direct, caps

    def support(self, f):
        arc, t1, _, _, caps = self.recipe(f)
        game_id = f["game_id"]
        _, menu = arc.read_documents(game_id, sc.P0)
        keys = [s["keys"] + list(sc.RESIDUALS) for s in t1["sides"]]
        bound = self.bounds[game_id] if caps is not None else None
        return [assess(s, k) for s, k in zip(menu["flex"]["sides"], keys, strict=True)], bound

    def forecast(self, f, support, version=None, budget=None, *, compatibility=None):
        game_id = f["game_id"]
        arc, t1, fitted, direct, caps = self.recipe(f)
        model = JointForecast(arc, game_id, t1, fitted, self.p["numerical"], direct, c.GAMMA, caps)
        check(model.original.coord == f["coordinate"], "R3_RESTORED_COORDINATE_CHANGED")
        if caps is not None:
            q = sha256(np.ascontiguousarray(model.q, dtype="<f8").tobytes()).hexdigest()
            check(q == self.bounds[game_id]["q"], "R3_R2_VOLUME_HASH_CHANGED")
        check(model.a.norm[1]["tail_first_moment"] <= c.NUMERICAL["maximum_personal_first_moment"],
              "R3_PARENT_TAIL_CERTIFICATE")
        current = [assess(s, k) for s,k in zip(model.flex["sides"], model.keys, strict=True)]
        check(digest(current) == digest(support), "R3_GOAL_SUPPORT_BINDING_CHANGED")
        return Forecast(model, current, version, budget, compatibility=compatibility)
