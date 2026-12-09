from ice_engine.core.files import input_hash, input_path, atomic_write, digest, file_hash, json_bytes
from ice_engine.core.state import inside
from ice_engine.release_integrity import archived_identity
from ice_engine.forecast.runtime import contract as c


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(path, json_bytes(value, pretty=True))


def pinned(project, relative, expected):
    path = inside(project, relative)
    c.require(path.is_file() and file_hash(path) == expected, f"PINNED_SOURCE_MISMATCH {relative}")
    return path


def source(ref):
    return {k: ref[k] for k in ("file", "sha256")}


class Sources:
    """Строим относительные пути по хешу содержимого.
    Изменения отслеживаем по атрибутам файла."""

    def __init__(self, project):
        self.project = project.resolve()
        self.checked = {}

    def address(self, ref):
        path = input_path(inside(self.project, ref["file"]))
        info = path.stat()
        signature = (info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino)
        identity = (ref["sha256"], signature)
        if identity != self.checked.get(path):
            c.require(input_hash(path) == ref["sha256"], f"CORRUPT_ARTIFACT {ref['file']}")
            self.checked[path] = identity
        return path, identity


def available(game):
    if not game["part"]:
        return ()
    if game["personal_partition"]:
        return c.FULL_MODELS
    return ("A11",) if game["fallback"] else ("ANCHOR", "A11")


def prepared_task(index, game, sources, *, personal=True):
    """Данные до матча. Исключаем результат встречи и прогнозы PERSONAL."""
    g, part = game["game_id"], game["part"]
    c.require(part and (not personal or game["prepared_personal"]), "PREPARED_INPUT_UNAVAILABLE")
    game = {k: game[k] for k in ("game_id", "season", "date", "coordinate", "part", "fallback")}
    recipe, support = index["recipe_parts"][part], index["support"][part]
    refs = [(support, ("support",)), (recipe["direct"], ("direct",))]
    draw = index["draw"].get(part)
    rate = index["rate"] if str(g) in index["card_identity"] else None
    if draw and rate:
        refs.extend(((draw, ("issued",)), (rate, ("rates",))))
    if "training" in recipe:
        refs.extend(((recipe["training"], ("issued", "fitted")), (recipe["shape"], ("match",))))
        sources.address(recipe["source"])
        for reference in index["months"][recipe["source"]["file"]][game["date"][:7]]:
            refs.append((source(reference), tuple(reference["tables"])))
    else:
        refs.extend(((recipe["fit"], ("monthly",)), (recipe["days"][game["date"]], ("pregame",))))
    allow = {}
    for reference, tables in refs:
        name = reference["file"]
        sources.address(reference)
        allow[name] = dict(file=name, sha256=reference["sha256"],
                           tables=sorted(set(tables) | set(allow.get(name, {}).get("tables", ()))))
    # Ищем файлы по текущим путям, контрольную сумму сверяем по исходным данным
    identity = archived_identity(sources.project)
    current, stored = identity["current"], identity["stored"]
    c.require(support["descriptor"]["stage"] == current["stage"], "SUPPORT_STAGE_CHANGED")
    support = support | {"descriptor": support["descriptor"] | {"stage": stored["stage"]}}
    if "source" in recipe:
        c.require(recipe["source"] == current["source"], "SOURCE_ARCHIVE_CHANGED")
        recipe = recipe | {"source": stored["source"]}
    methods = {m: c.r11.LAWS[m] for m in c.r11.r7.METHODS}
    plan = dict(game=game, recipe=recipe, support=support, rates=rate, draw=draw, allow=allow, methods=methods,
                law_version=c.LAWS["PERSONAL"], parameter_version=c.PARAMETER, numerical_version=c.r11.NUMERICAL,
                implementation_version=c.r11.OPTIMIZED, seed=c.r11.r10.SEED, budget=c.r11.r10.BUDGET,
                b=c.r11.r10.B, tau=c.r11.r10.TAU, role_prior=c.r11.r10.ROLE_PRIOR, pregame_cutoff=game["date"])
    return plan | dict(proof=digest(plan))


def recipe_id(game):
    return digest([c.BANK_MANIFEST, game["game_id"], game["coordinate"], c.PARAMETER, c.r11.NUMERICAL])
