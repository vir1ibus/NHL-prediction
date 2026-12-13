import argparse
import gzip
import json
import sqlite3
import subprocess
import sys
from contextlib import closing
from functools import partial
from hashlib import file_digest, sha256
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "engine")]


from app.backend.database import connect, signatures
from config.paths import CALENDAR
from engine.goalies.serving import view as goalkeeper
from ice_engine.core.files import digest, file_hash, read_json
from ice_engine.core.state import TABLES, inside
from ice_engine.forecast.runtime.cli import installed_runtime
from ice_engine.forecast.runtime.service import Serving
from ice_engine.release_integrity import archived_identity
from services.match_centre import MatchCentre
from services.results import observations
from services.ui_build import BUILD, build_sha

PIN = "bf3969cfeb9e2e5899b5e499194b427946a3be21f9ef2b02ab6c2d6d99f199c2"
EXPECTED = dict(home_win=0.4658620310723272, draw=0.22731836772091402, away_win=0.30681960120675833)


def require(ok, label):
    if not ok:
        raise ValueError(f"Ошибка проверки {label}")


def control(centre, reader):
    checks = {}
    fixtures = {2026020497: ("REG", [3,0], [3,0]), 2026020495: ("OT", [4,4], [5,4]),
                2026020482: ("SO", [1,1], [1,2])}
    for game_id, (end, regulation, final) in fixtures.items():
        doc = observations(ROOT, game_id, reader.calendar)
        game = reader.calendar["games"][str(game_id)]["game"]
        require(doc["completion"] == end and doc["teams"]["goals"] == regulation and
                game["final_score"] == final and not doc["known_fact_used_for_forecast"], game_id)
        checks[game_id] = dict(completion=end, regulation=regulation, final=final, shots=doc["teams"]["shots"])
        if game_id == 2026020497:
            require(doc["teams"]["shots"] == [21,30], "Броски за три периода")
            require(any(r["player_id"] == 8480027 and r["shots"] == 2 for r in doc["players"]), "Robertson")
            require(any(r["player_id"] == 8479979 and r["saves"] == 30 for r in doc["goalies"]), "Oettinger")
            summary = centre.release(game_id, view="overview")
            require(summary["release_id"] == PIN and summary["probabilities"] == EXPECTED and
                    summary["context"]["origin"] == "LIVE_PREMATCH", "Dallas – Toronto")
            row = centre.release(game_id, version=PIN, player_id=8480027, side="HOME", metric="shots")
            r1 = goalkeeper(ROOT, game_id, PIN, "player", reader=reader, side="HOME", player_id=8479979, metric="saves")
            require(row and row["release_id"] == PIN and r1 and r1["release_id"] == PIN, "PERSONAL + R1")
            checks[game_id].update(release_id=PIN, probabilities=EXPECTED, robertson_shots=2, oettinger_saves=30)
    for game_id in (2010020269, 2012020707):
        require(centre.release(game_id, view="summary") is None, game_id)
        checks[game_id] = None
    for game_id in (2006020001, 2023020001):
        row = centre.release(game_id, view="overview")
        require(row["context"]["origin"] == "HISTORICAL_RECONSTRUCTION" and row["issued_at"] is None, game_id)
        checks[game_id] = row["release_id"]
    return checks


def table_references(value):
    if isinstance(value, dict):
        path = value.get("file")
        if isinstance(path, str) and path.startswith(("artifacts/", "models/parameters/")) and "sha256" in value:
            yield path, value["sha256"]
        for item in value.values():
            yield from table_references(item)
    elif isinstance(value, list):
        for item in value:
            yield from table_references(item)


def _verify_references(checked, root, directory, tables, value):
    for name, checksum in table_references(value):
        if (name, checksum) in checked:
            continue
        path = inside(root, name)
        key = path.relative_to(directory).as_posix()
        require(tables.get(key) == checksum, name)
        checked.add((name, checksum))


# Сверяем архивные ссылки с рабочими путями,
# сохраняя исходную квитанцию
def verify_layout(root, deep):
    config = read_json(root / "config/integrity.json")
    current = {path.relative_to(root).as_posix() for path in (root / "engine/ice_engine").rglob("*.py")}
    require(current == {p for p in config["current"] if p.endswith(".py")}, "Состав расчётного пакета")
    for path in [root / "Dockerfile", root / ".dockerignore", root / "docker-compose.yml",
                 *sorted((root / "config").glob("*.json"))]:
        content = path.read_text(encoding="utf-8-sig")
        require(not any(term in content for term in ("nhl_recon", "artifacts/vkr_recon_v1/",
                                                     "services.joint_compute")), path.name)
    runtime = Serving(root, installed_runtime(root)[1])
    archived_identity(root)
    check = subprocess.run(
        [sys.executable, "-B", "-c",
         "import sys; sys.path.insert(0, 'engine'); from services.forecast_job import main, project_approved"],
        cwd=root, capture_output=True, timeout=90,
    )
    require(check.returncode == 0, check.stderr.decode("utf-8", errors="replace")[-800:])
    tables = config["tables"]
    directory = root / TABLES
    for key, expected in tables.items():
        path = inside(root, directory / key)
        require(path.is_relative_to(directory) and path.is_file(), key)
        if deep:
            require(file_hash(path) == expected, key)
    index = inside(root, directory / "upcoming_joint_r2/index.sqlite")
    with closing(sqlite3.connect(index.as_uri() + "?mode=ro", uri=True)) as db:
        for relative, expected in db.execute("SELECT path,sha256 FROM committed"):
            path = inside(root, index.parent / relative)
            require(path.is_relative_to(index.parent) and path.is_file(), relative)
            if deep:
                require(file_hash(path) == expected, relative)
    checked = set()

    references = partial(_verify_references, checked, root, directory, tables)

    references(runtime.index)
    total = 0
    folder = root / "data/forecasts/upcoming/detail_inputs/historical_inputs"
    if deep:
        for path in folder.iterdir():
            if not path.name.endswith((".json", ".json.gz")):
                continue
            raw = path.read_bytes()
            if path.suffix == ".gz":
                raw = gzip.decompress(raw)
            require(sha256(raw).hexdigest() == path.name.split(".")[0], path.name)
            data = json.loads(raw)
            task = data["task"]
            require(digest({k: v for k, v in task.items() if k != "proof"}) == task["proof"], path.name)
            references(data)
            total += 1
        require(total > 0, "Архив предматчевых данных")
    return dict(code_files=len(current), model_files=len(tables) + 1, references=len(checked),
                archived_inputs=total if deep else None, worker_import=True)


def verify(deep):
    centre = MatchCentre(SimpleNamespace(project=ROOT, calendar={}))
    reader = centre._reader()
    result = dict(build=BUILD, code=build_sha(ROOT), checks=control(centre, reader), deep=deep,
                  layout=verify_layout(ROOT, deep))
    versions = {}
    for game_id, entry in reader.index["games"].items():
        keys = [entry["jobs"][key] for key in entry.get("published", [])
                if entry["jobs"][key]["kind"] == "detail" and not entry["jobs"][key].get("rollback_only")]
        if not keys:
            continue
        require(len(keys) == 1, game_id)
        versions[int(game_id)] = keys[0]["receipt"]["release_id"]
    with closing(connect(ROOT)) as db:
        seen = set(db.execute("SELECT game_id,version,part FROM forecasts WHERE kind='live' AND "
                              "part IN ('card','summary','meta','team','roster')"))
        for game_id, version in versions.items():
            require(all((game_id,version,part) in seen for part in ("card","summary","meta","team","roster")), game_id)
        require(versions.get(2026020497) == PIN, "Предматчевый выпуск")
        result["active_personal"] = len(versions)
        if deep:
            # Если SQLite поддерживает отображение файла в память,
            # читаем через него большие страницы базы
            db.execute("PRAGMA mmap_size = 1073741824")
            require(db.execute("PRAGMA quick_check").fetchall() == [("ok",)], "SQLite")
            counts = {}
            for kind, part, expected, raw in db.execute("SELECT kind,part,sha256,payload FROM forecasts"):
                require(sha256(raw).hexdigest() == expected, (kind, part, expected))
                counts[kind] = counts.get(kind, 0) + 1
            result["rows"] = counts
    with closing(connect(ROOT)) as db:
        for kind in ("personal", "goalies", "history"):
            if kind == "history":
                with closing(sqlite3.connect((ROOT / CALENDAR).as_uri() + "?mode=ro", uri=True)) as calendar:
                    expected = {(game_id, key): json.loads(body)["sha256"] for game_id, key, body in
                                calendar.execute("SELECT gid,release_id,receipt FROM releases")}
            else:
                entries = json.loads((ROOT / "data/forecasts" / kind / "index.json").read_bytes())
                expected = {(int(game_id), key): checksum for game_id, (key, checksum) in entries.items()}
            result[kind] = len(expected)
            if deep:
                saved = {}
                for game_id, key, checksum, data in db.execute(
                        "SELECT game_id,version,sha256,payload FROM forecasts WHERE kind=? AND part='receipt'", (kind,)):
                    require(sha256(data).hexdigest() == checksum, (kind, game_id, key))
                    saved[game_id, key] = json.loads(data)["sha256"]
                require(expected.items() <= saved.items(), f"Квитанции архива {kind}")
                ready = set(db.execute("SELECT game_id,version FROM forecasts WHERE kind=? AND part='meta'", (kind,)))
                require(expected.keys() <= ready, f"Неполный архив {kind}")
    manifest = ROOT / "config/manifest.json"
    require(manifest.is_file(), "Нет манифеста сборки")
    spec = json.loads(manifest.read_bytes())
    require(spec["code"] == result["code"], "Версия приложения")
    for record in spec["sealed"]:
        path = (ROOT / record["path"]).resolve()
        require(path.is_relative_to(ROOT), "Путь из манифеста")
        with path.open("rb") as stream:
            require(file_digest(stream, "sha256").hexdigest() == record["sha256"], record["path"])
    return result | dict(status="PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--deep", action="store_true")
    print(json.dumps(verify(parser.parse_args().deep), ensure_ascii=False))
