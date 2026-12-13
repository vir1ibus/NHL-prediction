import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "engine"))


from ice_engine.core.files import atomic_write, digest, json_bytes, read_json

from config.paths import API_PORT, SITE_PORT
from services.fixtures import eligible, load_calendar, now_utc
from services.maintenance import Monitor
from services.releases import load_index, published
from services.ui_build import BUILD, build_sha


def sample(root, game_id):
    calendar = load_calendar(root)
    index = load_index(root)
    games = eligible(calendar, now_utc(), [game_id] if game_id else [])
    return [int(key) for key, game in games.items() if published(index, key, game)][:12]


def run(root, command, *, text=False):
    with Monitor() as monitor:
        with subprocess.Popen(
            [sys.executable, "-B", "-X", "utf8", *command], cwd=root,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8", errors="replace",
        ) as process:
            # Процесс распределения матчей в число рабочих не входит
            monitor.child = process
            output, errors = process.communicate()
    report = dict(status="PASS" if process.returncode == 0 else "FAIL", **monitor.metrics())
    if text or process.returncode:
        report["output"] = (output + "\n" + errors).strip()[-2000:]
    else:
        report["result"] = json.loads(output)
    return report


def _site_get(http, port, endpoint):
    with http.open(f"http://127.0.0.1:{port}{endpoint}", timeout=20) as handle:
        return handle.read()


def site(root, fixtures):
    http = build_opener(ProxyHandler({}))

    if _site_get(http, SITE_PORT, "/_stcore/health").strip() != b"ok":
        raise ValueError("Интерфейс недоступен")
    status = json.loads(_site_get(http, API_PORT, "/health"))["data"]
    if not status["historical_serving_ready"] or status["interface_source_sha256"] != build_sha(root):
        raise ValueError("Версия API не совпадает с проверяемой сборкой")
    versions = {}
    for game_id, version in fixtures.items():
        doc = json.loads(_site_get(http, API_PORT, f"/api/match-centre/releases/{game_id}?view=overview"))["data"]
        if doc["release_id"] != version:
            raise ValueError(f"Другая версия матча {game_id}")
        versions[game_id] = version
    return dict(status="PASS", releases=versions)


def _record_check(steps, name, action):
    start = time.monotonic()
    try:
        entry = action()
    except Exception as exc:
        entry = {"status": "FAIL", "error": f"{type(exc).__name__}: {exc}"}
    entry.setdefault("seconds", round(time.monotonic() - start, 3))
    steps[name] = entry
    print(name, entry["status"], entry["seconds"], file=sys.stderr, flush=True)
    return entry.get("result") or {}


def _replay_check(root, game_id, report):
    games = sample(root, game_id)
    if not games:
        return dict(status="NOT RUN", reason="Нет предстоящих матчей с опубликованным прогнозом")
    report["sample"] = games
    command = ["-m", "services.refresh", "--replay", "--workers", "12"]
    for gid in games:
        command.extend(["--game-id", str(gid)])
    return run(root, command)


def check(root, *, deep=False, game_id=None):
    started = datetime.now(timezone.utc)
    steps = {}
    report = dict(build=BUILD, code=build_sha(root), started=started.isoformat(), deep=deep, steps=steps)

    _record_check(steps, "tests", lambda: run(root, ["-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py"], text=True))
    verified = _record_check(steps, "storage", lambda: run(root, ["-m", "services.pipeline.verify", *(["--deep"] if deep else [])]))
    _record_check(steps, "sections", lambda: run(root, ["tests/integration/check_sections.py"]))
    _record_check(steps, "models", lambda: run(root, ["tests/integration/check_evidence.py"]))
    _record_check(steps, "moneypuck", lambda: run(root, ["tests/integration/check_money_results.py"]))
    plan = _record_check(steps, "plan", lambda: run(root, ["-m", "services.refresh", "--plan"]))
    report["model"] = plan.get("model")
    ledger = root / "runtime/maintenance/compute/forecast-inputs.json"
    if ledger.exists() and plan:
        report["inputs"] = digest(read_json(ledger))

    replay = partial(_replay_check, root, game_id, report)

    comparisons = _record_check(steps, "replay", replay)
    versions = {}
    for gid, row in verified.get("checks", {}).items():
        if isinstance(row, str):
            versions[gid] = row
        elif isinstance(row, dict) and row.get("release_id"):
            versions[gid] = row["release_id"]
    versions.update({gid: row["release_id"] for gid, row in comparisons.get("results", {}).items()})
    _record_check(steps, "site", lambda: site(root, versions))
    report["finished"] = datetime.now(timezone.utc).isoformat()
    report["status"] = next((state for state in ("FAIL", "NOT RUN")
                             if any(step["status"] == state for step in steps.values())), "PASS")
    path = root / "runtime/logs" / ("check-" + started.strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    path.parent.mkdir(exist_ok=True)
    atomic_write(path, json_bytes(report, pretty=True))
    summary = {k: v["status"] for k, v in steps.items()}
    print(json.dumps(dict(status=report["status"], checks=summary, report=str(path)), ensure_ascii=False))
    return int(report["status"] == "FAIL")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--deep", action="store_true")
    parser.add_argument("--game-id", type=int)
    args = parser.parse_args()
    raise SystemExit(check(ROOT, deep=args.deep, game_id=args.game_id))
