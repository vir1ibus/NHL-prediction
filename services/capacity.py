from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from threading import Lock
from time import monotonic

import psutil

from ice_engine.core.files import atomic_write, json_bytes, read_json

from .releases import load_index
from .fixtures import classify
from .fixtures import instant
from .fixtures import load_calendar
from .fixtures import now_utc

DIRECTORY = "data/forecasts/upcoming/capacity"
LEGACY = "docs/ice_edge/joint_forecast_r2/service"
MAX_PROCESSES = 20
MEMORY_LIMIT = 16 * 1024**3
SYSTEM_RESERVE = 2 * 1024**3
CHILD_ALLOWANCE = 768 * 1024**2
LIVE_SLOTS = 8
HISTORY_SLOTS = 8
_access = Lock()
_last_sample = {}


@contextmanager
def track(project, role, *, child_capacity=0):
    process = psutil.Process()
    root = project / DIRECTORY / "participants"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{process.pid}-{role}.json"
    atomic_write(path, json_bytes(dict(pid=process.pid, started=process.create_time(),
                                      role=role, child_capacity=child_capacity)))
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def _roots(project):
    roots, unmeasured = {}, set()
    for path in (project / DIRECTORY / "participants").glob("*.json"):
        try:
            data = read_json(path)
            process = psutil.Process(data["pid"])
            if process.create_time() == data["started"]:
                roots[process.pid] = process, data["role"], data["child_capacity"]
        except psutil.AccessDenied:
            unmeasured.add(path.stem)
        except (OSError, KeyError, ValueError, psutil.NoSuchProcess):
            continue
    for filename, role, command, children in (("forecast", "live", "worker", LIVE_SLOTS),
                                               ("history", "history", "backfill", 0)):
        try:
            player_id = int((project / LEGACY / f"{filename}.pid").read_text(encoding="utf-8-sig"))
            if player_id in roots:
                continue
            process = psutil.Process(player_id)
            args = process.cmdline()
            if command in args and any(Path(arg).name == "upcoming.py" for arg in args):
                if Path(process.cwd()).resolve() != project:
                    continue
                roots[player_id] = process, role, children
        except psutil.AccessDenied:
            unmeasured.add(role)
        except (OSError, ValueError, psutil.NoSuchProcess):
            continue
    process = psutil.Process()
    if process.pid not in roots:
        roots[process.pid] = process, "operator", 0
    return roots, unmeasured


def sample(project, *, cached=False):
    project = project.resolve()
    with _access:
        prior = _last_sample.get(project)
        measured_at = monotonic()
        if cached and prior and measured_at - prior[0] < .6:
            return prior[1]
        roots, unmeasured = _roots(project)
        processes, by_role, cpu, projected = {}, {}, 0., 0
        for root, role, child_capacity in roots.values():
            try:
                members = [root, *root.children(recursive=True)]
            except psutil.AccessDenied:
                unmeasured.add(role)
                continue
            except psutil.NoSuchProcess:
                continue
            selected = []
            for process in members:
                try:
                    if process.pid in processes or (process != root and not process.name().lower().startswith("python")):
                        continue
                    info = process.memory_info()
                    times = process.cpu_times()
                    processes[process.pid] = info.rss
                    cpu += times.user + times.system
                    selected.append(process.pid)
                except psutil.AccessDenied:
                    unmeasured.add(role)
                except psutil.NoSuchProcess:
                    continue
            if selected:
                remaining = max(0, child_capacity - len(selected) + 1)
                projected += remaining
                group = by_role.setdefault(role, {"roots": [], "workers": 0, "rss_bytes": 0})
                group["roots"].append(root.pid)
                group["workers"] += len(selected) - 1
                group["rss_bytes"] += sum(processes[player_id] for player_id in selected)
        state = dict(at=now_utc().isoformat(), processes=len(processes), rss_bytes=sum(processes.values()),
                     system_available_bytes=psutil.virtual_memory().available, cpu_seconds=cpu,
                     reserved_process_slots=projected, roles=by_role, unmeasured=sorted(unmeasured))
        _last_sample[project] = measured_at, state
        return state


def history_plan(project, *, at=None):
    at = at or now_utc()
    state = sample(project)
    headroom = min(MEMORY_LIMIT - state["rss_bytes"], state["system_available_bytes"] - SYSTEM_RESERVE)
    slots = max(0, min(HISTORY_SLOTS, MAX_PROCESSES - state["processes"] - state["reserved_process_slots"],
                       int(headroom / CHILD_ALLOWANCE), max(1, (psutil.cpu_count() or 2) - 2)))
    if state["unmeasured"]:
        slots = min(1, slots)
    calendar, index = load_calendar(project), load_index(project)["games"]
    urgent = later = 0
    for game_id, row in calendar["games"].items():
        game = row["game"]
        if game["game_type"] != 2 or classify(game, at) != "ELIGIBLE":
            continue
        entry = index.get(game_id, {})
        job = entry.get("jobs", {}).get(entry.get("target", {}).get("detail"), {})
        if job.get("status") in ("published", "blocked", "deferred"):
            continue
        if instant(game["start_time_utc"]) <= at + timedelta(hours=48):
            urgent += 1
        else:
            later += 1
    if urgent:
        slots = 0
    elif later or state["roles"].get("live", {}).get("workers"):
        slots = min(slots, 1)
    return state | {"historical_slots": slots, "runnable_nearby": urgent, "runnable_later": later}
