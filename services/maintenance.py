import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))

import psutil

from ice_engine.sources import moneypuck as mp
from ice_engine.core.files import atomic_write, digest, file_hash, json_bytes, read_json, state_lock, utc_now
from ice_engine.sources.moneypuck import build_season_games
from ice_engine.sources.moneypuck import sync

from . import fixtures as calendar
from . import results
from . import moneypuck
from . import players


MSK = timezone(timedelta(hours=3), "MSK")
FOLDER = Path("runtime/maintenance")
INTERVAL = timedelta(minutes=15)


def now():
    return datetime.now(MSK)


def _read(path):
    return read_json(path) if path.exists() else {}


# Расписание по московскому времени

# Определяем дату последнего планового обучения по московскому времени
def sunday(t):
    day = t.astimezone(MSK)
    slot = day.replace(hour=16, minute=30, second=0, microsecond=0)
    slot -= timedelta(days=(day.weekday() + 1) % 7)
    return slot if slot <= day else slot - timedelta(weeks=1)


# Повторяем пропущенное обучение до успешного завершения
def weekly_due(t, schedule):
    slot = sunday(t)
    started = datetime.fromisoformat(schedule["first_start"])
    if slot < started and slot.date() != started.astimezone(MSK).date():
        return None
    return slot if schedule.get("completed_week", "") < slot.isoformat() else None


def money_slot(t):
    return t.astimezone(MSK).replace(minute=0, second=0, microsecond=0)


# Время последней проверки определяем по ответу источника
def money_checked(t, schedule, *, since=None):
    checked = calendar.instant(schedule.get("publisher_checked"))
    return checked is not None and money_slot(since or t) <= checked <= t


# Проверка источников

# При сравнении данных исключаем время проверки и сетевые заголовки
def source_key(project):
    directory = project / "data"
    games = calendar.load_calendar(project)["games"]
    rosters = _read(project / players.STORE / "rosters.json")
    facts = _read(project / "runtime/maintenance/mp_teams.json")
    money = _read(directory / "moneypuck/current.json").get("seasons", {})
    return digest({
        # Результаты прошлого игрового дня доступны после полуночи
        # по времени лиги
        "league_day": now().astimezone(calendar.LEAGUE_ZONE).date().isoformat(),
        "model": _read(project / "runtime/training/active.json"),
        "fixtures": {k: (calendar.revision(g), g.get("state"), g.get("last_period_type"),
                         g.get("final_score"), g.get("actual_start_time_utc"))
                     for k, row in games.items() if (g := row["game"]).get("game_type") == 2},
        "clubs": {k: v.get("players_sha256") for k, v in rosters.items()},
        "facts": facts,
        "money": {year: {k: v["sha256"] for k, v in x["files"].items()} for year, x in money.items()},
        "history": {year: {k: v.get("signature") for k, v in calendar.load(project, int(year))["games"].items()}
                    for year in money},
    })


def schedule_update(project):
    info = moneypuck.refresh(project)
    if not info.get("complete"):
        raise ValueError(f"Incomplete schedule, errors={len(info.get('errors', {}))}, "
                         f"conflicts={len(info.get('conflicts', {}))}")
    return {k: info[k] for k in ("snapshot_sha256", "last_successful_at")}


def calendar_age(project):
    coverage = calendar.load_calendar(project).get("coverage", {})
    stamp = calendar.instant(coverage.get("last_successful_at"))
    return (now() - stamp).total_seconds() if stamp else float("inf")


def history(project):
    rows = moneypuck.refresh_history(project)
    if rows["errors"]:
        raise ValueError(f"Unverified fixture history: {len(rows['errors'])}")
    return dict(season=rows["season"], count=len(rows["games"]))


def clubs(project):
    games = calendar.load_calendar(project)
    result = players.refresh_rosters(project, games)
    at = now()
    required = {game[s] for row in games["games"].values()
                if calendar.classify(game := row["game"], at) == "ELIGIBLE" and game["team_resolution"] == "known"
                for s in ("home", "away")}
    missing = [k for k in required if result.get(k, {}).get("last_error") or not result.get(k, {}).get("players")]
    if missing:
        raise ValueError(f"Не удалось собрать составы по данным MoneyPuck: {sorted(missing)}")
    return dict(teams=len(required))


# Раз в сутки проверяем прошлые сезоны на изменения,
# сохраняя местные копии
def due_money_seasons(data, t, force):
    for year, source in data["seasons"].items():
        if int(year) == data["latest_season"] or source.get("source") == "local":
            continue
        checked = calendar.instant(source["checked_at"])
        if force or not checked or t - checked >= timedelta(days=1):
            yield int(year)


def archive_money(project, year):
    result = sync(project, season=year, min_age_hours=0)
    return dict(season=year, checked_at=result["checked_at"], status=result["status"],
                changed=result.get("changed", []))


def money(project, schedule, t, force):
    if force or not money_checked(t, schedule):
        result = sync(project, min_age_hours=0)
        checked = calendar.instant(result["checked_at"])
        if result["status"] == "fresh" or checked is None or checked < money_slot(t):
            raise ValueError("MoneyPuck hourly check did not reach the publisher")
        schedule.pop("checked_day", None)
        schedule["money_poll"] = t.astimezone(MSK).isoformat()
        schedule["publisher_checked"] = result["checked_at"]
        schedule["next_money_check"] = (money_slot(checked) + timedelta(hours=1)).isoformat()
        return dict(status=result["status"], checked_at=result["checked_at"], season=result["season"],
                    changed=result.get("changed", []))
    summary = snapshot(project)
    return dict(status="cached", checked_at=summary["checked_at"], season=summary["season"])



# Обновление календаря во время длительных расчётов
# Перед публикацией проверяем актуальность расписания для каждой порции матчей
def process(project, command, *, monitor, keep_calendar=False, replay_run=None):
    if "--force" in command and command[1] == "services.refresh":
        # Для повтора берём прежние данные.
        # Перед публикацией проверяем их актуальность
        stamp = calendar.instant(snapshot(project)["checked_at"])
        if not stamp or not timedelta(0) <= now() - stamp <= timedelta(hours=6):
            raise ValueError("MONEYPUCK_CHECK_REQUIRED")
        if not 0 <= calendar_age(project) <= 17 * 60:
            raise ValueError("SCHEDULE_CHECK_REQUIRED")
    env = os.environ | {name: "1" for name in (
        "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
        "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS")}
    # Плановым задачам не передаём идентификатор другой проверки
    env.pop("ICE_EDGE_REPLAY_RUN", None)
    if replay_run and "--force" in command and command[1] == "services.refresh":
        env["ICE_EDGE_REPLAY_RUN"] = replay_run
    argv = [sys.executable, "-B", "-X", "utf8", "-u", *command]
    with subprocess.Popen(argv, cwd=project, env=env, stdout=subprocess.PIPE, encoding="utf-8") as child:
        monitor.child = child
        try:
            while True:
                delay = None
                if keep_calendar:
                    delay = max(60, 14 * 60 - calendar_age(project))
                try:
                    output, _ = child.communicate(timeout=delay)
                    print(output, end="", flush=True)
                    if child.returncode:
                        # Причину сбоя пишем в журнал планировщика
                        try:
                            detail = json.loads(output.strip().splitlines()[-1])
                        except (IndexError, ValueError):
                            detail = {}
                        reason = ""
                        if isinstance(detail, dict):
                            reason = detail.get("error") or detail.get("reason") or ""
                            if not reason and isinstance(detail.get("errors"), dict):
                                reason = str(list(detail["errors"].items())[:3])
                        raise RuntimeError(f"{command[1]} exited with code {child.returncode} {reason}".strip()[:650])
                    result = receipt(project, command, output)
                    if "ICE_EDGE_REPLAY_RUN" in env:
                        result["run"] = replay_run
                    return result
                except subprocess.TimeoutExpired:
                    for op in (schedule_update,):
                        try:
                            op(project)
                        except Exception as exc:
                            print(f"{op.__name__}: {exc}", file=sys.stderr, flush=True)
        except BaseException:
            terminate(child)
            raise


# Проверяем результат даже при успешном завершении процесса
def receipt(project, cmd, output):
    result = {"command": cmd, "exit_code": 0}
    if cmd[0] != "-m":
        return result
    data = json.loads(output.strip().splitlines()[-1])
    if cmd[1] == "services.weekly_training":
        path = (project / data["report"]).resolve()
        if not path.is_relative_to(project.resolve()) or file_hash(path) != data["sha256"]:
            raise ValueError("WEEKLY_REPORT_MISMATCH")
        allowed = {"SMOKE"} if "--smoke" in cmd else {"REVIEW", "REJECTED"}
        detail = read_json(path)
        if (data.get("state") not in allowed or not data.get("run")
                or detail.get("run") != data["run"] or detail.get("state") != data["state"]):
            raise ValueError("WEEKLY_INCOMPLETE")
        return result | {k: data[k] for k in ("run", "state", "report", "sha256")}
    if data.get("ok") is not True:
        raise ValueError("FORECAST_INCOMPLETE")
    if "--replay" in cmd:
        game_id = cmd[cmd.index("--game-id") + 1]
        if data.get("mode") != "replay" or data.get("published") != 0 or not data["results"][game_id]["ok"]:
            raise ValueError("REPLAY_INCOMPLETE")
        result["game_id"] = game_id
    elif data.get("mode") != "apply" or ("--force" in cmd and data.get("published") != 1):
        raise ValueError("PUBLISH_INCOMPLETE")
    elif "--force" in cmd:
        game_id = cmd[cmd.index("--game-id") + 1]
        result.update(game_id=game_id, release_id=data["releases"][game_id])
    elif type(data.get("published")) is not int or data.get("pending") != data["published"]:
        raise ValueError("PUBLISH_PARTIAL")
    return result | {k: data.get(k) for k in ("mode", "worker_limit", "workers", "eligible", "pending", "published")}


class Run:
    def __init__(self, project, operation):
        self.project = project
        self.directory = project / FOLDER
        self.schedule = _read(self.directory / "schedule.json")
        self.report = dict(command=operation, started=now().isoformat(), steps=[], status="RUNNING")

    def save(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        atomic_write(self.directory / "schedule.json", json_bytes(self.schedule, pretty=True))
        atomic_write(self.directory / "latest.json", json_bytes(self.report, pretty=True))

    def step(self, name, job, *args, optional=False, **kwargs):
        entry = dict(name=name, started=now().isoformat(), status="RUNNING", optional=optional)
        self.report["steps"].append(entry)
        self.save()
        meter = Monitor()
        try:
            with meter:
                if job is process:
                    kwargs["monitor"] = meter
                entry["result"] = job(self.project, *args, **kwargs)
                partial = name == "facts" and entry["result"].get("pending")
                entry["status"] = "PARTIAL" if partial else "PASS"
        except Exception as exc:
            entry.update(status="FAIL", error=f"{type(exc).__name__}: {str(exc)[:500]}")
        entry["resources"] = meter.metrics()
        entry["seconds"] = entry["resources"]["seconds"]
        log(self.project, self.report["command"], entry)
        self.save()
        return entry["status"] == "PASS"

    def finish(self):
        errors = [s for s in self.report["steps"] if s["status"] != "PASS"]
        rc = int(any(not x["optional"] for x in errors))
        self.report.update(status="FAIL" if rc else "PARTIAL" if errors else "PASS", finished=now().isoformat())
        self.save()
        with (self.directory / "history.jsonl").open("ab") as stream:
            stream.write(json_bytes(self.report) + b"\n")
        print(json.dumps(self.report, ensure_ascii=False), flush=True)
        return rc

    def update(self, *, force=False):
        # Перед расчётом обновляем расписание и сведения о травмах
        moneypuck_ok = self.step("moneypuck", money, self.schedule, now(), force)
        # При недоступности одного источника продолжаем проверку остальных
        if moneypuck_ok and self.report["steps"][-1]["result"].get("status") != "cached":
            self.step("injuries", moneypuck.update_injuries, optional=True)
        current = self.step("schedule", schedule_update)
        recent = self.step("season_calendar", history)
        manifest = self.project / "data/moneypuck/current.json"
        if moneypuck_ok:
            for year in due_money_seasons(read_json(manifest), now(), force):
                self.step(f"archive_{year}", archive_money, year, optional=True)
        # Если MoneyPuck недоступен, берём последнюю сохранённую выгрузку
        imported = manifest.is_file() and self.step("money_results", results.refresh)
        if imported:
            imported = self.step("facts", moneypuck.supplement)
        # Учитываем новые протоколы MoneyPuck при текущем обновлении
        rosters = self.step("rosters", clubs)
        self.step("activity", process, ["upcoming.py", "activity", "--once"], optional=True)
        self.step("player_facts", process, ["upcoming.py", "player-index", "--phase", "facts"], optional=True)
        if current and calendar_age(self.project) > 14 * 60:
            current = self.step("schedule_recheck", schedule_update)
        return moneypuck_ok and recent and rosters and current and imported

    def compute(self, args, *, train, slot=None):
        selected = args.game_id is not None
        replay_run = None
        if train:
            cmd = ["-m", "services.weekly_training"]
            if selected:
                cmd.append("--smoke")
            if not self.step("training", process, cmd, keep_calendar=not args.local):
                self.report["forecast"] = "NOT_RUN_TRAINING_FAILED"
                return
            # После пробного обучения модель автоматически не меняем
            state = self.report["steps"][-1]["result"].get("state")
            self.report["activation"] = "SMOKE_ONLY" if selected else (
                "REQUIRES_APPROVAL" if state == "REVIEW" else "REJECTED")
            # В ограниченном выпуске используем переобученный DIRECT
            # и проверяем точное совпадение весов
            if selected and (not args.local or args.publish):
                replay_run = self.report["steps"][-1]["result"]["run"]
                self.report["direct_replay_run"] = replay_run
            if slot:
                # До публикации отмечаем завершение обучения,
                # чтобы сохранить этот статус при сбое прогноза
                self.schedule["completed_week"] = slot.isoformat()
                self.schedule["pending_refresh"] = True
                self.save()
        cmd = ["-m", "services.refresh", "--workers", str(args.workers)]
        active = _read(self.project / "runtime/training/active.json")
        self.report["forecast_model"] = active.get("run") or "BASELINE"
        if args.command == "daemon":
            # В фоне учитываем изменения с момента первого снимка календаря
            cmd.append("--new-only")
        if selected:
            cmd += ["--game-id", str(args.game_id), "--replay" if args.local and not args.publish else "--force"]
        replay = "--replay" in cmd
        if not self.step("replay" if replay else "refresh", process, cmd,
                         keep_calendar=not args.local, replay_run=replay_run):
            self.report["forecast"] = "FAILED"
            return
        if not selected:
            self.schedule["last_inputs"] = self.report["inputs"]
            self.schedule.pop("pending_refresh", None)
        if replay:
            self.report["forecast"] = "REPLAY_ONLY"
        elif self.report["steps"][-1]["result"].get("published"):
            self.report["forecast"] = "PUBLISHED"
            self.step("player_forecasts", process, ["upcoming.py", "player-index", "--phase", "future"],
                      optional=True)
        else:
            self.report["forecast"] = "NO_PENDING_GAMES"

    def execute(self, args, *, startup=False):
        daemon = args.command == "daemon"
        cycle_time = now()
        if daemon:
            self.schedule.setdefault("first_start", cycle_time.isoformat())
            if "last_inputs" not in self.schedule:
                self.schedule["last_inputs"] = source_key(self.project)
        # На время обучения или публикации приостанавливаем замену данных.
        # Перед запуском дочерней задачи освобождаем блокировку,
        # чтобы задача могла получить её сама
        with state_lock(self.directory / "compute", wait=False):
            if args.command == "import-csv":
                if self.step("import", import_csv, args.source, args.season):
                    if self.step("money_results", results.refresh):
                        self.step("facts", moneypuck.supplement, fetch=False)
                return self.finish()
            ready = (self.step("local_csv", snapshot, rebuild=True) if args.local
                     else self.update(force=not daemon))
        if args.command == "update" and not args.refresh:
            return self.finish()
        if not ready:
            self.report["forecast"] = "NOT_RUN_INPUT_ERROR"
            return self.finish()
        self.report["inputs"] = key = source_key(self.project)
        if daemon:
            slot = weekly_due(cycle_time, self.schedule)
            # При запуске сайта обновляем только данные
            if startup:
                self.report["forecast"] = "SKIP_STARTUP"
            elif slot and not money_checked(now(), self.schedule, since=slot):
                self.report["forecast"] = "WAIT_MONEYPUCK"
            elif slot or self.schedule.get("pending_refresh") or self.schedule["last_inputs"] != key:
                self.compute(args, train=bool(slot), slot=slot)
            else:
                self.report["forecast"] = "SKIP_UNCHANGED"
        else:
            self.compute(args, train=args.command == "cycle")
        return self.finish()


# Блокировка ручного обновления на время фонового расчёта
def run(project, args, *, startup=False):
    with state_lock(project / FOLDER / "cycle", wait=False):
        return Run(project, args.command).execute(args, startup=startup)


# Блокировка повторного запуска планировщика до его остановки
def daemon(project, args):
    with state_lock(project / FOLDER / "daemon", wait=False):
        startup = True
        while True:
            started = now()
            try:
                rc = run(project, args, startup=startup)
                startup = False
            except Exception as exc:
                rc = 1
                print(f"Maintenance paused: {exc}", flush=True, file=sys.stderr)
            t = now()
            # После долгого расчёта выполняем пропущенную проверку
            # или обучение
            if not rc and (started < money_slot(t) or started < sunday(t)):
                continue
            quarter = t.replace(minute=t.minute // 15 * 15, second=0, microsecond=0) + INTERVAL
            wait = (quarter - t).total_seconds()
            time.sleep(min(wait, 60 if rc else INTERVAL.total_seconds()))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Обновление данных, обучение и выпуск прогнозов ICE / EDGE")
    subs = parser.add_subparsers(dest="command", required=True)
    subs.add_parser("status", help="Последние результаты и недельное расписание")
    imp = subs.add_parser("import-csv", help="Импорт локальной сезонной поставки MoneyPuck")
    imp.add_argument("--source", type=Path, required=True)
    imp.add_argument("--season", type=int, required=True)
    update = subs.add_parser("update", help="Разовое обновление данных без обучения")
    update.add_argument("--refresh", action="store_true", help="Пересчитать затронутые матчи после обновления")
    update.add_argument("--workers", type=int, choices=range(1, 13), default=12)
    for action in ("cycle", "daemon"):
        sub = subs.add_parser(action, help="Один полный цикл" if action == "cycle" else "Фоновый планировщик")
        sub.add_argument("--workers", type=int, choices=range(1, 13), default=12)
        if action == "cycle":
            sub.add_argument("--game-id", type=int, help="Ограниченная проверка обучения и один прогноз")
            sub.add_argument("--local", action="store_true", help="Из импортированных CSV, без сети")
            sub.add_argument("--publish", action="store_true", help="Выпустить прогноз после проверки свежести")
    parser.set_defaults(local=False, publish=False, game_id=None)
    args = parser.parse_args(argv)
    if args.command == "status":
        print(json.dumps({k: _read(ROOT / FOLDER / f"{k}.json") for k in ("schedule", "latest")},
                         ensure_ascii=False, indent=2))
        return 0
    if args.local and not args.game_id:
        parser.error("--local requires --game-id for a bounded run")
    if args.publish and not (args.local and args.game_id):
        parser.error("--publish requires --local --game-id")
    if args.game_id is not None and args.game_id <= 0:
        parser.error("Expected a positive game ID")
    try:
        if args.command == "daemon":
            return daemon(ROOT, args)
        return run(ROOT, args)
    except (OSError, ValueError, KeyError) as exc:
        print(f"Maintenance unavailable: {exc}", file=sys.stderr)
        return 1


# Ограничения на объём памяти и количество процессов
RAM_LIMIT = 12 * 1024**3
MAX_WORKERS = 12
SAMPLE_SECONDS = .2


def _is_worker(proc):
    if os.name == "nt":
        # В Windows исключаем служебные процессы cmd и conhost
        return proc.name().lower() not in {"cmd.exe", "conhost.exe"}
    return "multiprocessing.resource_tracker" not in " ".join(proc.cmdline())


def _descendants(parent):
    try:
        return parent.children(recursive=True)
    except psutil.NoSuchProcess:
        return []


# При сбое завершаем только запущенную задачу и её дочерние процессы
def terminate(child):
    if child.poll() is not None:
        return
    try:
        owner = psutil.Process(child.pid)
        workers = _descendants(owner)
        owner.terminate()
        for proc in workers:
            try:
                proc.terminate()
            except psutil.NoSuchProcess:
                continue
    except psutil.NoSuchProcess:
        return


class Monitor:
    def __init__(self):
        self.started = time.monotonic()
        self.parent = psutil.Process()
        self.child = None
        self.cpu = {}
        self.peak = 0
        self.peak_workers = 0
        self.samples = 0
        self.error = None
        self.done = Event()
        self.sampler = Thread(target=self._watch, daemon=True)

    def __enter__(self):
        self._sample()
        self.sampler.start()
        return self

    def __exit__(self, *exc):
        self.done.set()
        self.sampler.join()
        self._sample()
        if self.error:
            raise RuntimeError(self.error)

    def _watch(self):
        while not self.done.wait(SAMPLE_SECONDS):
            try:
                self._sample()
            except Exception as exc:
                self.error = f"RESOURCE_CHECK_FAILED: {exc}"
            if self.error and self.child is not None:
                terminate(self.child)
                return

    def _sample(self):
        rss = 0
        group = [self.parent, *_descendants(self.parent)]
        for process in group:
            try:
                with process.oneshot():
                    cpu = process.cpu_times()
                    stamp = (process.pid, process.create_time())
                    rss += process.memory_info().rss
                # Для основного процесса отсчитываем время ЦП с начала этапа
                total = cpu.user + cpu.system
                start = self.cpu.get(stamp, (total if process == self.parent else 0.,))[0]
                self.cpu[stamp] = start, total
            except psutil.NoSuchProcess:
                continue
        self.peak = max(self.peak, rss)
        self.samples += 1
        if rss > RAM_LIMIT:
            self.error = f"RSS_LIMIT_EXCEEDED: {rss} > {RAM_LIMIT}"
        if self.child is not None:
            # Контроль количества вычислительных процессов
            workers = 0
            for process in group:
                if process.pid in (self.parent.pid, self.child.pid):
                    continue
                try:
                    if _is_worker(process):
                        workers += 1
                except psutil.NoSuchProcess:
                    continue
            workers = max(1, workers)
            self.peak_workers = max(self.peak_workers, workers)
            if workers > MAX_WORKERS:
                self.error = f"PROCESS_LIMIT_EXCEEDED: {workers} > {MAX_WORKERS}"

    def metrics(self):
        elapsed = time.monotonic() - self.started
        seconds = sum(max(0, end - start) for start, end in self.cpu.values())
        return dict(seconds=round(elapsed, 4), cpu_seconds=round(seconds, 4),
                    mean_cpu_cores=round(seconds / elapsed, 3) if elapsed else 0.,
                    peak_rss_bytes=self.peak, peak_workers=self.peak_workers, samples=self.samples)


# Под блокировкой записываем показатели работы,
# результаты обучения и публикации
def log(project, operation, entry):
    folder = project / "runtime/logs"
    folder.mkdir(exist_ok=True)
    result = entry.get("result") or {}
    row = dict(started=entry["started"], operation=operation, stage=entry["name"],
               status=entry["status"], **entry["resources"])
    row.update({name: result.get(name) for name in (
        "state", "run", "report", "sha256", "mode", "worker_limit", "workers",
        "eligible", "pending", "published", "game_id", "release_id")})
    row.update(error=entry.get("error"))
    files = ["performance"]
    if entry["name"] == "training":
        files.append("training_history")
    if entry["name"] in ("refresh", "replay"):
        files.append("forecast_history")
    for name in files:
        path = folder / f"{name}.csv"
        with path.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=row)
            if not stream.tell():
                writer.writeheader()
            writer.writerow(row)


# Проверяем сезонные файлы и собираем локальную версию статистики
def csv_names(year):
    return (
        mp.LOOKUP, mp.TEAMS, f"shots/shots_{year}.csv",
        *(f"by_game/{g}_{year}.csv" for g in ("Skaters", "Goalies", "Lines")),
        *(f"by_season/{g}_{year}_{year + 1}.csv" for g in ("skaters", "goalies", "lines", "teams")),
    )


def _object(root, key, ref, *, hashes):
    name = ref["sha256"]
    if len(name) != 64 or set(name) - set("0123456789abcdef"):
        raise ValueError(f"Bad MoneyPuck checksum for {key}")
    expected = f"objects/{name}{Path(key).suffix}"
    if (ref["file"] != expected or not (root / expected).resolve().is_relative_to(root.resolve())
            or not mp._valid_object(root, ref, verify_hash=hashes)):
        raise ValueError(f"Invalid MoneyPuck object for {key}")
    return root / expected


# При локальной проверке заново собираем итоги трёх периодов
# из первичных таблиц. Сохраняем дату первого получения данных
def snapshot(project, *, rebuild=False, season=None):
    root = project / "data/moneypuck"
    manifest = read_json(root / "current.json")
    year = season or manifest["latest_season"]
    current = manifest["seasons"][str(year)]
    if current["season"] != year:
        raise ValueError("MoneyPuck year mismatch")
    refs = current["files"]
    paths = {k: _object(root, k, refs[k], hashes=rebuild) for k in (*csv_names(year), "games.json")}
    if rebuild:
        games = build_season_games(paths, year)
        if (not games["games"] or digest(games) != refs["games.json"]["sha256"]
                or len(games["games"]) != refs["games.json"]["rows"]):
            raise ValueError("Regulation games derived from CSV differ from the selected snapshot")
    return dict(season=year, checked_at=current["checked_at"], games=refs["games.json"]["rows"],
                source_sha256={k: refs[k]["sha256"] for k in paths}, rebuilt=rebuild)


# Принимаем полный набор за сезон. Исходные CSV сохраняем как есть
def import_csv(project, source, year):
    if not 2007 <= year <= 2100:
        raise ValueError("Expected the first year of an NHL season")
    source = (project / source).resolve(strict=True)
    if not source.is_relative_to(project.resolve()):
        raise ValueError("CSV input directory must be inside the release")
    root = project / "data/moneypuck"
    # Блокировка одновременной синхронизации через сеть
    with state_lock(root, wait=False), TemporaryDirectory(dir=root, prefix=".import-") as work:
        stage = Path(work)
        manifest_path = root / "current.json"
        manifest = read_json(manifest_path) if manifest_path.exists() else {"schema": 1, "seasons": {}}
        if manifest["schema"] != 1:
            raise ValueError("Unsupported MoneyPuck manifest")
        previous = manifest["seasons"].get(str(year), {})
        paths = {}
        refs = {}
        for key in csv_names(year):
            path = (source / key).resolve(strict=True)
            if not path.is_relative_to(source) or not path.is_file() or path.stat().st_size > mp.LIMIT:
                raise ValueError(f"Invalid source CSV for {key}")
            target = stage / Path(key).name
            shutil.copyfile(path, target)
            rows = mp._validate(target, key, year)
            sha = file_hash(target)
            refs[key] = dict(file=f"objects/{sha}.csv", sha256=sha, bytes=target.stat().st_size,
                             rows=rows, source="local")
            paths[key] = target
        prior_games = None
        if previous:
            prior_games = _object(root, "games.json", previous["files"]["games.json"], hashes=True)
        refs["games.json"], paths["games.json"] = mp._stage_games(paths, year, stage, prior_games)
        changed = [key for key, reference in refs.items()
                   if previous.get("files", {}).get(key, {}).get("sha256") != reference["sha256"]]
        (root / "objects").mkdir(exist_ok=True)
        for key, reference in refs.items():
            path = root / reference["file"]
            if not path.exists():
                os.replace(paths[key], path)
            _object(root, key, reference, hashes=True)
        if changed:
            stamp = utc_now()
            manifest["seasons"][str(year)] = dict(
                season=year, checked_at=stamp, files=refs, source="local",
                previous_objects=[r["file"] for r in previous.get("files", {}).values()],
                parser_sha256=file_hash(Path(mp.__file__)),
            )
            manifest["latest_season"] = max(map(int, manifest["seasons"]))
            # Локальный импорт не подтверждает актуальность данных на сайте
            if year == manifest["latest_season"]:
                manifest.pop("catalog_checked_at", None)
            atomic_write(manifest_path, json_bytes(manifest, pretty=True))
        return snapshot(project, season=year) | {"changed": changed}


if __name__ == "__main__":
    raise SystemExit(main())
