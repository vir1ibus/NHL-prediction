import argparse
import json
import socket
import subprocess
import sys
import time
import webbrowser
from datetime import datetime
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

import psutil

from config.paths import API_PORT, API_URL, SITE_PORT, SITE_URL
from services.fixtures import classify
from services.fixtures import load_calendar
from services.fixtures import now_utc
from services.ui_build import BUILD, build_sha

ROOT = Path(__file__).resolve().parent
HTTP = build_opener(ProxyHandler({}))


def open_site():
    webbrowser.open(SITE_URL)


def launcher():
    matches = []
    for proc in psutil.process_iter():
        try:
            if proc.name().lower() not in ("python.exe", "pythonw.exe"):
                continue
            args = proc.cmdline()
            if Path(proc.cwd()).resolve() != ROOT or "app.backend.launcher" not in args:
                continue
            pos = args.index("app.backend.launcher")
            if pos == 0 or args[pos - 1] != "-m":
                continue
            if "--port" in args and args[args.index("--port")+1] != str(SITE_PORT):
                continue
            matches.append(proc)
        except (psutil.Error, OSError, IndexError):
            continue
    if len(matches) > 1:
        raise SystemExit("Найдено несколько экземпляров. Остановка отменена.")
    return matches[0] if matches else None


def busy(port):
    with socket.socket() as sock:
        sock.settimeout(.3)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def stop(proc):
    if proc:
        proc.terminate()
        proc.wait(timeout=15)
        print("Остановлен ICE / EDGE, PID", proc.pid)
        for _ in range(60):
            if not any(map(busy, (SITE_PORT, API_PORT))):
                break
            time.sleep(.25)


def ready():
    try:
        with HTTP.open(SITE_URL + "/_stcore/health", timeout=2) as r:
            if r.read().strip() != b"ok":
                return False
        with HTTP.open(API_URL + "/health", timeout=5) as r:
            data = json.load(r)["data"]
        return data["historical_serving_ready"] and data["interface_source_sha256"] == build_sha(ROOT)
    except (OSError, ValueError, KeyError):
        return False


# Для проверки берём один предстоящий матч
def next_game():
    now = now_utc()
    games = [row["game"] for row in load_calendar(ROOT)["games"].values()
             if classify(row["game"],now)=="ELIGIBLE"]
    if not games:
        raise SystemExit("В локальном календаре нет доступных предстоящих матчей")
    return min(games,key=lambda g:g["start_time_utc"])["game_id"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command",choices=["start","stop","restart","status","update","worker","train","verify","check","plan","replay","promote","rollback"])
    parser.add_argument("--profile",choices=["limited","full"],default="limited")
    parser.add_argument("--game-id",type=int)
    parser.add_argument("--run")
    parser.add_argument("--local",action="store_true")
    parser.add_argument("--publish",action="store_true")
    parser.add_argument("--deep",action="store_true")
    parser.add_argument("--open", action="store_true", help="Открыть готовый сайт в браузере")
    args = parser.parse_args()
    if args.open and args.command not in ("start", "restart"):
        parser.error("--open доступен только при запуске сайта")
    action = args.command
    if action not in ("start","stop","restart","status"):
        maintenance = ["services.maintenance"]
        if action == "train":
            cmd = maintenance + ["cycle"]
            if args.profile == "limited":
                if args.game_id is None:
                    args.game_id = next_game()
                cmd += ["--game-id",str(args.game_id)]
            elif args.game_id or args.local or args.publish:
                parser.error("Для полного цикла не задаём выборку или локальную публикацию")
            if args.local:
                cmd.append("--local")
            if args.publish:
                if not args.local:
                    parser.error("--publish нужен только с --local")
                cmd.append("--publish")
        elif action == "verify":
            cmd = ["services.pipeline.verify"] + (["--deep"] if args.deep else [])
        elif action == "check":
            cmd = ["services.pipeline.checks"] + (["--deep"] if args.deep else [])
            if args.game_id:
                cmd.extend(["--game-id", str(args.game_id)])
        elif action in ("promote","rollback"):
            if action=="promote" and not args.run:
                parser.error("Для допуска укажите --run ID")
            cmd = ["services.weekly_training","--"+action] + ([args.run] if action=="promote" else [])
        elif action in ("plan","replay"):
            cmd = ["services.refresh","--"+action]
            if args.game_id or action == "replay":
                cmd += ["--game-id", str(args.game_id or next_game())]
        else:
            cmd = maintenance + (["update","--refresh"] if action=="update" else ["daemon"])
        raise SystemExit(subprocess.call([sys.executable,"-B","-X","utf8","-m",*cmd],cwd=ROOT))
    proc = launcher()
    if action in ("stop","restart"):
        stop(proc)
        if action == "stop":
            if not proc:
                print("Не запущен.")
            return
        proc = None
    if action == "status" or proc:
        available = bool(proc and ready())
        print("PID", proc.pid if proc else None, "готов", available, BUILD)
        if args.open and available:
            open_site()
        return
    if any(map(busy, (SITE_PORT, API_PORT))):
        raise SystemExit(f"Порт {SITE_PORT} или {API_PORT} занят. Чужие процессы не остановлены.")
    log = ROOT / "runtime/logs" / datetime.now().strftime("ice-%Y%m%d-%H%M%S.log")
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("ab") as out:
        child = subprocess.Popen([sys.executable,"-B","-X","utf8","-m","app.backend.launcher","--port",str(SITE_PORT),"--api-port",str(API_PORT)],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out, stderr=out,
            creationflags=subprocess.CREATE_NO_WINDOW)
    for _ in range(125):
        if child.poll() is not None:
            break
        if ready():
            print(SITE_URL, BUILD, "PID", child.pid)
            if args.open:
                open_site()
            return
        time.sleep(1)
    raise SystemExit(f"Готовность не подтверждена. Журнал {log}")


if __name__ == "__main__":
    main()
