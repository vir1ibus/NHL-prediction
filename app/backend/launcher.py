import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT / "engine"))


from config.paths import API_PORT, SITE_PORT
from services.ui_build import build_sha

if os.name == "nt":
    import win32job


def occupied(port):
    with socket.socket() as sock:
        sock.settimeout(.3)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def healthy(url):
    try:
        with urlopen(url + "/health", timeout=8) as response:
            body = json.load(response)
        return (body.get("api_schema_version") == "nhl.serving.v1.3" and body["data"]["historical_serving_ready"] is True
                and body["data"].get("interface_source_sha256")==build_sha(ROOT)
                and body["data"].get("match_centre_schema") == "ice-edge.match-centre.v1")
    except (URLError, OSError, ValueError, KeyError, TypeError):
        return False


def wait_ready(test, process, name, timeout=85):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if process.poll() is not None:
            raise RuntimeError(f"{name} завершился с кодом {process.returncode}.")
        if test():
            return
        time.sleep(.2)
    raise RuntimeError(f"{name} не ответил за {timeout} секунд.")


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def windows_job():
    if os.name != "nt":
        return None
    job = win32job.CreateJobObject(None, f"ICE-EDGE-{os.getpid()}")
    limits = win32job.QueryInformationJobObject(job, win32job.JobObjectExtendedLimitInformation)
    limits["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    win32job.SetInformationJobObject(job, win32job.JobObjectExtendedLimitInformation, limits)
    return job


def _start_child(env, children, owned, *args, stdout=None, cwd=ROOT):
    proc = subprocess.Popen([sys.executable, "-B", *args], cwd=cwd, env=env, stdout=stdout)
    children.append(proc)
    if owned is not None:
        win32job.AssignProcessToJobObject(owned, int(proc._handle))
    return proc


def _interrupt(*_):
    raise KeyboardInterrupt


def main(argv):
    parser = argparse.ArgumentParser(description="ICE / EDGE · локальный интерфейс NHL")
    parser.add_argument("--container", action="store_true", help="Отдельный планировщик в Docker")
    parser.add_argument("--port", type=int, default=SITE_PORT, help="порт Streamlit")
    parser.add_argument("--api-port", type=int, default=API_PORT, help="локальный порт сервиса прогнозов")
    options = parser.parse_args(argv)
    if not all(1 <= n <= 65535 for n in (options.port, options.api_port)) or (options.port == options.api_port):
        parser.error("Нужны разные допустимые порты для API и интерфейса.")
    api = f"http://127.0.0.1:{options.api_port}"
    if occupied(options.port):
        print(f"Порт интерфейса {options.port} занят. Используйте открытое приложение или параметр --port.", file=sys.stderr)
        return 2
    children = []

    owned = windows_job()
    env = os.environ | {"PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "engine"), os.environ.get("PYTHONPATH", "")]), "ICE_EDGE_MODE": "live", "ICE_EDGE_API_URL": api,
                        "ICE_EDGE_AUTO_UPDATE": "0", "PYTHONUTF8": "1",
                        "PYTHONDONTWRITEBYTECODE": "1", "STREAMLIT_BROWSER_GATHER_USAGE_STATS":"false"}
    previous = signal.signal(signal.SIGTERM, _interrupt)
    break_handler = signal.signal(signal.SIGBREAK, _interrupt) if hasattr(signal, "SIGBREAK") else None
    try:
        if occupied(options.api_port):
            raise RuntimeError("Порт API занят, прерываем запуск для защиты от смешивания выпусков")
        server = _start_child(env, children, owned, "-m", "app.backend.api", "--port", str(options.api_port))
        wait_ready(lambda: healthy(api), server, "API прогнозов")
        ui = _start_child(env, children, owned, "-m", "app.backend.web", "run", str(ROOT / "app/interface/app.py"), "--server.port", str(options.port),
                   "--server.address", "0.0.0.0" if options.container else "127.0.0.1", "--server.headless", "true",
                   "--server.fileWatcherType", "none", "--browser.gatherUsageStats", "false", cwd=ROOT / "app")
        wait_ready(lambda: occupied(options.port), ui, "Streamlit")
        print(f"ICE / EDGE  http://127.0.0.1:{options.port}", flush=True)
        # В контейнере планировщик работает как отдельный сервис
        daemon = None
        retry = 0
        while ui.poll() is None:
            if server.poll() is not None:
                raise RuntimeError("API завершил работу")
            if daemon and daemon.poll() is not None:
                children.remove(daemon)
                daemon = None
                retry = time.monotonic() + 60
            if not options.container and daemon is None and time.monotonic() >= retry:
                daemon = _start_child(env, children, owned, "-m", "services.maintenance", "daemon")
            time.sleep(.5)
        return ui.returncode
    except KeyboardInterrupt:
        return 0
    except (OSError, RuntimeError) as exc:
        print(exc, file=sys.stderr)
        return 2
    finally:
        for proc in reversed(children):
            stop(proc)
        if owned is not None:
            owned.Close()
        signal.signal(signal.SIGTERM, previous)
        if break_handler is not None:
            signal.signal(signal.SIGBREAK, break_handler)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
