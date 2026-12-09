import os
import subprocess
import sys
from functools import partial
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, RLock, Thread
from time import time

import psutil

from ice_engine.core.files import digest, file_hash, read_json
from ice_engine.forecast.runtime import contract as c
from ice_engine.forecast.runtime.registry import write_json
from ice_engine.recovery.store import inspect

SRC = Path(__file__).resolve().parents[3]
THREAD_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
              "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
ENGINE = "ice_engine.forecast.runtime.compute"
ACTIVE = {"PENDING", "RUNNING"}


def environment():
    return os.environ | {**dict.fromkeys(THREAD_ENV, "1"), "PYTHONPATH": os.pathsep.join((str(SRC.parent), str(SRC))), "PYTHONDONTWRITEBYTECODE": "1"}


def start_worker(project, path, log, algorithm):
    return subprocess.Popen([sys.executable, "-B", "-m", ENGINE, str(project), path.relative_to(project).as_posix(), algorithm],
        cwd=project, env=environment(), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def resources():
    current = psutil.Process()
    tree = [current, *current.children(recursive=True)]
    rss = []
    for process in tree:
        try:
            rss.append(process.memory_info().rss)
        except psutil.NoSuchProcess:
            pass
    physical = psutil.virtual_memory()
    return dict(processes=len(rss), tree_rss_bytes=sum(rss), available_system_bytes=physical.available,
                system_memory_bytes=physical.total, memory_limit=c.MEMORY_LIMIT, reserve=c.OS_RESERVE)


def stop_process(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(8)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(8)


def verify_result(path, task, algorithm):
    receipt = read_json(path / "receipt.json")
    file = path / "forecast.sqlite"
    v = c.r11.OPTIMIZED if algorithm == "OPTIMIZED" else c.r11.REFERENCE
    c.require(receipt["input_sha256"] == task["proof"] and receipt["output_sha256"] == file_hash(file) and
        receipt["game_id"] == task["game"]["game_id"] and receipt["implementation_version"] == v and
        receipt["algorithm"] == algorithm and receipt["scenarios"] == 65536 and receipt["thread_max"] == 1 and
        receipt["ready_output_read"] is False and receipt["closed_outcomes_read"] == 0 and
        set(receipt["source_tables"]) <= set(t for reference in task["allow"].values() for t in reference["tables"]) | {"personal", "partition_meta"} and
        not receipt["network_attempts"] and not receipt["forbidden_attempts"] and
        inspect(file, receipt["descriptor"])["tables"] == receipt["tables"], "FRESH_OUTPUT_INCOMPLETE_OR_CHANGED")
    return receipt


def run_worker(project, path, task, algorithm, cancelled=lambda: False, observe=lambda _: None):
    path.mkdir(parents=True, exist_ok=False)
    write_json(path / "input.json", task)
    with (path / "worker.log").open("wb") as fd:
        process = start_worker(project, path, fd, algorithm)
        write_json(path/"process.json", dict(pid=process.pid, started_epoch=time(), algorithm=algorithm))
        peak = 0
        try:
            started = time()
            while process.poll() is None:
                state = resources()
                peak = max(peak, state["tree_rss_bytes"])
                observe(state)
                if cancelled():
                    return None
                if (peak >= c.MEMORY_LIMIT or state["available_system_bytes"] < c.OS_RESERVE or
                        time() - started > 900):
                    raise ValueError("COMPUTE_RESOURCE_LIMIT")
                try:
                    process.wait(.25)
                except subprocess.TimeoutExpired:
                    continue
            c.require(process.returncode == 0, "COMPUTE_EXIT_ERROR")
            return verify_result(path, task, algorithm) | dict(peak_tree_rss_bytes=peak)
        finally:
            stop_process(process)


class Jobs:
    def __init__(self, project, folder, *, ttl=c.JOB_TTL_SECONDS):
        self.project, self.folder, self.ttl = project, folder, ttl
        self.lock = RLock()
        self.stop = Event()
        self.queue = Queue(c.QUEUE_SIZE)
        self.states = {}
        self.signatures = {}
        self.active = None
        self.peak = 0
        self.max_processes = 1
        folder.mkdir(parents=True, exist_ok=True)
        for loc in sorted(folder.glob("*.json")):
            doc = read_json(loc)
            c.require(loc.stem == doc["job_id"], "JOB_KEY_CHANGED")
            self.states[loc.stem] = doc
            if doc["status"] in ACTIVE:
                self.save(doc, status="INTERRUPTED", reason="PREVIOUS_SERVER_STOPPED")
        self.thread = Thread(target=self.loop, name="joint-forecast-jobs", daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        for state in list(self.states.values()):
            if state["status"] in ACTIVE:
                self.cancel(state["job_id"])
        self.thread.join(timeout=25)

    def expiry(self, doc):
        return doc["status"] not in ACTIVE and time() - doc["updated_epoch"] > self.ttl

    def save(self, doc, **changes):
        doc.update(changes, updated_epoch=time())
        write_json(self.folder / (doc["job_id"] + ".json"), doc)
        return doc

    def get(self, job):
        with self.lock:
            state = self.states.get(job)
            if not state or self.expiry(state):
                raise c.ServingError("JOB_NOT_FOUND", 404)
            return {k: v for k, v in state.items() if k not in ("path", "updated_epoch")}

    def path(self, doc):
        return self.folder / doc["path"]

    def cancel(self, job):
        with self.lock:
            self.get(job)
            d = self.states[job]
            if d["status"] in ACTIVE:
                self.save(d, status="INTERRUPTED", reason="CANCELLED_BY_REQUEST")
            return self.get(job)

    def submit(self, task, *, retry=False):
        job = digest([c.PROTOCOL, c.SCHEMA, task["proof"], task["implementation_version"]])
        with self.lock:
            old = self.states.get(job)
            if old and not self.expiry(old) and not (retry and old["status"] in ("INTERRUPTED", "FAILED")):
                if old["status"] == "READY":
                    self.lookup(job, task)
                return self.get(job)
            if self.stop.is_set() or self.active is None and not self.thread.is_alive():
                raise c.ServingError("COMPUTE_UNAVAILABLE", 503)
            if self.queue.full():
                raise c.ServingError("QUEUE_FULL", 503)
            ram = resources()
            if ram["tree_rss_bytes"] + 1024**3 >= c.MEMORY_LIMIT or ram["available_system_bytes"] < c.OS_RESERVE + 1024**3:
                raise c.ServingError("COMPUTE_UNAVAILABLE", 503, reason="INSUFFICIENT_LOCAL_MEMORY")
            attempt = (old["attempt"] if old else 0)+1
            doc = dict(job_id=job, game_id=task["game"]["game_id"], status="PENDING", attempt=attempt,
                path=f"{job}.{attempt}", method="PERSONAL", law_version=c.LAWS["PERSONAL"], parameter_version=c.PARAMETER,
                implementation_version=c.r11.OPTIMIZED, numerical_execution_version=c.r11.NUMERICAL,
                input_sha256=task["proof"], reason=None, result_url=None, history=["PENDING"],
                information_mode=c.HISTORY, stat_scope=c.SCOPE)
            self.states[job] = self.save(doc)
            try:
                self.queue.put_nowait((job, attempt, task))
            except Full:
                self.save(doc, status="FAILED", reason="QUEUE_FULL")
                raise c.ServingError("QUEUE_FULL", 503) from None
            return self.get(job)

    def observe(self, state):
        self.peak = max(self.peak, state["tree_rss_bytes"])
        self.max_processes = max(self.max_processes, state["processes"])

    def loop(self):
        while not self.stop.is_set():
            try:
                job, attempt, task = self.queue.get(timeout=.25)
            except Empty:
                continue
            try:
                self.execute(job, attempt, task)
            finally:
                self.queue.task_done()

    def _cancelled(self, job, d):
        return self.stop.is_set() or self.states[job] is not d or d["status"] != "RUNNING"

    def execute(self, job, attempt, task):
        with self.lock:
            job_state = self.states[job]
            if job_state["status"] != "PENDING" or job_state["attempt"] != attempt:
                return
            self.active = job
            self.save(job_state, status="RUNNING", history=[*job_state["history"], "RUNNING"])
            path = self.path(job_state)

        cancelled = partial(self._cancelled, job, job_state)

        try:
            result = run_worker(self.project, path, task, "OPTIMIZED", cancelled, self.observe)
            with self.lock:
                if result and not cancelled():
                    url = f"/api/games/{job_state['game_id']}/forecast?job_id={job}"
                    self.save(job_state, status="READY", result_url=url, logical_sha256=result["logical_sha256"],
                        output_sha256=result["output_sha256"], seconds=result["seconds"],
                        history=[*job_state["history"], "READY"])
        except (OSError, ValueError, KeyError) as e:
            with self.lock:
                if not cancelled():
                    self.save(job_state, status="FAILED", reason="COMPUTE_FAILED", history=[*job_state["history"], "FAILED"])
                if path.is_dir():
                    (path / "failure.txt").write_text(str(e), encoding="utf-8")
        finally:
            with self.lock:
                self.active = None

    def lookup(self, job, task):
        with self.lock:
            public = self.get(job)
            doc = self.states[job]
            if public["input_sha256"] != task["proof"]:
                raise c.ServingError("VERSION_MISMATCH", 409)
            if public["status"] != "READY":
                raise c.ServingError("COMPUTE_UNAVAILABLE", 503, job_status=public["status"])
            path = self.path(doc)
            forecast_file = path / "forecast.sqlite"
            sig = (forecast_file.stat().st_size, forecast_file.stat().st_mtime_ns, forecast_file.stat().st_ctime_ns)
            if self.signatures.get(job) != (sig, doc["output_sha256"]):
                try:
                    receipt = verify_result(path, task, "OPTIMIZED")
                    c.require(receipt["output_sha256"] == doc["output_sha256"], "JOB_OUTPUT_MISMATCH")
                except (OSError, ValueError, KeyError):
                    raise c.ServingError("CORRUPT_ARTIFACT", 503) from None
                self.signatures[job] = sig, doc["output_sha256"]
            return dict(file=forecast_file.relative_to(self.project).as_posix(), sha256=doc["output_sha256"])

    def state(self):
        with self.lock:
            return dict(workers=1, queue_capacity=c.QUEUE_SIZE, queued=self.queue.qsize(),
                        running=int(self.active is not None), max_tree_rss_bytes=self.peak,
                        max_processes=self.max_processes, ttl_seconds=self.ttl)
