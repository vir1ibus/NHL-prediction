import json
import logging
import math
import re
import socket
import time
from collections import Counter, OrderedDict
from functools import lru_cache
from gzip import BadGzipFile, GzipFile
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from ice_engine.sources.moneypuck import SyncError, current_files
from ice_engine.sources.teams import GameMatcher

from config.paths import API_URL
from services import results
from services.players import latin_name

from .components import club_code, club_name, player_names
from .project import PROJECT
from .project import PROJECT as ROOT

SCHEMA = "nhl.serving.v1.3"
MODE = "reconstructed_history"
SCOPE = "REGULATION_P1_P3"
GAME = re.compile(r"/api/games/(\d+)(?:/(.*))?$")
PROJECTIONS = {"forecast", "players", "joint-events", "reconciliation"}
CENTRE = "/api/match-centre/"
CENTRE_SCHEMA = "ice-edge.match-centre.v1"
MESSAGES = {
    "CONNECTION": "Исторический сервис недоступен. Проверьте подключение и повторите запрос.",
    "TIMEOUT": "Сервис не успел ответить. Повторите запрос.",
    "INVALID_RESPONSE": "Не удалось прочитать данные матча. Повторите попытку.",
    "VERSION_MISMATCH": "Данные прогноза обновились. Откройте матч ещё раз.",
    "DEMO_UNAVAILABLE": "Этих данных нет в демонстрации.",
    "CORRUPT_ARTIFACT": "Данные повреждены. Попробуйте другой матч.",
    "GAME_NOT_FOUND": "Матч с указанными параметрами не найден.",
    "INVALID_ARGUMENT": "Проверьте введённые значения.",
    "AMBIGUOUS_GAME": "Найдено несколько матчей. Выберите нужный.",
    "NOT_AVAILABLE": "Данные для этого матча недоступны.",
    "METHOD_NOT_ADMITTED": "Для этого матча выбранный метод недоступен.",
    "COMPUTABLE_FROM_PREPARED_INPUT": "Прогноз для этого матча можно рассчитать.",
    "NO_FORECAST_SUPPORT": "Для выбранного игрока нет прогноза.",
    "UNKNOWN_OBSERVATION": "Для этого показателя нет подтверждённых результатов.",
    "NOT_ESTIMABLE": "По доступным данным нельзя оценить это значение.",
    "FUTURE_INPUT_UNAVAILABLE": "Для будущего матча ещё нет прогноза.",
    "SEASON_PARAMETERS_UNAVAILABLE": "Для выбранного сезона ещё нет прогноза.",
    "JOINT_EVENT_NOT_SUPPORTED": "Прогноз для такого сочетания событий недоступен.",
    "SCENARIO_NOT_SUPPORTED": "Для выбранного матча этот сценарий недоступен.",
    "USER_SCENARIO_NOT_SUPPORTED": "Изменять состав и игровое время в этом прогнозе нельзя.",
    "PREPARED_INPUT_UNAVAILABLE": "Для этого матча не хватает данных для нового прогноза.",
    "COMPUTE_UNAVAILABLE": "Сейчас рассчитать прогноз не удаётся. Попробуйте позже.",
    "QUEUE_FULL": "Одновременно рассчитывается слишком много прогнозов. Попробуйте позже.",
    "JOB_NOT_FOUND": "Результат расчёта больше недоступен.",
}
LOG = logging.getLogger(__name__)


class SourceError(Exception):
    def __init__(self, code, message=None, status_code=None, payload=None, *, path=None):
        super().__init__(MESSAGES.get(code, "Не удалось получить данные. Повторите попытку."))
        self.code, self.status_code, self.payload = code, status_code, payload or {}
        self.detail = message or self.payload.get("message")
        LOG.warning("ICE/EDGE data error code=%s path=%s http=%s request_id=%s", code, path or "-", status_code,
                    self.payload.get("request_id", "-"))


def require(condition, code="INVALID_RESPONSE"):
    if not condition:
        raise SourceError(code)


def outcome_probabilities(values):
    return (isinstance(values, dict) and values.keys() == {"home_win", "draw", "away_win"}
            and all(type(n) in (float, int) and 0 <= n <= 1 for n in values.values())
            and math.isclose(sum(values.values()), 1, rel_tol=0, abs_tol=1e-8))


def context(reply):
    return {key: reply[key] for key in ("method", "information_mode", "stat_scope", "law_version", "forecast_version")}


class Source:
    def __init__(self, mode="live", api_url=API_URL, *, timeout=35):
        if mode != "live":
            raise ValueError("Неизвестный источник")
        self.mode, self.api_url, self.timeout = mode, api_url.rstrip("/"), timeout
        if mode == "live" and urlsplit(self.api_url).scheme not in ("http", "https"):
            raise ValueError("Требуется адрес HTTP-сервиса")
        self._client = build_opener(ProxyHandler({})) if mode == "live" else None
        self._names = None
        self._identity = None
        self._cache = OrderedDict()
        self._missing_facts = OrderedDict()
        self._bytes = 0
        self._versions = OrderedDict()
        self._cards = OrderedDict()
        self._generation = 0
        self.stats = Counter()

    def clear(self):
        self._cache.clear()
        self._missing_facts.clear()
        self._versions.clear()
        self._cards.clear()
        self._generation += 1
        self._bytes = 0
        self._identity = None

    def name(self, player_id):
        if self._names is None:
            self._names = player_names(ROOT / "data/raw/allPlayersLookup.csv")
        return latin_name(self._names.get(str(player_id))) or f"Player ID {player_id}"

    @staticmethod
    def club(code, season=None):
        return club_name(code, season)

    def _http(self, method, path, query, body):
        url = self.api_url + path + ("?" + urlencode(query) if query else "")
        req = Request(url, method=method, headers={"Accept": "application/json, text/plain"})
        if path.startswith(CENTRE):
            req.add_header("Accept-Encoding", "gzip")
        if body is not None:
            req.data = json.dumps(body, allow_nan=False).encode()
            req.add_header("Content-Type", "application/json")
        try:
            with self._client.open(req, timeout=self.timeout) as response:
                if path == "/api/evaluation/report":
                    require(response.headers.get_content_type() in {"text/plain", "text/markdown"})
                limit = 32 * 1024 * 1024 + 1
                if response.headers.get("Content-Encoding") == "gzip":
                    with GzipFile(fileobj=response) as decoded:
                        raw = decoded.read(limit)
                else:
                    raw = response.read(limit)
                require(len(raw) <= 32 * 1024 * 1024)
                return raw.decode("utf-8-sig") if path == "/api/evaluation/report" else json.loads(raw)
        except HTTPError as error:
            try:
                envelope = json.loads(error.read(1024 * 1024))
                if not isinstance(envelope, dict):
                    envelope = {}
            except (UnicodeError, ValueError):
                envelope = {}
            code = str(envelope.get("status", "HTTP_ERROR"))
            raise SourceError(code, status_code=error.code, payload=envelope, path=path) from error
        except (TimeoutError, socket.timeout) as error:
            raise SourceError("TIMEOUT", path=path) from error
        except BadGzipFile as error:
            raise SourceError("INVALID_RESPONSE", path=path) from error
        except (OSError, HTTPException, URLError) as error:
            code = "TIMEOUT" if isinstance(getattr(error, "reason", None), TimeoutError) else "CONNECTION"
            raise SourceError(code, path=path) from error
        except (ValueError, UnicodeError, EOFError) as error:
            raise SourceError("INVALID_RESPONSE", path=path) from error

    def _validate(self, path, query, response):
        if path == "/api/evaluation/report":
            require(isinstance(response, str) and bool(response.strip()))
            return
        require(isinstance(response, dict) and response.get("api_schema_version") == SCHEMA
                and bool(response.get("serving_policy_version")) and "data" in response and bool(response.get("status")))
        if path.startswith(CENTRE):
            require(response.get("view_schema") == CENTRE_SCHEMA, "VERSION_MISMATCH")
        if path == "/health":
            require(isinstance(response["data"], dict) and isinstance(response["data"].get("index"), dict))
        match = GAME.fullmatch(path)
        if not match:
            return
        game_id, operation = match.groups()
        require(response.get("game_id") == int(game_id), "VERSION_MISMATCH")
        if operation is None:
            require(isinstance(response["data"], dict) and response["data"].get("game_id") == int(game_id)
                    and all(response["data"].get(k) for k in ("date", "home", "away")) and "coordinate" in response["data"]
                    and response["data"].get("teams") == [response["data"].get("home"), response["data"].get("away")]
                    and response.get("information_mode") == MODE and response.get("stat_scope") == SCOPE)
            self._cards[game_id] = (response["data"]["teams"], response["data"]["date"], response["data"]["coordinate"])
            while len(self._cards) > 192:
                self._cards.popitem(last=False)
        elif operation == "outcome-forecast":
            data = response["data"]
            require(isinstance(data, dict) and data.get("game_id") == int(game_id)
                    and data.get("method") in {"ELO", "PERSONAL_ELO"} and data["method"] == response.get("method")
                    and data.get("scope") == response.get("stat_scope") == SCOPE
                    and data.get("information_mode") in {MODE, "prospective"}
                    and data["information_mode"] == response.get("information_mode"), "VERSION_MISMATCH")
            require(outcome_probabilities(data.get("probabilities")) and outcome_probabilities(data.get("elo_probabilities")))
            if data["method"] == "PERSONAL_ELO":
                require(outcome_probabilities(data.get("personal_probabilities")) and data.get("elo_weight") == 0.5)
            else:
                require(data.get("personal_probabilities") is None and data.get("elo_weight") == 1)
        elif operation in PROJECTIONS or operation.startswith("players/"):
            require(isinstance(response["data"], dict))
            if game_id in self._cards:
                require((response.get("teams"), response.get("date"), response.get("coordinate_sha256")) ==
                        self._cards[game_id], "VERSION_MISMATCH")
            require(response.get("method") == query.get("method", "PERSONAL")
                    and response.get("information_mode") == query.get("information_mode", MODE)
                    and response.get("stat_scope") == query.get("stat_scope", SCOPE), "VERSION_MISMATCH")
            for key in ("law_version", "forecast_version", "parameter_version", "implementation_version",
                        "numerical_execution_version"):
                value = response.get(key)
                if key in ("law_version", "forecast_version") or value is not None:
                    require(isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{64}", value)))
                require(key not in query or query[key] == value, "VERSION_MISMATCH")
            if query.get("job_id"):
                producer = response.get("provenance", {}).get("producer", {})
                require(response.get("operation") == "COMPUTE_PREPARED" and producer.get("run_id") == query["job_id"],
                        "VERSION_MISMATCH")
            if operation.startswith("players/"):
                row = response["data"]
                require(str(row.get("player_id")) == operation.split("/")[-1]
                        and ("side" not in query or row.get("side") == query["side"]), "VERSION_MISMATCH")
            if operation == "forecast":
                data = response["data"]
                require(all(isinstance(data.get(k), dict) and data[k].get("axes") == ["HOME", "AWAY"]
                            for k in ("score_pair", "shots_pair")) and all(isinstance(data.get(k), list)
                            and len(data[k]) == 2 for k in ("team_sog", "team_goals")))
        elif operation == "observations":
            require(response.get("stat_scope") == SCOPE and isinstance(response["data"], dict)
                    and response["data"].get("known_fact_used_for_forecast") is False)

    def _cache_key(self, path, query):
        return ("activity-v1","math15-v1", self.mode, self.api_url, self._identity, path, tuple(sorted((k, str(v)) for k, v in query.items())))

    def _call(self, method, path, query, body=None):
        require(path == "/health" or (path.startswith("/api/") and ".." not in path and "?" not in path))
        query = {k: v for k, v in query.items() if v is not None and v != ""}
        if path in ("/api/games", "/api/games/resolve"):
            for key in ("club", "team_a", "team_b", "home", "away"):
                if key in query:
                    query[key] = club_code(query[key])
        match = GAME.fullmatch(path)
        projection = match and (match[2] in PROJECTIONS or (match[2] or "").startswith("players/"))
        if projection:
            query.setdefault("method", "PERSONAL")
            query.setdefault("information_mode", MODE)
            query.setdefault("stat_scope", SCOPE)
            query["method"] = str(query["method"]).upper()
            binding = tuple([match[1], *(query.get(k) for k in ("method", "information_mode", "stat_scope", "job_id"))])
            for k, v in self._versions.get(binding, {}).items():
                query.setdefault(k, v)
        key = self._cache_key(path, query)
        cached = self._cache.get(key)
        if path.startswith(CENTRE):
            ttl = 60 if query.get("version") and (not cached or cached[2]) else 30
        else:
            ttl = 10 if path == "/health" or path.endswith("/outcome-forecast") else 300 if not projection else 3600
        absent = self._missing_facts.get(key)
        missing_ttl = 30 if match and not match[2] else ttl
        mutable = ("/observations" in path or path.startswith((CENTRE+"goalies/", CENTRE+"player-", CENTRE+"releases")))
        if mutable:
            ttl = missing_ttl = 0
        if absent and time.monotonic() - absent[0] < missing_ttl:
            self.stats["cache_hits"] += 1
            raise SourceError(absent[1], status_code=404, payload=absent[2])
        if method == "GET" and cached and time.monotonic() - cached[0] < ttl:
            self.stats["cache_hits"] += 1
            self._cache.move_to_end(key)
            return json.loads(cached[1])
        self.stats["requests"] += 1
        self.stats[method + " " + path] += 1
        generation = self._generation
        try:
            reply = self._http(method, path, query, body)
        except SourceError as exc:
            missing_game = match and not match[2] and exc.code == "GAME_NOT_FOUND"
            if (method == "GET" and (missing_game or "/observations" in path or path.endswith("/outcome-forecast")) and exc.status_code == 404
                    and generation == self._generation):
                self._missing_facts[key] = (time.monotonic(), exc.code, exc.payload)
                self._missing_facts.move_to_end(key)
                if len(self._missing_facts) > 192:
                    self._missing_facts.popitem(last=False)
            raise
        require(generation == self._generation, "VERSION_MISMATCH")
        self._validate(path, query, reply)
        if path == "/health":
            identity = (reply["serving_policy_version"], reply["data"].get("reviewed_runtime_sha256"),
                        None)
            if self._identity != identity:
                self.clear()
                self._identity = identity
        if projection:
            self._versions[binding] = {k: reply[k] for k in ("law_version", "forecast_version")}
            self._versions.move_to_end(binding)
            while len(self._versions) > 192:
                self._versions.popitem(last=False)
            query.update(self._versions[binding])
        if method == "GET" and not path.startswith("/api/jobs/") and (
                isinstance(reply, str) or reply["status"] in {"OK", "READY_ARCHIVED", "READY"}):
            encoded = json.dumps(reply, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
            key = self._cache_key(path, query)
            prev = self._cache.pop(key, None)
            self._bytes += len(encoded) - (len(prev[1]) if prev else 0)
            self._cache[key] = time.monotonic(), encoded, isinstance(reply, dict) and reply.get("data") is not None
            while len(self._cache) > 192 or self._bytes > 32 * 1024 * 1024:
                self._bytes -= len(self._cache.popitem(last=False)[1][1])
        return reply

    def get(self, path, **query):
        return self._call("GET", path, query)

    def post(self, path, body=None):
        return self._call("POST", path, {}, body or {})

    def delete(self, path):
        return self._call("DELETE", path, {})

    def players(self, game_id, **query):
        path = f"/api/games/{game_id}/players"
        first = self.get(path, **query, limit=200, offset=0)
        data = first["data"]
        rows, total = list(data["named"]), data["named_total"]
        require(type(total) is int and 0 <= len(rows) <= total)
        fixed = {**query, **context(first)}
        while len(rows) < total:
            page = self.get(path, **fixed, limit=200, offset=len(rows))["data"]
            require(page["named_total"] == total and page["offset"] == len(rows) and bool(page["named"]))
            rows.extend(page["named"])
        require(len(rows) == total == len({(row["side"], row["player_id"]) for row in rows}))
        return {**first, "data": {**data, "named": rows}}

@lru_cache(maxsize=8)
def _games(snapshot):
    return {g["game_id"]: g for g in json.loads(snapshot.read_bytes())["games"]}


@lru_cache(maxsize=8)
def _published_results(season, stamp):
    return results.summaries(PROJECT, season)


def season_games(season):
    try:
        path = PROJECT / results.DATABASE
        if path.is_file():
            games = _published_results(season, path.stat().st_mtime_ns)
            if games:
                return games
        snapshot = current_files(PROJECT, season).get("games.json")
        return _games(snapshot) if snapshot else {}
    except (OSError, KeyError, ValueError) as exc:
        raise SyncError("Не удалось прочитать опубликованные результаты.") from exc


def synced_game(game_id):
    return season_games(int(game_id) // 1_000_000).get(int(game_id))

def observed_match(fixture, origin):
    rows = season_games(int(fixture["season"])).values()
    candidates = [g for g in rows if g["game_id"] == fixture["game_id"] or g["date"] == fixture["date"]]
    return GameMatcher(candidates, source="moneypuck").match(fixture, source=origin)

