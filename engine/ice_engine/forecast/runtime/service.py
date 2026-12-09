import re
import unicodedata
from collections import Counter, OrderedDict, defaultdict
from threading import RLock

from threadpoolctl import threadpool_limits

from ice_engine.core.files import atomic_write, digest, json_bytes, read_json
from ice_engine.core.state import inside
from ice_engine.forecast.runtime import contract as c, engine
from ice_engine.forecast.runtime.evaluation import Evaluation
from ice_engine.forecast.runtime.jobs import Jobs
from ice_engine.forecast.runtime.projection import PROJECTION_VERSION, Card
from ice_engine.forecast.runtime.registry import Sources, available, pinned, prepared_task, recipe_id
from ice_engine.release_integrity import bind
from ice_engine.review_models import MODELS, project_game

CLUB_NAMES = dict(ANA="Anaheim Ducks", ARI="Arizona Coyotes", BOS="Boston Bruins", BUF="Buffalo Sabres",
    CAR="Carolina Hurricanes", CBJ="Columbus Blue Jackets", CGY="Calgary Flames", CHI="Chicago Blackhawks",
    COL="Colorado Avalanche", DAL="Dallas Stars", DET="Detroit Red Wings", EDM="Edmonton Oilers",
    FLA="Florida Panthers", LAK="Los Angeles Kings", MIN="Minnesota Wild", MTL="Montreal Canadiens",
    NJD="New Jersey Devils", NSH="Nashville Predators", NYI="New York Islanders", NYR="New York Rangers",
    OTT="Ottawa Senators", PHI="Philadelphia Flyers", PIT="Pittsburgh Penguins", SEA="Seattle Kraken",
    SJS="San Jose Sharks", STL="St. Louis Blues", TBL="Tampa Bay Lightning", TOR="Toronto Maple Leafs",
    VAN="Vancouver Canucks", VGK="Vegas Golden Knights", WPG="Winnipeg Jets", WSH="Washington Capitals")
UTAH_NAMES = {2024:"Utah Hockey Club", 2025:"Utah Mammoth"}


def norm(name):
    a = unicodedata.normalize("NFKD", name.casefold())
    return re.sub(r"[^a-z0-9]", "", a)


def aliases(team, year):
    name = UTAH_NAMES.get(year) if team == "UTA" else CLUB_NAMES.get(team)
    if not name:
        return {norm(team)}
    return {norm(team), norm(name), norm(name.split()[-1])}


def resolve_games(games, day, first, second, oriented):
    out = []
    for game in games:
        home, away = (aliases(x, game["season"]) for x in game["teams"])
        if game["date"] == day and ((first in home and second in away) or (not oriented and first in away and second in home)):
            out.append(game)
    return out


class ObservationStore:
    def __init__(self, project, path):
        self.path = path
        self.sources = Sources(project)
        self.index = None

    def data(self):
        if self.index is None:
            if not self.path.is_file():
                raise c.ServingError("NOT_AVAILABLE", 503, reason="OBSERVATION_SOURCE_OFFLINE")
            self.index = read_json(self.path)
        return self.index

    def get(self, game):
        doc = self.data()
        info = doc["games"][str(game["game_id"])]
        label = doc["banks"].get(info["label_partition"])
        facts, masks = {}, {}
        if label:
            path, _ = self.sources.address(label)
            stock = engine.addressed(path, "labels", game["game_id"])
            c.require(stock and (stock["date"], stock["coordinate"], stock["completion"]) ==
                (game["date"], game["coordinate"], info["completion"]), "OBSERVATION_COORDINATE_MISMATCH")
            for name, entries in stock["groups"].items():
                values = entries["VALID_V2"]
                facts[name] = dict(status="OK" if values else "UNKNOWN_OBSERVATION",
                    values=[dict(side=("HOME", "AWAY")[side], coordinate=person, value=value) for side, person, value in values]
                    if values else None, units="REGULATION_SECONDS" if name.endswith("SECONDS") else "COUNT")
                masks[name] = stock["hashes"][name]["VALID_V2"]
        return {k: v for k, v in info.items() if k != "label_partition"} | dict(
            status="OK" if any(q["values"] for q in facts.values()) else "UNKNOWN_OBSERVATION",
            facts=facts or None, masks=masks or None, stat_scope=c.SCOPE,
            known_fact_used_for_forecast=False, source_sha256=label["sha256"] if label else None)


class ProjectionCache:
    """Сохраняем проверенные прогнозы в дисковом кэше с лимитом размера.
    При отсутствии кэша запускаем расчёт."""

    def __init__(self, path):
        self.path = path
        path.mkdir(exist_ok=True)
        self.limit = 64 * 1024**2
        self.entries = OrderedDict()
        self.size = self.hits = 0
        files = sorted((p for p in path.glob("*.json") if re.fullmatch(r"[a-f0-9]{64}", p.stem)),
                       key=lambda p:p.stat().st_mtime_ns)
        for file in files:
            self.entries[file.stem] = length = file.stat().st_size
            self.size += length
        self.trim(0)

    def trim(self, needed):
        while self.entries and self.size + needed > self.limit:
            key, length = self.entries.popitem(last=False)
            (self.path/(key+".json")).unlink(missing_ok=True)
            self.size -= length

    def read(self, key):
        if key not in self.entries:
            return None
        file = self.path/(key+".json")
        try:
            item = read_json(file)
            if item["key"] == key and item["payload_sha256"] == digest(item["payload"]):
                self.hits += 1
                self.entries.move_to_end(key)
                return item["payload"]
        except (OSError, ValueError, KeyError):
            pass
        self.size -= self.entries.pop(key)
        file.unlink(missing_ok=True)
        return None

    def write(self, key, payload):
        if key in self.entries:
            return
        encoded = json_bytes(dict(key=key, payload_sha256=digest(payload), payload=payload))
        if len(encoded) > self.limit:
            return
        self.trim(len(encoded))
        atomic_write(self.path/(key+".json"), encoded)
        self.entries[key] = len(encoded)
        self.size += len(encoded)


def _matches_query(query, g):
    method = query["method"]
    supported = (bool(g["part"]) if method == "DIRECT_V2" else method in available(g))
    availability = query["availability"]
    return (not query["season"] or query["season"] == g["season"]) and (
        not query["day"] or query["day"] == g["date"]) and (
        not query["club"] or any(norm(query["club"]) in aliases(k, g["season"]) for k in g["teams"])) and (
        not availability or (method == "PERSONAL" and g["prepared_personal"] if availability == "COMPUTABLE_FROM_PREPARED_INPUT"
                             else supported == (availability == "READY_ARCHIVED")))


class Serving:
    def __init__(self, project, target, acceptance=False, *, compatibility_factory=None):
        self.compatibility_factory = compatibility_factory
        self.project, self.target, self.acceptance = project.resolve(), target, acceptance
        self.policy = c.policy(True)
        seal = read_json(target / "runtime_manifest.json")
        self.seal = seal
        for key in ("index", "evaluation", "observations"):
            p = target / (key+".json")
            if key == "index" or not acceptance or p.is_file():
                pinned(self.project, p, seal["sha256"][key])
        self.index = read_json(target / "index.json")
        c.require(self.index["frozen_versions"] == c.LAWS and self.index["frozen_parameter"] == c.PARAMETER and
                  self.index["spec_sha256"] == c.SPEC_SHA, "SERVING_REGISTRY_VERSION_MISMATCH")
        self.impl = bind(self.project, target, seal, self.index["source_r10"])
        self.calendar = self.index["calendar"]
        self.future = self.index["prospective"]
        self.games = sorted(self.calendar.values(), key=lambda g: (g["date"], g["game_id"]))
        self.days = defaultdict(list)
        for g in self.games:
            self.days[g["date"]].append(g)
        self.sources = Sources(self.project)
        self.lock = RLock()
        # В памяти храним последние проекции. Остальные восстанавливаем
        # по проверенным исходным данным
        self.cards = OrderedDict()
        self.replies = OrderedDict()
        work = target / "review" / self.impl
        work.mkdir(parents=True, exist_ok=True)
        self.derivatives = ProjectionCache(work/"derived")
        self.reply_bytes = 0
        self.cache_hits = self.cache_misses = 0
        self.observations = ObservationStore(self.project, target / "observations.json")
        self.evaluation = Evaluation(target / "evaluation.json")
        self.jobs = Jobs(project, work / "jobs", ttl=seal.get("job_ttl", c.JOB_TTL_SECONDS))
        self.corrupt_requests = 0
        # BLAS может загрузиться до настройки окружения в cli.setup
        # Для воспроизведения контрольных сумм R3 суммируем в одном потоке
        self.thread_limit = threadpool_limits(limits=1, user_api="blas")

    def close(self):
        self.jobs.close()
        if self.thread_limit is not None:
            self.thread_limit.restore_original_limits()
            self.thread_limit = None

    def health(self):
        return dict(historical_serving_ready=True, prepared_input_compute_ready=True, future_live_ready=False,
            technical_gate="ACCEPTANCE_CANDIDATE" if self.acceptance else "VERIFIED_RUN", installation_committed=not self.acceptance,
            index=self.index["coverage"],
            observations_online=self.observations.path.is_file(), evaluation_online=self.evaluation.path.is_file(),
            implementation_selection="OPTIMIZED", implementation_version=c.r11.OPTIMIZED, numerical_execution_version=c.r11.NUMERICAL,
            reviewed_runtime_sha256=self.impl, demo_limited=False, policy=self.policy,
            future=self.future["status"], independent_evaluation="NOT_EVALUATED",
            cache=dict(hits=self.cache_hits, misses=self.cache_misses, memory_bytes=self.reply_bytes, capacity_bytes=c.CACHE_BYTES,
                       card_count=len(self.cards), card_capacity=6, disk_bytes=self.derivatives.size,
                       disk_hits=self.derivatives.hits, disk_capacity_bytes=self.derivatives.limit),
            jobs=self.jobs.state(), flagged_requests=self.corrupt_requests)

    def models(self):
        counts = Counter(k for g in self.games for k in available(g))
        out = {}
        for alias, full in c.MODELS.items():
            prov = self.index["producer"].get(alias)
            info = dict(method=alias, model=full, law_version=c.LAWS[alias], admitted=alias in c.FULL_MODELS,
                status="READY_ARCHIVED" if prov else "METHOD_NOT_ADMITTED",
                availability_basis="PINNED_FORECAST_BANK" if prov else "RESEARCH_ONLY",
                capabilities=dict(full_forecast=bool(prov), prepared_compute=alias == "PERSONAL", source_shots=alias == "DIRECT_V2",
                                  marginal_goals=bool(prov), positive_time=bool(prov)),
                historical_games=counts[alias], producer=prov)
            if alias == "DIRECT_V2":
                info.update(source_games=7428, route="reconciliation.direct_personal_source")
            out[alias] = info
        return dict(methods=out, research_candidates=list(MODELS),
                    policy=self.policy, historical_controls=self.index.get("historical_control_counts", {}),
                    historical_control_count_unit="PUBLISHED_EVALUATION_ROWS_NOT_DISTINCT_GAMES")

    def candidate(self, gid, model, shots=None, goals=None, scenarios=0, stream=0, vector=None,
                  named_shots=None, named_goals=None, named_coordinate=None):
        game = self.game(gid, c.HISTORY)
        if game["date"] <= "2023-04-14" or not game["prepared_personal"]:
            raise c.ServingError("NOT_AVAILABLE", 404, reason="PREGAME_CANDIDATE_INPUT_UNAVAILABLE")
        if model in ("SHOTS_60_TAIL", "SHOTS_60_TEAM_CONDITIONAL") and game["date"] <= "2024-04-18":
            raise c.ServingError("NOT_AVAILABLE", 404, reason="PREFIX_SELECTED_AFTER_REQUESTED_GAME")
        with self.lock:
            card, _ = self.card(game, "PERSONAL", None, None, None)
            values = None
            if vector is not None:
                if vector.coordinate_sha256 != game["coordinate"]:
                    raise c.ServingError("VERSION_MISMATCH", 409, expected_coordinate=game["coordinate"])
                values = [vector.home, vector.away]
                if any(len(v) != len(keys) or sum(v) > 160 for v, keys in zip(values, card.keys, strict=True)):
                    raise c.ServingError("INVALID_ARGUMENT", 422, argument="shot_vector")
            if named_coordinate is not None:
                if named_coordinate != game["coordinate"]:
                    raise c.ServingError("VERSION_MISMATCH", 409, expected_coordinate=game["coordinate"])
                if any(len(v) != len(keys)-4 for pair in (named_shots, named_goals)
                       for v, keys in zip(pair, card.keys, strict=True)):
                    raise c.ServingError("INVALID_ARGUMENT", 422, argument="named counts")
            result = project_game(card, model, shots=shots, goals=goals, scenarios=scenarios, stream=stream,
                                  shot_vector=values, named_shots=named_shots, named_goals=named_goals)
        return result | dict(reviewed_runtime_sha256=self.impl, independent_evaluation="NOT_EVALUATED")

    def game(self, gid, information_mode):
        if information_mode == c.FUTURE:
            game = self.future["fixtures"].get(str(gid))
            if game is not None:
                return game
            raise c.ServingError("FUTURE_INPUT_UNAVAILABLE", 404, **{k: v for k,v in self.future["status"].items() if k!="status"})
        found = self.calendar.get(str(gid))
        if found is None:
            raise c.ServingError("GAME_NOT_FOUND", 404)
        return found

    def summary(self, g):
        if g.get("information_mode") == c.FUTURE:
            return g
        methods = available(g)
        prepared = g["prepared_personal"]
        expected = "READY_ARCHIVED" if "PERSONAL" in methods else "COMPUTABLE_FROM_PREPARED_INPUT" if prepared else "NOT_AVAILABLE"
        return {k: v for k, v in g.items() if k not in ("part", "personal_partition", "fallback", "prepared_personal")} | dict(
            information_mode=c.HISTORY, stat_scope=c.SCOPE, status=expected,
            home=g["teams"][0], away=g["teams"][1], availability={m: dict(
                status="READY_ARCHIVED" if m in methods else "NOT_AVAILABLE",
                law_version=c.LAWS[m], prepared="COMPUTABLE_FROM_PREPARED_INPUT" if m == "PERSONAL" and prepared else None,
                reason=None if m in methods else "NO_AUTHORIZED_ARCHIVED_LAW_ON_MATCH") for m in c.FULL_MODELS},
            recipe_id=recipe_id(g) if prepared else None,
            observations_status="SEPARATE_ROUTE" if g["part"] else "NOT_AVAILABLE",
            evaluation_status="SEPARATE_POPULATION_VIEW")

    def list(self, query, offset, limit):
        if query["information_mode"] == c.FUTURE:
            candidates = sorted(self.future["fixtures"].values(), key=lambda g:(g["date"],g["game_id"]))
            chosen = [g for g in candidates if (query["season"] in (None, g["season"])) and
                      query["day"] in (None, g["date"]) and (not query["club"] or
                      any(norm(query["club"]) in aliases(k, g["season"]) for k in g["teams"])) and
                      query["availability"] in (None, "NOT_AVAILABLE")]
            return dict(games=chosen[offset:offset+limit], offset=offset, limit=limit, total=len(chosen),
                        future=self.future["status"])
        eligible = [g for g in self.games if _matches_query(query, g)]
        return dict(games=[self.summary(g) for g in eligible[offset:offset+limit]], offset=offset,
                    limit=limit, total=len(eligible), catalog_scope="LOCAL_VERIFIED_HISTORICAL_GAMES")

    def resolve(self, day, club_a, club_b, oriented, information_mode=c.HISTORY):
        a, b = norm(club_a), norm(club_b)
        if not a or not b or a == b:
            raise c.ServingError("INVALID_ARGUMENT", 422)
        calendar = self.future["fixtures"].values() if information_mode == c.FUTURE else self.days.get(day, ())
        results = resolve_games(calendar, day, a, b, oriented)
        if not results:
            if information_mode == c.FUTURE:
                raise c.ServingError("FUTURE_INPUT_UNAVAILABLE", 404, reasons=self.future["status"]["reasons"])
            raise c.ServingError("GAME_NOT_FOUND", 404)
        if len(results) != 1:
            raise c.ServingError("AMBIGUOUS_GAME", 409, candidates=[self.summary(g) for g in results])
        return self.summary(results[0])

    def selected_method(self, request, *, required_full=True):
        method = c.MODEL_ALIASES.get((request or "PERSONAL").upper())
        if not method and request and request.upper() in c.HISTORICAL_CONTROLS:
            method = request.upper()
        if method is None:
            raise c.ServingError("INVALID_ARGUMENT", 422, argument="method")
        if required_full and method not in c.FULL_MODELS:
            raise c.ServingError("METHOD_NOT_ADMITTED", 409, method=method)
        return method

    def validate_request(self, game, method, law_version, *, prepared=False):
        if law_version is not None and law_version != c.LAWS[method]:
            raise c.ServingError("VERSION_MISMATCH", 409, method=method, expected_law_version=c.LAWS[method])
        if method not in available(game) and not (method == "PERSONAL" and prepared and game["prepared_personal"]):
            if method == "PERSONAL" and game["prepared_personal"]:
                raise c.ServingError("COMPUTABLE_FROM_PREPARED_INPUT", 404, method=method, recipe_id=recipe_id(game),
                    compute_url=f"/api/games/{game['game_id']}/compute")
            raise c.ServingError("NOT_AVAILABLE", 404, method=method, alternatives=list(available(game)),
                                 reason="NO_AUTHORIZED_ARCHIVED_LAW_ON_MATCH")

    def card(self, game, method, law_version, forecast_version, job):
        self.validate_request(game, method, law_version, prepared=job is not None)
        try:
            task = prepared_task(self.index, game, self.sources, personal=method in ("PERSONAL", "DRAW"))
            computed, bank = None, None
            keys = tuple(self.sources.checked[inside(self.project, p)] for p in task["allow"])
            producer = self.index["producer"][method]
            if method in ("PERSONAL", "DRAW"):
                if job:
                    c.require(method == "PERSONAL", "JOB_ONLY_PERSONAL")
                    computed = self.jobs.lookup(job, task)
                    producer = dict(stage_id=c.STAGE, run_id=job, implementation_version=c.r11.OPTIMIZED,
                        numerical_execution_version=c.r11.NUMERICAL, parameter_version=c.PARAMETER,
                        representation="VERIFIED_R10_OPTIMIZED_JOB")
                else:
                    bank = self.index["banks"][game["personal_partition"]]
            if computed or bank:
                _, sig = self.sources.address(computed or bank)
                keys += (sig,)
            cache_key = (game["game_id"], method, task["proof"], job, keys)
            card = self.cards.get(cache_key)
            if card is None:
                card = Card(self.project, game, task, method, self.impl, producer, archive_ref=bank,
                            compatibility=self.compatibility_factory() if self.compatibility_factory else None,
                            computed=computed, two_shots=self.index["two_shots"].get(str(game["game_id"])))
                if card.record and not computed:
                    record = card.record
                    c.require([record["coordinate"], digest(record["keys"]), record["q_sha256"], record["team_goals_sha256"]]
                        == self.index["card_identity"][str(game["game_id"])], "INDEX_CARD_COORDINATES")
                self.cards[cache_key] = card
            self.cards.move_to_end(cache_key)
            while len(self.cards) > 6:
                self.cards.popitem(last=False)
            if forecast_version is not None and forecast_version not in (card.meta["forecast_version"], c.LAWS[method]):
                raise c.ServingError("VERSION_MISMATCH", 409, forecast_version=card.meta["forecast_version"])
            return card, cache_key
        except (OSError, KeyError, ValueError):
            self.corrupt_requests += 1
            raise c.ServingError("CORRUPT_ARTIFACT", 503, method=method, game_id=game["game_id"]) from None

    def projection(self, gid, options, operation, detail):
        match = self.game(gid, options["information_mode"])
        if options["information_mode"] == c.FUTURE:
            raise c.ServingError("FUTURE_INPUT_UNAVAILABLE", 404, game_id=gid, reasons=self.future["status"]["reasons"])
        method = self.selected_method(options["method"])
        with self.lock:
            card, key = self.card(match, method, options["law_version"], options["forecast_version"], options["job_id"])
            item = (key, operation, detail)
            found = self.replies.get(item)
            if found:
                self.cache_hits += 1
                self.replies.move_to_end(item)
                return card.meta, found[0]
            self.cache_misses += 1
            derived_key = digest([PROJECTION_VERSION, self.impl, card.meta["forecast_version"], key, operation, detail])
            try:
                eligible = operation not in ("scenarios", "sog-vector-nll")
                payload = self.derivatives.read(derived_key) if eligible else None
                if payload is None:
                    payload = self.read_projection(card, operation, detail)
                    if eligible:
                        self.derivatives.write(derived_key, payload)
            except (OSError, KeyError, ValueError, ArithmeticError):
                self.corrupt_requests += 1
                raise c.ServingError("CORRUPT_ARTIFACT", 503, method=method, game_id=gid) from None
            size = len(json_bytes(payload))
            if size < c.CACHE_BYTES and operation != "scenarios":
                while self.reply_bytes + size > c.CACHE_BYTES and self.replies:
                    self.reply_bytes -= self.replies.popitem(last=False)[1][1]
                self.replies[item] = payload, size
                self.reply_bytes += size
            return card.meta, payload

    def read_projection(self, card, operation, detail):
        if operation == "forecast":
            return card.team_card(*detail)
        if operation == "reconciliation":
            return card.reconciliation()
        if operation == "joint-events":
            return dict(events=card.joint_events())
        if operation == "scenarios":
            size, stream = detail[:2]
            sampler = detail[2] if len(detail) == 3 else "archived"
            if sampler == "corrected" and card.method != "PERSONAL":
                raise c.ServingError("SCENARIO_NOT_SUPPORTED", 409, method=card.method)
            return card.sample(size, stream, sampler=sampler)
        if operation == "sog-vector-nll":
            return card.full_shot_nll(*detail)
        if operation == "players":
            offset, limit = detail
            named = [(i, j) for i, ks in enumerate(card.keys) for j in range(len(ks)-4)]
            rosters = [card.row(i, j) for i, j in named[offset:offset+limit]]
            residuals = [card.row(i, j) for i, k in enumerate(card.keys) for j in range(len(k)-4, len(k))]
            return dict(named=rosters, named_total=len(named), limit=limit, offset=offset, residuals=residuals,
                        reconciliation=card.common_summary(), coordinates=[list(k) for k in card.keys])
        player, side, sog, goal, time = detail
        found = [(i, keys.index(player)) for i, keys in enumerate(card.keys)
                 if player in keys[:-4] and (side is None or side == ("HOME", "AWAY")[i])]
        if len(found) != 1:
            raise c.ServingError("NO_FORECAST_SUPPORT", 404, game_id=card.g, method=card.method, player_id=player)
        return card.row(*found[0], detail=True, thresholds=(sog, goal, time))

    def submit(self, gid, request):
        if request["information_mode"] == c.FUTURE or gid // 1000000 > 2025:
            raise c.ServingError("FUTURE_INPUT_UNAVAILABLE", 404, reasons=c.FUTURE_STATUS["reasons"], missing=c.FUTURE_STATUS["missing"])
        game = self.game(gid, c.HISTORY)
        method = self.selected_method(request["method"])
        if method != "PERSONAL" or not game["prepared_personal"]:
            raise c.ServingError("PREPARED_INPUT_UNAVAILABLE", 404, method=method)
        self.validate_request(game, method, request["law_version"], prepared=True)
        versions = dict(parameter_version=c.PARAMETER, implementation_version=c.r11.OPTIMIZED,
            numerical_execution_version=c.r11.NUMERICAL, recipe_id=recipe_id(game),
            exclusive_match_date=game["date"], home=game["teams"][0], away=game["teams"][1], season=game["season"])
        for key, wanted in versions.items():
            value = request.get(key)
            if value is not None and value != wanted:
                raise c.ServingError("VERSION_MISMATCH", 409, field=key)
        try:
            with self.lock:
                task = prepared_task(self.index, game, self.sources)
        except (OSError, KeyError, ValueError):
            raise c.ServingError("CORRUPT_ARTIFACT", 503, game_id=gid, method=method) from None
        return self.jobs.submit(task, retry=request["retry"])
