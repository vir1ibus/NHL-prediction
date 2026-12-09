from contextlib import asynccontextmanager
from datetime import date
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, Path, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field

from ice_engine.forecast.runtime import contract as c
from ice_engine.forecast.runtime.registry import pinned
from ice_engine.ratings import outcome_forecast

GameId = Annotated[int, Path(ge=1, le=9999999999)]
PlayerId = Annotated[int, Path(ge=1, le=999999999)]
Mode = Literal["reconstructed_history", "prospective"]
Scope = Literal["REGULATION_P1_P3"]
Text = Annotated[str, Query(min_length=1, max_length=128)]
Version = Annotated[str, Query(pattern=r"^[a-f0-9]{64}$")]
Hash = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Offset = Annotated[int, Query(ge=0, le=30000)]
Limit = Annotated[int, Query(ge=1, le=200)]
Count = Annotated[int, Query(ge=0, le=10000)]
JobId = Annotated[str, Path(pattern=r"^[a-f0-9]{64}$")]
ERR = {
    404: {"description": "Указанный объект или поддержка отсутствуют."},
    409: {"description": "Несовместимая версия, метод или неоднозначный ключ."},
    422: {"description": "Некорректный аргумент."},
    503: {"description": "Источник или вычислитель недоступен."},
}


class ComputeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    method: str = Field(default="PERSONAL", min_length=1, max_length=64)
    information_mode: Mode = c.HISTORY
    stat_scope: Scope = c.SCOPE
    recipe_id: Hash | None = None
    law_version: Hash | None = None
    parameter_version: Hash | None = None
    implementation_version: Hash | None = None
    numerical_execution_version: Hash | None = None
    exclusive_match_date: date | None = None
    home: str | None = Field(default=None, pattern=r"^[A-Z]{2,3}$")
    away: str | None = Field(default=None, pattern=r"^[A-Z]{2,3}$")
    season: int | None = Field(default=None, ge=1900, le=2200)
    retry: bool = False


class ScenarioRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    size: int = Field(default=96, ge=1, le=2048)
    stream: Literal[0, 1] = 0
    sampler: Literal["archived", "corrected"] | None = None


class ShotVector(BaseModel):
    model_config = ConfigDict(extra="forbid")
    coordinate_sha256: Hash
    home: list[Annotated[int, Field(strict=True, ge=0, le=160)]] = Field(min_length=4, max_length=80)
    away: list[Annotated[int, Field(strict=True, ge=0, le=160)]] = Field(min_length=4, max_length=80)

CellCount = Annotated[int, Field(strict=True, ge=0, le=160)]
NamedCounts = Annotated[list[CellCount], Field(max_length=76)]
Candidate = Literal["SHOTS_60_TAIL", "TEAM_SCORE_CONDITIONAL", "SHOTS_60_TEAM_CONDITIONAL"]


class CandidateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    shots: tuple[CellCount, CellCount] | None = None
    goals: tuple[CellCount, CellCount] | None = None
    scenarios: int = Field(default=0, strict=True, ge=0, le=256)
    stream: Literal[0, 1] = 0
    shot_vector: ShotVector | None = None
    named_shots: tuple[NamedCounts, NamedCounts] | None = None
    named_goals: tuple[NamedCounts, NamedCounts] | None = None
    named_coordinate_sha256: Hash | None = None


def options(method: Text | None = None, information_mode: Mode = c.HISTORY,
            stat_scope: Scope = c.SCOPE, law_version: Version | None = None,
            forecast_version: Version | None = None, job_id: Version | None = None):
    return dict(method=method, information_mode=information_mode, stat_scope=stat_scope, law_version=law_version,
                forecast_version=forecast_version, job_id=job_id)

QueryOptions = Annotated[dict, Depends(options)]


class _ForecastRoutes:
    def __init__(self, store):
        self.store = store

    def register(self, app):
        app.middleware('http')(self.request_id)
        app.exception_handler(c.ServingError)(self.serving_error)
        app.exception_handler(RequestValidationError)(self.invalid_argument)
        app.exception_handler(KeyError)(self.local_failure)
        app.exception_handler(OSError)(self.local_failure)
        app.exception_handler(ValueError)(self.local_failure)
        app.get('/health')(self.health)
        app.get('/api/models')(self.models)
        app.post('/api/games/{game_id}/candidates/{model}', responses=ERR)(self.candidate)
        app.get('/api/games', responses=ERR)(self.games)
        app.get('/api/games/resolve', responses=ERR)(self.resolve)
        app.get('/api/games/{game_id}', responses=ERR)(self.game)
        app.get('/api/games/{game_id}/outcome-forecast', responses=ERR)(self.outcome)
        app.get('/api/games/{game_id}/forecast', responses=ERR)(self.forecast)
        app.get('/api/games/{game_id}/players', responses=ERR)(self.players)
        app.get('/api/games/{game_id}/players/{player_id}', responses=ERR)(self.player)
        app.get('/api/games/{game_id}/reconciliation', responses=ERR)(self.reconciliation)
        app.get('/api/games/{game_id}/joint-events', responses=ERR)(self.joint_events)
        app.post('/api/games/{game_id}/joint-event', responses=ERR)(self.custom_joint)
        app.post('/api/games/{game_id}/user-roster', responses=ERR)(self.custom_roster)
        app.post('/api/games/{game_id}/scenarios', responses=ERR)(self.scenarios)
        app.post('/api/games/{game_id}/sog-vector-nll', responses=ERR)(self.shot_vector)
        app.post('/api/games/{game_id}/compute', responses=ERR, status_code=202)(self.compute)
        app.get('/api/jobs/{job_id}', responses=ERR)(self.job)
        app.delete('/api/jobs/{job_id}', responses=ERR)(self.cancel)
        app.get('/api/games/{game_id}/observations', responses=ERR)(self.observations)
        app.get('/api/evaluation', responses=ERR)(self.evaluation)
        app.get('/api/evaluation/scores', responses=ERR)(self.scores)
        app.get('/api/evaluation/hypotheses', responses=ERR)(self.hypotheses)
        app.get('/api/evaluation/claims', responses=ERR)(self.claims)
        app.get('/api/evaluation/report', responses=ERR, response_class=PlainTextResponse)(self.report)

    @asynccontextmanager
    async def lifespan(self, app):
        try:
            yield
        finally:
            self.store.close()

    async def request_id(self, request, call_next):
        request.state.request_id = uuid4().hex
        reply = await call_next(request)
        reply.headers["X-Request-ID"] = request.state.request_id
        return reply

    def envelope(self, request, data=None, status="OK", **meta):
        return dict(request_id=request.state.request_id, api_schema_version=c.SCHEMA, status=status,
                    serving_policy_version=self.store.policy["serving_policy_version"],
                    **meta, data=data)

    async def serving_error(self, request, error):
        return JSONResponse(self.envelope(request, error.data, error.status, message=c.STATUS[error.status]), status_code=error.code)

    async def invalid_argument(self, request, error):
        fields = ["/".join(map(str, issue["loc"])) for issue in error.errors()]
        result = self.envelope(request, {"fields": fields}, "INVALID_ARGUMENT", message=c.STATUS["INVALID_ARGUMENT"])
        return JSONResponse(result, status_code=422)

    async def local_failure(self, request, error):
        return JSONResponse(self.envelope(request, None, "CORRUPT_ARTIFACT",
                                     message=c.STATUS["CORRUPT_ARTIFACT"]), status_code=503)

    def forecast_reply(self, request, gid, query_options, operation, info=()):
        meta, result = self.store.projection(gid, query_options, operation, info)
        corrected = operation == "scenarios" and len(info) == 3 and info[2] == "corrected"
        state = "READY" if corrected or meta["operation"] == "COMPUTE_PREPARED" else "READY_ARCHIVED"
        return self.envelope(request, result, state, **meta)

    def evaluation_reply(self, request, result):
        identity, status, contents = result
        return self.envelope(request, contents, status, information_mode="retrospective_evaluation",
                        stat_scope=c.SCOPE, known_outcome_used_for_forecast=False, **identity)

    def health(self, request: Request):
        return self.envelope(request, self.store.health())

    def models(self, request: Request):
        return self.envelope(request, self.store.models() | {"match_outcome_models": ["PERSONAL_ELO", "ELO"],
                        "match_outcome_route": "/api/games/{game_id}/outcome-forecast"})

    def candidate(self, request: Request, game_id: GameId, model: Candidate, query: CandidateRequest):
        if (query.shots is None) != (query.goals is None):
            raise c.ServingError("INVALID_ARGUMENT", 422, argument="shots and goals must be specified together")
        named = (query.named_shots, query.named_goals, query.named_coordinate_sha256)
        if any(x is not None for x in named) and (any(x is None for x in named) or query.shots is None):
            raise c.ServingError("INVALID_ARGUMENT", 422, argument="named counts, coordinate, shots and goals required")
        data = self.store.candidate(game_id, model, query.shots, query.goals, query.scenarios, query.stream,
                               query.shot_vector, *named)
        return self.envelope(request, data, data["status"], game_id=game_id, information_mode=c.HISTORY, stat_scope=c.SCOPE)

    def games(self, request: Request, offset: Offset = 0, limit: Limit = 30, season: int | None = None,
              day: Annotated[date | None, Query(alias="date")] = None, club: Text | None = None,
              information_mode: Mode = c.HISTORY, method: Text | None = None,
              availability: Literal["READY_ARCHIVED", "NOT_AVAILABLE", "COMPUTABLE_FROM_PREPARED_INPUT"] | None = None):
        by_method = self.store.selected_method(method, required_full=False)
        query = dict(information_mode=information_mode, season=season, day=day.isoformat() if day else None,
                     club=club, method=by_method, availability=availability)
        status = "FUTURE_INPUT_UNAVAILABLE" if information_mode == c.FUTURE else "OK"
        return self.envelope(request, self.store.list(query, offset, limit), status, information_mode=information_mode, stat_scope=c.SCOPE)

    def resolve(self, request: Request, day: Annotated[date, Query(alias="date")], team_a: Text | None = None, team_b: Text | None = None,
                home: Text | None = None, away: Text | None = None, information_mode: Mode = c.HISTORY):
        oriented = bool(home and away and not team_a and not team_b)
        if not (oriented or team_a and team_b and not home and not away):
            raise c.ServingError("INVALID_ARGUMENT", 422, argument="home+away or team_a+team_b")
        result = self.store.resolve(day.isoformat(), home if oriented else team_a, away if oriented else team_b, oriented, information_mode)
        return self.envelope(request, result, result["status"] if information_mode == c.FUTURE else "OK",
                        game_id=result["game_id"], information_mode=information_mode, stat_scope=c.SCOPE)

    def game(self, request: Request, game_id: GameId, information_mode: Mode = c.HISTORY):
        return self.envelope(request, self.store.summary(self.store.game(game_id, information_mode)), game_id=game_id,
                        information_mode=information_mode, stat_scope=c.SCOPE)

    def outcome(self, request: Request, game_id: GameId, source: Literal["archive", "nhl", "moneypuck"] = "archive",
                job_id: Version | None = None):
        data = outcome_forecast(self.store, game_id, source, job_id)
        return self.envelope(request, data, game_id=game_id, method=data["method"], stat_scope=c.SCOPE,
                        information_mode=data["information_mode"])

    def forecast(self, request: Request, game_id: GameId, query_options: QueryOptions, score_home: Count = 2, score_away: Count = 1,
                 display_home_max: Count | None = None, display_away_max: Count | None = None,
                 joint_sog_home: Count | None = None, joint_sog_away: Count | None = None,
                 joint_goals_home: Count | None = None, joint_goals_away: Count | None = None):
        limits = display_home_max, display_away_max
        v = (joint_sog_home, joint_sog_away, joint_goals_home, joint_goals_away)
        if (limits.count(None) == 1 or 0 < v.count(None) < 4 or
                v[0] is not None and max(v) > 160):
            raise c.ServingError("INVALID_ARGUMENT", 422, reason="PROVIDE_COMPLETE_COUNTS_WITHIN_POINT_QUERY_LIMIT")
        return self.forecast_reply(request, game_id, query_options, "forecast", (None if limits[0] is None else limits,
            (score_home, score_away), None if v[0] is None else (v[:2], v[2:])))

    def players(self, request: Request, game_id: GameId, query_options: QueryOptions, offset: Offset = 0, limit: Limit = 50):
        return self.forecast_reply(request, game_id, query_options, "players", (offset, limit))

    def player(self, request: Request, game_id: GameId, player_id: PlayerId, query_options: QueryOptions,
               side: Literal["HOME", "AWAY"] | None = None, sog_at_least: Count | None = None,
               goals_at_least: Count | None = None, seconds_at_least: Count | None = None):
        return self.forecast_reply(request, game_id, query_options, "player", (player_id, side, sog_at_least, goals_at_least, seconds_at_least))

    def reconciliation(self, request: Request, game_id: GameId, query_options: QueryOptions):
        return self.forecast_reply(request, game_id, query_options, "reconciliation")

    def joint_events(self, request: Request, game_id: GameId, query_options: QueryOptions):
        return self.forecast_reply(request, game_id, query_options, "joint-events")

    def custom_joint(self, request: Request, game_id: GameId):
        self.store.game(game_id, c.HISTORY)
        raise c.ServingError("JOINT_EVENT_NOT_SUPPORTED", 409)

    def custom_roster(self, request: Request, game_id: GameId):
        self.store.game(game_id, c.HISTORY)
        raise c.ServingError("USER_SCENARIO_NOT_SUPPORTED", 409)

    def scenarios(self, request: Request, game_id: GameId, query_options: QueryOptions, params: ScenarioRequest = ScenarioRequest()):
        sampler = params.sampler or ("corrected" if query_options["job_id"] and self.store.selected_method(query_options["method"]) == "PERSONAL" else "archived")
        return self.forecast_reply(request, game_id, query_options, "scenarios", (params.size, params.stream, sampler))

    def shot_vector(self, request: Request, game_id: GameId, query_options: QueryOptions, params: ShotVector):
        return self.forecast_reply(request, game_id, query_options, "sog-vector-nll",
                              ((tuple(params.home),tuple(params.away)),params.coordinate_sha256))

    def compute(self, request: Request, game_id: GameId, params: ComputeRequest = ComputeRequest()):
        state = self.store.submit(game_id, params.model_dump(mode="json"))
        status = state["status"]
        return JSONResponse(self.envelope(request, state, status, game_id=game_id, method="PERSONAL",
            message=c.STATUS[status]), status_code=202 if status in ("PENDING", "RUNNING") else 200)

    def job(self, request: Request, job_id: JobId):
        state = self.store.jobs.get(job_id)
        return self.envelope(request, state, state["status"], game_id=state["game_id"], job_id=job_id, method="PERSONAL",
                        message=c.STATUS[state["status"]])

    def cancel(self, request: Request, job_id: JobId):
        state = self.store.jobs.cancel(job_id)
        return self.envelope(request, state, state["status"], game_id=state["game_id"], job_id=job_id, method="PERSONAL",
                        message=c.STATUS[state["status"]])

    def observations(self, request: Request, game_id: GameId):
        data = self.store.observations.get(self.store.game(game_id, c.HISTORY))
        return self.envelope(request, data, data["status"], game_id=game_id, observation_version=data["observation_version"],
                        source="SEPARATE_OBSERVATION_REGISTRY", stat_scope=c.SCOPE)

    def evaluation(self, request: Request, view: Text | None = None, target: Text | None = None, metric: Text | None = None,
                   cohort: Text | None = None, panel: Text | None = None, candidate: Text | None = None,
                   control: Text | None = None, season: int | None = None,
                   offset: Offset = 0, limit: Limit = 100):
        params = dict(target=target, metric=metric, cohort=cohort, panel=panel, method=c.MODELS.get(candidate, candidate),
                      reference=c.MODELS.get(control, control), years=season)
        filters = {k: v for k, v in params.items() if v is not None}
        return self.evaluation_reply(request, self.store.evaluation.query(view, filters, offset, limit))

    def scores(self, request: Request, view: Text | None = None, category: Literal["final", "point", "intervals"] = "final",
               target: Text | None = None, metric: Text | None = None, scope: Text | None = None,
               method: Text | None = None, offset: Offset = 0, limit: Limit = 50):
        params = dict(target=target, metric=metric, scope=scope, method=c.MODELS.get(method, method))
        return self.evaluation_reply(request, self.store.evaluation.scores(view,
            {k: v for k, v in params.items() if v is not None}, offset, limit, category))

    def hypotheses(self, request: Request, view: Text | None = None):
        return self.evaluation_reply(request, self.store.evaluation.hypotheses(view))

    def claims(self, request: Request, view: Text | None = None, claim_id: Text | None = None,
               target: Text | None = None, panel: Text | None = None, offset: Offset = 0, limit: Limit = 100):
        return self.evaluation_reply(request, self.store.evaluation.claims(view, claim_id, target, panel, offset, limit))

    def report(self, request: Request):
        path = self.store.project / c.PARENT_REL / "research_report.md"
        return pinned(self.store.project, path, c.RESEARCH_REPORT).read_text(encoding="utf-8-sig")


def create_app(store):
    routes = _ForecastRoutes(store)
    app = FastAPI(title="NHL · локальный совместный прогноз", version=c.SCHEMA,
                  docs_url=None, redoc_url=None, lifespan=routes.lifespan)
    routes.register(app)
    return app
