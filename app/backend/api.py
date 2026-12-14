import sys
from datetime import date
from pathlib import Path
from threading import Lock, Thread
from time import monotonic
from typing import Literal
from zoneinfo import ZoneInfoNotFoundError

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "engine"))
sys.dont_write_bytecode = True

from ice_engine.forecast.runtime.cli import installed_runtime, setup

setup(ROOT)


import uvicorn
from fastapi import HTTPException, Query
from fastapi.responses import JSONResponse
from starlette.middleware.gzip import GZipMiddleware

from config.paths import API_PORT
from engine.goalies.serving import view as research_view
from ice_engine.core.files import digest, state_lock
from ice_engine.forecast.runtime.contract import SCHEMA as SERVING_SCHEMA
from ice_engine.forecast.runtime.http import create_app
from ice_engine.forecast.runtime.service import Serving
from services import players
from services.forecast_readiness import future_readiness
from services.match_centre import SCHEMA, MatchCentre
from services.outcome_policy import load_policy
from services.results import observations
from services.releases import POLICY
from services.ui_build import BUILD, build_sha


class _MatchRoutes:
    def __init__(self, service):
        self.service = service
        self.health = service.health
        self.store = getattr(service, "release_store", None)
        self.build = build_sha(service.project)
        self.config = dict(build=BUILD, source=self.build, policy=load_policy(service.project).version,
                           selection=POLICY, serving=service.policy["serving_policy_version"])
        self.config["config_sha256"] = digest(self.config)
        self.lock = Lock()
        self.audit = dict(running=False, expires=0., result=None)
        self.centre = MatchCentre(service)

    def register(self, app):
        app.get('/api/match-centre/build')(self.runtime_build)
        app.middleware('http')(self.enforce_release)
        app.get('/api/match-centre/selection/{game_id}')(self.selection)
        app.get('/api/match-centre/releases')(self.centre_releases)
        app.get('/api/match-centre/releases/{game_id}')(self.centre_release)
        app.get('/api/match-centre/releases/{game_id}/players/{player_id}')(self.centre_player)
        app.get('/api/match-centre/coverage')(self.centre_coverage)
        app.get('/api/match-centre/observations/{game_id}')(self.centre_observations)
        app.get('/api/match-centre/goalies/{game_id}')(self.goalie_research)
        app.get('/api/match-centre/player-directory')(self.centre_player_directory)
        app.get('/api/match-centre/player-games/{player_id}')(self.centre_player_games)

    def verify_coverage(self):
        try:
            result = future_readiness(self.service.project, store=self.store, compact_only=True)
        except Exception as exc:
            result = dict(live_ready=False, audit_error=type(exc).__name__)
        with self.lock:
            self.audit.update(running=False, result=result, expires=monotonic()+300)

    def published_health(self):
        with self.lock:
            if not self.audit["running"] and monotonic() >= self.audit["expires"]:
                self.audit.update(running=True, result=None)
                Thread(target=self.verify_coverage,daemon=True).start()
            observed = self.audit["result"] or dict(live_ready=False,checking=True)
        data = self.health()
        return data | {"prepared_input_compute_ready":False, "future_live_ready": observed["live_ready"], "match_centre_schema": SCHEMA,
                       "player_calendar_schema": players.SCHEMA, "interface_build": BUILD, "interface_source_sha256": self.build,
                       "future": data["future"] | observed | {"status": "CHECKING" if observed.get("checking") else "READY" if observed["live_ready"] else
                                                              "FUTURE_INPUT_UNAVAILABLE"}}

    def centre_response(self, data):
        return JSONResponse({"api_schema_version": SERVING_SCHEMA, "view_schema": SCHEMA, "status": "OK",
                             "serving_policy_version": self.service.policy["serving_policy_version"], "data": data})

    def runtime_build(self):
        return self.centre_response(self.config)

    async def enforce_release(self, request, call_next):
        path=request.url.path
        if path.startswith(("/api/match-centre/releases", "/api/upcoming/releases")):
            q=request.query_params
            permitted={"ids","view","version","metric","side","offset","limit","home_goals","away_goals",
                       "home_shots","away_shots","model","method","mode","scope","release_id"}
            if (set(q)-permitted
                    or any(q.get(k,"PERSONAL") not in ("PERSONAL","DRAW_GOAL_PERSONAL") for k in ("method","model"))
                    or q.get("mode","MAIN")!="MAIN" or q.get("scope","REGULATION_P1_P3")!="REGULATION_P1_P3"
                    or len(q.getlist("version"))>1 or "release_id" in q and q["release_id"]!=q.get("version")):
                return JSONResponse({"status":"INCOMPATIBLE_FORECAST_CONTEXT","detail":"Use one PERSONAL version for all coordinates"},409)
        return await call_next(request)

    def selection(self, game_id:int, purpose:Literal["main_display","evaluation","historical_evaluation"]="main_display",
                  version:str | None=Query(None,pattern=r"^[a-f0-9]{64}$"),as_of:str | None=None,model_policy_id:str | None=None):
        try:
            result=self.centre._reader().resolve_release(game_id,purpose=purpose,requested_release_id=version,
                                                   as_of=as_of,model_policy_id=model_policy_id)
        except ValueError as exc:
            raise HTTPException(422,str(exc)) from exc
        return self.centre_response({k:v for k,v in result.items() if k not in ("detail","outcome")})

    def centre_releases(self, ids: str = Query(max_length=1099, pattern=r"^[0-9]{10}(,[0-9]{10})*$")):
        return self.centre_response(self.centre.summaries(map(int, ids.split(","))))

    def centre_release(self, game_id: int, version: str | None = Query(default=None, pattern=r"^[a-f0-9]{64}$"),
                       view: str = Query(default="full", pattern=r"^(full|summary|overview|roster)$")):
        return self.centre_response(self.centre.release(game_id, version, view=view))

    def centre_player(self, game_id: int, player_id: int, side: str = Query(pattern=r"^(HOME|AWAY)$"),
                      version: str = Query(pattern=r"^[a-f0-9]{64}$"),
                      metric: str | None = Query(default=None, pattern=r"^(shots|goals|time)$")):
        return self.centre_response(self.centre.release(game_id, version, player_id=player_id, side=side, metric=metric))

    def centre_coverage(self, hours: int = Query(168, ge=1, le=168)):
        return self.centre_response(self.centre.coverage(hours))

    def centre_observations(self, game_id: int):
        return self.centre_response(observations(self.service.project, game_id, self.centre._reader().calendar))

    def goalie_research(self, game_id: int, version: str = Query(pattern=r"^[a-f0-9]{64}$"),
                        view: Literal["summary", "roster", "player"] = "summary",
                        research: str | None = Query(default=None, pattern=r"^[a-f0-9]{64}$"),
                        side: Literal["HOME", "AWAY"] | None = None, player_id: int | None = Query(default=None, ge=-1),
                        metric: Literal["saves", "shots", "against", "goals", "time"] | None = None):

        return self.centre_response(research_view(self.service.project, game_id, version, view, reader=self.centre._reader(), research=research,
                                              side=side, player_id=player_id, metric=metric))

    def centre_player_directory(self, q: str = Query(min_length=1, max_length=100)):
        return self.centre_response(players.directory(self.service.project, q))

    def centre_player_games(self, player_id: int, group: Literal["played", "upcoming", "current"], day: date | None = None,
                            club: str | None = Query(default=None, pattern=r"^[A-Z]{2,4}$"),
                            team_query: str | None = Query(default=None, max_length=100),
                            zone: str = Query(default="Europe/Moscow", max_length=80),
                            limit: int = Query(default=17, ge=1, le=4096)):
        try:
            data = players.games_for(self.service.project, player_id, group, club=club, day=day, team_query=team_query,
                                           zone=zone, limit=limit, reader=self.centre._reader() if group != "played" else None)
        except (ValueError, ZoneInfoNotFoundError) as error:
            raise HTTPException(422, "Unknown calendar time zone") from error
        return self.centre_response(data)


def application(service):
    routes = _MatchRoutes(service)
    service.health = routes.published_health
    app = create_app(service)
    # Оставляем запросы на чтение календаря, статистики и описания модели
    allowed = {"/health", "/api/games", "/api/games/resolve", "/api/games/{game_id}",
               "/api/games/{game_id}/observations", 
                "/api/evaluation",
               "/api/evaluation/scores", "/api/evaluation/hypotheses", "/api/evaluation/claims"}
    app.router.routes[:] = [r for r in app.router.routes if r.path in allowed and "GET" in r.methods]
    app.add_middleware(GZipMiddleware, minimum_size=2048, compresslevel=2)
    routes.register(app)
    return app


def serve(port, log_level):
    _, path = installed_runtime(ROOT)
    with state_lock(path / "jobs", wait=False):
        service = Serving(ROOT, path)
        try:
            uvicorn.run(application(service), host="127.0.0.1", port=port, log_level=log_level, ws="none",
                        access_log=False, proxy_headers=False, timeout_graceful_shutdown=20)
        finally:
            service.close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=API_PORT)
    serve(parser.parse_args().port, "warning")
