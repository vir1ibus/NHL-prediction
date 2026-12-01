import os
from pathlib import Path

# Настройка портов сайта и API
STAGING = os.environ.get("ICE_EDGE_PROFILE") == "staging"
SITE_PORT, API_PORT = (8511, 8010) if STAGING else (8501, 8000)
SITE_URL = f"http://127.0.0.1:{SITE_PORT}"
API_URL = f"http://127.0.0.1:{API_PORT}"


ROOT = Path(__file__).resolve().parents[1]
APP = Path("app")
ENGINE = Path("engine")
CONFIG = Path("config")
LOGS = Path("runtime/logs")
MODELS = Path("models")
INPUTS = MODELS / "training"
TABLES = MODELS / "parameters"
GOALIES = MODELS / "goalies"
R1 = GOALIES / "baseline"
DATABASES = Path("data/database")
FORECASTS = DATABASES / "forecasts.sqlite"
CALENDAR = DATABASES / "calendar.sqlite"
MONEYPUCK = DATABASES / "moneypuck.sqlite"
RESULTS = DATABASES / "results.sqlite"
PLAYERS = DATABASES / "players.sqlite"


# Преобразуем пути при чтении, чтобы сохранить подписи прогнозов
_MOVED = {
    "artifacts/model_tables": TABLES,
    "artifacts/goalies": GOALIES,
    "research/goalies_r1": R1,
    "model_inputs": INPUTS,
    "configs": CONFIG,
    "src/ice_engine": ENGINE / "ice_engine",
    "data/forecasts/forecasts.sqlite": FORECASTS,
    "data/forecasts/upcoming/historical/calendar.sqlite": CALENDAR,
    "data/prepared/moneypuck.sqlite": MONEYPUCK,
    "data/prepared/moneypuck_results.sqlite": RESULTS,
    "data/player_search/index.sqlite3": PLAYERS,
}


def relocated(value):
    path = Path(value)
    if path.is_absolute():
        return path
    for count in (5, 4, 3, 2, 1):
        if len(path.parts) >= count:
            target = _MOVED.get("/".join(path.parts[:count]))
            if target is not None:
                if ".." in path.parts:
                    raise ValueError("Недопустимый путь к сохранённым данным")
                return target.joinpath(*path.parts[count:])
    return path
