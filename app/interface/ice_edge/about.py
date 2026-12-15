import json
from datetime import datetime
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path

import streamlit as st

from services import model_registry

from .project import PROJECT
from .source import SourceError

# Для проверки показателей берём те же матчи из архива
EVALUATION = "a7f443d9319448118d38d706cd16631c43d6a1b4c787f313c59b443a5b3d1e7a"
SAVES_DIGEST = "c790485fbe192a4990ca7073c27a2227856058b6087ffcd84edcc0e16cf1570a"
SAMPLES = {
    "team_shots": ("TEAM_SOG", "VALID_V2", "CRPS"),
    "team_goals": ("TEAM_GOALS", "VALID_V2", "CRPS"),
    "player_goals": ("PLAYER_GOALS", "VALID_V2", "CRPS"),
    "shots": ("PLAYER_SOG", "VALID_V2", "CRPS"),
    "result": ("REGULATION_WDL", "VALID_V2", "NLL"),
    "time": ("PLAYER_POSITIVE_REG_SECONDS", "COMMON_UNCHANGED", "CRPS"),
}
REFERENCES = {
    "team_shots": ("TEAM_SOG_VOLUME", "A11_RATE_TIME"),
    "team_goals": ("TEAM_GOALS_MARGINAL", "DIRECT_SG_ANCHOR"),
    "player_goals": ("R7_GOALS_CRPS_DIRECT_SG_DRAW", "DIRECT_SG_DRAW"),
    "shots": ("SOG_CRPS_B0_PLAYER", "B0_PLAYER"),
    "result": ("WDL_NLL_DIRECT_SG_ANCHOR", "DIRECT_SG_ANCHOR"),
    "time": ("TIME_CRPS_A11_RATE_TIME", "A11_RATE_TIME"),
}
SCORES = Path(__file__).with_name("about_scores.json")


def _valid_number(x):
    return type(x) in (float, int) and isfinite(x) and x >= 0


def _aligned_comparison(scores, row, key, metric, item):
    target, cohort, _ = SAMPLES[key]
    panel = "R7_SHARED_GOAL_STREAMS" if key == "player_goals" else "FROZEN_FORECASTS_BY_TARGET"
    return (row.get("status") == "OK" and row.get("method") == "DRAW_GOAL_PERSONAL"
            and row.get("panel") == panel
            and row.get("years") == scores["seasons"] == [2024, 2025]
            and row.get("evaluation_version") == scores["evaluation"] and scores["evaluation"]
            and (row.get("target"), row.get("cohort"), row.get("metric"), row.get("reference"))
            == (target, cohort, metric, REFERENCES[key][1])
            and row.get("matches") == item["games"] and row.get("coordinates") == item["observations"]
            and _valid_number(row.get("method_loss")) and _valid_number(row.get("reference_loss")))


def comparisons(records, scores=None):
    if scores is None:
        scores = json.loads(SCORES.read_bytes())

    if (not isinstance(scores, dict) or scores.get("evaluation") != EVALUATION
            or scores.get("seasons") != [2024, 2025] or not isinstance(scores.get("metrics"), dict)
            or not isinstance(records, (list, tuple))):
        return {}

    rows = {}
    for row in records:
        if isinstance(row, dict) and isinstance(code := row.get("comparison_id"), str):
            rows[code] = row if code not in rows else {}
    metrics = {}
    for key, (code, _) in REFERENCES.items():
        item = scores["metrics"].get(key)
        metric = SAMPLES[key][2]
        row = rows.get(code, {})
        if not (isinstance(item, dict) and all(type(item.get(k)) is int for k in ("games", "observations"))
                and 0 < item["games"] <= item["observations"]
                and _valid_number(item.get("value")) and _valid_number(item.get("base")) and item["base"] > 0
                and _aligned_comparison(scores, row, key, metric, item)
                and isclose(row["method_loss"], item["value"], abs_tol=1e-9, rel_tol=0)):
            continue
        if key in ("shots", "time") and not all(_valid_number(item.get(k)) for k in ("mean", "median")):
            continue
        if key == "shots":
            point = rows.get("SOG_MAE_MEDIAN_B0_PLAYER", {})
            if not (_aligned_comparison(scores, point, key, "MAE_MEDIAN", item)
                    and isclose(point["method_loss"], item["median"], abs_tol=1e-9, rel_tol=0)):
                continue
        metrics[key] = dict(item, metric=metric)
    # Проверка выборки вратарей по всем оценкам одной версии
    saves = scores["metrics"].get("saves")
    if (len(metrics) == len(REFERENCES) and isinstance(saves, dict) and saves.get("sample") == "played"
            and sha256(json.dumps(saves, sort_keys=True).encode()).hexdigest() == SAVES_DIGEST):
        metrics["saves"] = dict(saves, metric="CRPS")
    return metrics


def local_stamp(raw, zone):
    try:
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo:
            local = dt.astimezone(zone)
            name = "МСК" if str(zone) == "Europe/Moscow" else local.tzname()
            return f"{local:%d.%m.%Y, %H:%M} {name}"
    except (TypeError, ValueError, OverflowError):
        pass
    return None


def load(path):
    return json.loads(path.read_bytes())


# До утверждения первой модели берём параметры сезона из реестра,
# а данные вратарей загружаем отдельно
def deployed(project, zone):
    training = project / "runtime/training"
    pointer = training / "active.json"
    state = load(pointer) if pointer.exists() else {}
    if state.get("run"):
        model = model_registry.current(project, state["season"])
        if not model or model["run"] != state["run"]:
            return None
        ticket = load(training / "approved" / (model["run"] + ".json"))
        return dict(version=local_stamp(ticket["approved_at"], zone), run=model["run"])

    directory = project / "data/forecasts/upcoming/detail_inputs"
    admissions = load(directory / "current.json")["admissions"]
    entry = admissions[max(admissions, key=int)]
    if state and (state["baseline"]["direct_fit"] != entry["direct_fit"] or
                  state["baseline"]["monthly"]["fit"] not in entry["team_time_fits"]):
        return None
    version = local_stamp(entry["registered_at"], zone)
    return dict(version=version, run=None)


@st.cache_resource(show_spinner=False)
def model_component():
    return st.components.v2.component("ice_model", js=Path(__file__).with_suffix(".mjs").read_text("utf-8"))


def model_overview(source, updated_at, zone, game=None, summary=None):
    try:
        metrics = comparisons(source.get("/api/evaluation")["data"]["comparisons"])
    except (SourceError, OSError, KeyError, TypeError, ValueError):
        metrics = {}
    dates = [["Расписание обновлено", local_stamp(updated_at, zone) or "Нет сведений"]]
    try:
        active = deployed(PROJECT, zone)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, AttributeError):
        active = None
    if game:
        release = summary if summary and summary.get("game_id") == game["game_id"] else {}
        origin = (release.get("context") or {}).get("origin")
        issued = release.get("issued_at") if origin != "HISTORICAL_RECONSTRUCTION" else None
        published = local_stamp(issued, zone)
        if published:
            dates.append(["Этот прогноз опубликован", published])
        elif origin == "HISTORICAL_RECONSTRUCTION":
            dates.append(["Этот прогноз", "Восстановлен по архиву"])
    if active and active["version"]:
        label = "Модель принята" if active["run"] else "Модель обновлена"
        dates.append([label, active["version"]])
    model_component()(key="ice_model_dialog" if game else "ice_model_page", isolate_styles=False,
                      data=dict(metrics=metrics, dates=dates,
                                game=game and game["game_id"]))
