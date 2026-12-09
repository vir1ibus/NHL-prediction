from ice_engine.core.files import digest
from ice_engine.forecast.versions import ModelVersions as r11
from ice_engine.forecast.versions import Comparison as a1

STAGE = "serving"
SERIES = r11.SERIES
PROTOCOL = "PERSONAL_JOINT_SERVING_1_3"
SCHEMA = "nhl.serving.v1.3"
SCOPE = "REGULATION_P1_P3"
HISTORY = "reconstructed_history"
FUTURE = "prospective"
SPEC_SHA = "b7d6db710fb451c5a6350cea015f7722ce5da4dea72462ed837b227586d02a94"
INSTALL = "config/serving.json"
PARENT = "2026-12-02_f0208e129b9c44a3b2a43e1a5dbfe363"
PARENT_REL = f"models/training/{a1.STAGE}/{PARENT}"
RESEARCH_REPORT = "c2be46e536c9db4ff67eb0316ea780e60b4506b7ddc8b9f109c2802526ea0906"
BANK_MANIFEST = "7d8b5466b08e69d63b5245679a0b9f64d8de818fc68b3a131c97163a07176468"
PARAMETER = "e76564e0afeac56229176373897fab7e28c639fe85d480c206592c770e6e441b"
RESIDUALS = ("OTHER_SKATERS", "GOALIE_EVENTS", "UNKNOWN_AUTHOR", "OTHER_UNCLASSIFIED")
EVENTS = ("PLAYER_SOG_AND_HOME_GOALS", "TWO_PLAYER_SOG", *r11.r7.NEW_EVENTS)
MODELS = {
    "PERSONAL": r11.PERSONAL, "DRAW": r11.DRAW, "ANCHOR": r11.ANCHOR,
    "A11": r11.r5.A11, "DIRECT_V2": r11.r5.DIRECT, "EQUAL": r11.r7.EQUAL, "ROLE": r11.r7.ROLE,
    "MIX": r11.r5.MIX, "SIMPLE": r11.r5.SIMPLE,
}
LAWS = {name: r11.LAWS[method] for name, method in MODELS.items()}
MODEL_ALIASES = {**{method: name for name, method in MODELS.items()}, **{k: k for k in MODELS}}
FULL_MODELS = ("PERSONAL", "DRAW", "ANCHOR", "A11")
HISTORICAL_CONTROLS = ("B0_PLAYER", "B0_BU", "B0_TEAM", "SHAPE_MIX", "T7", "TIED_CONST",
                       "SPLIT_CONST", "VOL_CONST", "WDL_CLIMATE", "WDL_POSTHOC_1")
MEMORY_LIMIT = 16 * 1024**3
OS_RESERVE = 2 * 1024**3
CACHE_BYTES = 48 * 1024**2
QUEUE_SIZE = 3
JOB_TTL_SECONDS = 3600


def policy(application_ready):
    payload = dict(
        parent_application_default="A11_RATE_TIME",
        previous_installed_research_demonstration="DIRECT_SG_ANCHOR",
        previous_preferred_research_demonstration="DIRECT_SG_DRAW",
        research_model_selection=MODELS["PERSONAL"], demonstration_target=MODELS["PERSONAL"],
        application_default=MODELS["PERSONAL"] if application_ready else MODELS["ANCHOR"],
        implementation_selection="OPTIMIZED", application_scope="RESEARCH_DEMONSTRATION",
        installed_by="APPROVED_PERSONAL_MODEL" if application_ready else None,
        application_ready=application_ready, independent_evaluation="NOT_EVALUATED",
        H1_independent="NOT_EVALUATED", automatic_default_switch=False, automatic_next_stage=False,
        api_schema_version=SCHEMA, identity=dict(law=LAWS["PERSONAL"], parameter=PARAMETER,
            implementation=r11.OPTIMIZED, numerical=r11.NUMERICAL),
    )
    return payload | dict(serving_policy_version=digest(payload))

FUTURE_STATUS = dict(
    information_mode=FUTURE, status="FUTURE_INPUT_UNAVAILABLE", live_ready=False,
    locally_verified_fixtures=0, compatible_recipes=0, ready_forecasts=0, unavailable_inputs=None,
    reasons=["FUTURE_INPUT_UNAVAILABLE", "SEASON_PARAMETERS_UNAVAILABLE"],
    missing=["разрешённое локальное расписание без исходов",
             "проверенные до начала матча составы, признаки и командные компоненты",
             "замороженные совместимые параметры нового сезона",
             "отметки доступности источников и утверждённый проспективный протокол"],
    independent_evaluation="NOT_EVALUATED", count_scope="APPROVED_LOCAL_SOURCES_ONLY",
)

STATUS = {
    "OK": "Запрос выполнен.",
    "READY_ARCHIVED": "Доступен проверенный исторический прогноз.",
    "COMPUTABLE_FROM_PREPARED_INPUT": "Доступен проверенный предматчевой вход.",
    "NOT_AVAILABLE": "Для выбранного матча и метода данные недоступны.",
    "METHOD_NOT_ADMITTED": "Метод доступен в исследовательском разделе.",
    "VERSION_MISMATCH": "Указанная версия несовместима с зарегистрированным источником.",
    "CORRUPT_ARTIFACT": "Источник не прошёл проверку целостности.",
    "GAME_NOT_FOUND": "Матч не найден в выбранном календаре.",
    "AMBIGUOUS_GAME": "Найдено несколько матчей. Уточните ключ матча.",
    "INVALID_ARGUMENT": "Проверьте параметры запроса.",
    "NO_FORECAST_SUPPORT": "Игрок отсутствует в предматчевом списке выбранной версии.",
    "UNKNOWN_OBSERVATION": "Наблюдение не подтверждено.",
    "NOT_ESTIMABLE": "Значение не определяется по имеющимся данным.",
    "NOT_IMPLEMENTED": "Возможность отсутствует в принятой реализации.",
    "STRUCTURAL_ZERO": "Исход несовместим с математической поддержкой закона.",
    "NUMERICALLY_UNCERTAIN": "Численный режим не определяет точное значение.",
    "OK_APPROXIMATE": "Доступна оценка по воспроизводимым смешанным сценариям.",
    "OK_LOG_ONLY": "Вероятность представима в логарифмическом масштабе.",
    "POSITIVE_INFINITY": "У структурно невозможного исхода бесконечная отрицательная логарифмическая правдоподобность.",
    "NOT_EVALUATED": "Независимая оценка не проводилась.",
    "FUTURE_INPUT_UNAVAILABLE": "Подтверждённый предматчевой вход будущего матча отсутствует.",
    "SEASON_PARAMETERS_UNAVAILABLE": "Совместимые параметры сезона отсутствуют.",
    "JOINT_EVENT_NOT_SUPPORTED": "Произвольное событие недоступно для этого закона.",
    "SCENARIO_NOT_SUPPORTED": "Сценарии недоступны для выбранной версии или режима.",
    "USER_SCENARIO_NOT_SUPPORTED": "Изменение состава или минут не поддерживается.",
    "PREPARED_INPUT_UNAVAILABLE": "В реестре отсутствует совместимый предматчевой рецепт.",
    "COMPUTE_UNAVAILABLE": "Вычислитель временно недоступен.",
    "QUEUE_FULL": "Очередь вычислений заполнена.",
    "JOB_NOT_FOUND": "Задача не найдена или истёк срок её хранения.",
    "PENDING": "Задача в очереди.",
    "RUNNING": "Идёт расчёт.",
    "READY": "Расчёт завершён.",
    "FAILED": "Расчёт завершился ошибкой.",
    "INTERRUPTED": "Расчёт прерван.",
    "SUPERSEDED_EVALUATION": "Историческая версия оценки заменена исправленной.",
    "SERVING_READY_WITH_LIMITATIONS": "Исторические прогнозы и совместимые рецепты готовы. У новых матчей есть ограничения.",
    "ARCHIVED_SERVING_ONLY": "Работает чтение архива. Готовность расчёта из рецептов требует проверки.",
    "SERVING_BLOCKED": "Обязательная проверка серверной выдачи не пройдена.",
}


class ServingError(Exception):
    def __init__(self, status, code, **data):
        super().__init__(status)
        self.status, self.code, self.data = status, code, data


def require(condition, reason):
    if not condition:
        raise ValueError(reason)
