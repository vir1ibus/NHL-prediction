HISTORICAL_DIRECTORY = "data/forecasts/upcoming/historical"
DETAIL_INPUT_DIRECTORY = "data/forecasts/upcoming/detail_inputs"
SEASON_CALENDARS = f"{DETAIL_INPUT_DIRECTORY}/calendar"
ABSENT = (OSError, KeyError, TypeError, ValueError)


# Подключаем изолированный вычислительный пакет при запуске служебных команд
import sys
from config.paths import ENGINE, ROOT

if str(ROOT / ENGINE) not in sys.path:
    sys.path.insert(0, str(ROOT / ENGINE))
