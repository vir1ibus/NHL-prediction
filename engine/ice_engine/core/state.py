from pathlib import Path
from config import paths

from ice_engine.audit.checks import _within
from .files import read_json
SERIES = "vkr_recon_v1"
TABLES = paths.TABLES.as_posix()


# В записи сохраняем исходный путь, расположение файла определяем при открытии
def inside(project, value):
    path = Path(value)
    relative = path.relative_to(project) if path.is_absolute() and path.is_relative_to(project) else path
    if relative.parts[:2] in (("artifacts", SERIES), ("artifacts", "model_tables")):
        if ".." in relative.parts:
            raise ValueError("Недопустимый путь к таблице модели")
        path = Path(TABLES).joinpath(*relative.parts[2:])
    else:
        path = paths.relocated(relative)
    return _within(project, path)


STATE_REL = f"research/{SERIES}/state.json"
SELECTION_STAGE = "selection"


class BlockedInput(ValueError):
    """Предпосылка не выполнена. Запуск завершается кодом 2."""


def read_state(project):
    path = inside(project, STATE_REL)
    return read_json(path) if path.is_file() else {
        "series_id": SERIES, "active_stage": "inventory", "spec_version": "1.1",
        "accepted_runs": [], "pending_review": [], "attempts": {}, "blocked_branches": [],
    }
