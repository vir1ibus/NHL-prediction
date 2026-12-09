from collections import Counter
from ice_engine.core.state import inside
from ice_engine.forecast.runtime import engine


class PreparedGuard(engine.SourceGuard):
    """В R10 разрешаем чтение только указанных таблиц SQLite.
    Результат целевого матча исключаем."""

    def __init__(self, project, task, output=None):
        self.allow = {inside(project, p).as_uri().casefold(): set(r["tables"]) for p, r in task["allow"].items()}
        self.output = str(output) if output else None
        self.output_uri = output.as_uri().casefold() if output else None
        self.game_id = task["game"]["game_id"]
        self.attempts = []
        self.opens = Counter()
        self.read_tables = Counter()
        self.network_attempts = 0
