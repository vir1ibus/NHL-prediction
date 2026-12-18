from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "engine")]

from services import HISTORICAL_DIRECTORY, results as local, results as results
from ice_engine.core.files import read_json


def check(project):
    schedule = read_json(project / "data/moneypuck/schedule/current.json")
    with closing(results.connect(project / "data/database/calendar.sqlite")) as db:
        history = {game_id: json.loads(raw) for game_id, raw in db.execute(
            "SELECT gid,identity FROM games WHERE game_type=2")}
    with closing(results.connect(project / results.ARCHIVE)) as db:
        excluded = {row[0] for row in db.execute("SELECT game_id FROM games WHERE game_type=2 AND eligible_team=0")}
    with closing(results.connect(project / results.DATABASE)) as db:
        if db.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
            raise ValueError("Повреждена база результатов")
        years = db.execute("SELECT DISTINCT season FROM results ORDER BY season").fetchall()
        before = db.execute("SELECT value FROM meta WHERE name='version'").fetchone()[0]
    seasons, errors, incomplete, separate = {}, {}, [], []
    for (year,) in years:
        counts = Counter()
        for game_id, row in results.summaries(project, year).items():
            try:
                fixture = schedule["games"].get(str(game_id), {}).get("game") or history[game_id]
                facts = local.observations(project, game_id, schedule)
                expected_source = "LOCAL_CORRECTION" if row["source"] == "LOCAL_CORRECTION" else "MONEYPUCK"
                if (not facts or facts.get("source") != expected_source or facts["known_fact_used_for_forecast"]
                        or facts["identity"] != local.canonical_game(fixture) or facts["scope"] != local.SCOPE):
                    raise ValueError("Матч или источник не совпадает с записью в базе")
                expected = {metric: row[metric] for metric in ("goals", "shots") if row[metric] is not None}
                if facts["teams"] != expected:
                    raise ValueError("Командные показатели не совпадают с опубликованными")
                for person in facts["players"] + facts["goalies"]:
                    if not facts["fact_version"] or person["fact_version"] != facts["fact_version"]:
                        raise ValueError("Личная статистика другой редакции")
                    if person.get("time") is not None and not 0 <= person["time"] <= 3600:
                        raise ValueError("Время вне трёх периодов")
                for goalie in facts["goalies"]:
                    if goalie["saves"] is not None and goalie["shots"] - goalie["against"] != goalie["saves"]:
                        # Расхождения сохраняем в отчёте. Для каждой поправки
                        # проверяем исходную строку
                        basis = goalie.get("saves_basis")
                        if not basis or basis != dict(source="MONEYPUCK", shots=goalie["shots"]+1,
                                                       against=goalie["against"], saves=goalie["saves"]):
                            raise ValueError("Ошибка расчёта числа сейвов")
                        if basis["shots"] - basis["against"] != goalie["saves"]:
                            raise ValueError("Сейвы не совпали с исходными значениями")
                        if basis != results.saves_basis(project, row, goalie):
                            raise ValueError("Не подтверждён источник расчёта сейвов")
                        separate.append(game_id)
                        counts["separate_saves"] += 1
                counts["games"] += 1
                counts["goals"] += "goals" in expected
                counts["shots"] += "shots" in expected
                counts["previously_excluded"] += game_id in excluded
                counts["skaters_both"] += len({r["side"] for r in facts["players"] if r.get("shots") is not None}) == 2
                counts["saves_both"] += len({r["side"] for r in facts["goalies"] if r["saves"] is not None}) == 2
                if "shots" not in expected:
                    incomplete.append(game_id)
            except Exception as exc:
                errors[game_id] = str(exc)
        seasons[year] = counts
    with closing(results.connect(project / results.DATABASE)) as db:
        if db.execute("SELECT value FROM meta WHERE name='version'").fetchone()[0] != before:
            raise ValueError("Данные обновились во время проверки")
    return dict(version=before, totals=sum(seasons.values(), Counter()), seasons=seasons,
                missing_shots=incomplete, separate_saves=sorted(separate), errors=errors)


if __name__ == "__main__":
    report = check(ROOT)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    sys.exit(1 if report["errors"] else 0)
