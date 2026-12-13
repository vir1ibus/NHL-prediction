import argparse
import json
import sys
from pathlib import Path
from time import sleep

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "engine"))
sys.dont_write_bytecode = True

from services.fixtures import REFRESH
from services.moneypuck import refresh as refresh_calendar
from types import SimpleNamespace
from services.match_centre import MatchCentre
from services.activity import backfill
from services.moneypuck import supplement
from services.players import refresh as refresh_players
from services.direct_training import prepare_direct


def main(argv=None):
    parser = argparse.ArgumentParser(description="Источники и поиск игроков ICE / EDGE")
    commands = parser.add_subparsers(dest="command", required=True)
    history = commands.add_parser("activity", help="Подготовить историю без пересчёта прогнозов")
    history.add_argument("--once", action="store_true")
    history.add_argument("--game-id", type=int)
    history.add_argument("--limit", type=int, default=8)
    facts = commands.add_parser("observations", help="Обновить факты без прогнозов")
    facts.add_argument("--once", action="store_true")
    facts.add_argument("--game-id", type=int)
    facts.add_argument("--limit", type=int, default=36)
    commands.add_parser("schedule", help="Обновить расписание НХЛ без расчёта прогнозов")
    athlete_index = commands.add_parser("player-index", help="обновить поисковый индекс участия и предматчевых выпусков")
    athlete_index.add_argument("--phase", choices=("all", "facts", "future"), default="all")
    seed = commands.add_parser("prepare-season", help="подготовить сезонное дерево и проверить обучающие входы")
    seed.add_argument("--season", type=int, required=True)
    args = parser.parse_args(argv)
    if args.command == "activity":
        if args.limit < 1:
            parser.error("--limit должен быть положительным")
        result = backfill(ROOT, MatchCentre(SimpleNamespace(project=ROOT)), args.game_id, args.limit)
        print(json.dumps(result,ensure_ascii=False),flush=True)
        return int(bool(result["failed"]))
    if args.command == "observations":
        if args.limit < 1:
            parser.error("--limit должен быть положительным")
        while True:
            try:
                result = supplement(ROOT, season=args.game_id // 1000000 if args.game_id else None)
                print(json.dumps(result),flush=True)
            except (ValueError,OSError) as exc:
                print(str(exc),file=sys.stderr,flush=True)
                if args.once or args.game_id:
                    return 1
            if args.once or args.game_id:
                return 0
            sleep(REFRESH.total_seconds())
    if args.command == "schedule":
        result = refresh_calendar(ROOT)
        print(json.dumps({k:result.get(k) for k in ("complete","last_successful_at","errors","conflicts","first_date","last_date")},
                         ensure_ascii=False), flush=True)
        return 0 if result["complete"] else 1
    elif args.command == "player-index":
        print(json.dumps(refresh_players(ROOT, args.phase), ensure_ascii=False))
    elif args.command == "prepare-season":
        print(json.dumps(prepare_direct(ROOT, args.season), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
