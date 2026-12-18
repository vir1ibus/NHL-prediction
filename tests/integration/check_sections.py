import gzip
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "engine")]

from app.backend.assembly import restored
from app.backend.database import connect, fetch
from app.backend.database import read_part
from services.match_centre import player_summary
from services.releases import Reader


def _read_part_for_game(kind, gid, version, part):
    return read_part(ROOT, kind, gid, version, part)


def verify(kind, gid, version, path):
    packed = (fetch(ROOT, kind, version, gid=gid) if kind == "live"
              else restored(ROOT, kind, gid, version, packed=True))
    if path.is_file():
        assert packed == path.read_bytes()
    data = json.loads(gzip.decompress(packed))
    if kind == "goalies":
        stats = data.pop("stats")
        assert _read_part_for_game(kind, gid, version, "meta") == data | {"stats": {}}
        for key, metrics in stats.items():
            assert _read_part_for_game(kind, gid, version, key) == metrics
        return len(stats)
    roster = _read_part_for_game(kind, gid, version, "roster")
    assert [player_summary(r) for r in roster] == [player_summary(r) for r in data["players"]]
    rows = [r for r in data["players"] if r["player_id"] is not None]
    assert _read_part_for_game(kind, gid, version, "team") == data | {"players": []}
    for player in rows:
        assert _read_part_for_game(kind, gid, version, "player/{side}/{player_id}".format(**player)) == player
    return len(rows)


def main():
    directory = ROOT / "data/forecasts"
    path = ROOT / "data/database/calendar.sqlite"
    tasks = []
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        for day, game_id in db.execute("SELECT season, min(gid) FROM releases JOIN games USING(gid) GROUP BY season"):
            row = json.loads(db.execute("SELECT receipt FROM releases WHERE gid=?", (game_id,)).fetchone()[0])
            tasks.append(("history", game_id, row["release_id"], ROOT / row["file"]))
    with closing(connect(ROOT)) as db:
        for kind in ("personal", "goalies"):
            selected = db.execute("SELECT game_id,version FROM forecasts WHERE kind=? AND part='meta' ORDER BY game_id",
                                  (kind,)).fetchall()
            assert selected
            for game_id, version in selected[::max(1,len(selected)//5)]:
                tasks.append((kind, game_id, version, directory / kind / f"{game_id}-{version}.json.gz"))
    reader = Reader(ROOT)
    for game_id in (2026020476, 2026020497, 2026020551, 2026020951):
        choice = reader.full(game_id, read_detail=False)
        version = choice["context"]["release_id"]
        tasks.append(("live", game_id, version, reader.object_path(version)))
    counts = [verify(*task) for task in tasks]
    print(json.dumps(dict(games=len(tasks), players=sum(counts), fixtures=[
        dict(kind=k, game_id=g, release_id=v, players=n) for (k,g,v,_),n in zip(tasks,counts,strict=True)
    ], status="PASS")))


if __name__ == "__main__":
    main()
