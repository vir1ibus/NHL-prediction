import sys, json, gzip, sqlite3, hashlib
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime

from datetime import timedelta
import zstandard as zs

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from services.moneypuck import pool
from services.moneypuck import participation
from services import results


def db(name):
    return sqlite3.connect(
        (root / "data/database" / f"{name}.sqlite").as_uri() + "?mode=ro", uri=True
    )


def read(path):
    return json.loads(Path(path).read_bytes())


fc = db("forecasts")


def part(g, p, kind="live"):
    rs = fc.execute(
        "select version,payload from forecasts where game_id=? and kind=? and part=?",
        (g, kind, p),
    ).fetchall()
    if not rs:
        return None
    assert len(rs) == 1, (g, p, len(rs))
    x = rs[0][1]
    if x[:2] == b"\x1f\x8b":
        return json.loads(gzip.decompress(x))
    return json.loads(
        x if x[:1] in (b"[", b"{") else zs.ZstdDecompressor().decompress(x)
    )


def source(x):
    info = x["sources"]["AWAY/PLAYER_PROFILE"]
    f = root / info["file"]
    raw = (
        f.read_bytes()
        if f.is_file()
        else gzip.decompress(Path(str(f) + ".gz").read_bytes())
    )
    assert hashlib.sha256(raw).hexdigest() == info["sha256"]
    return json.loads(raw)


def audit():
    out = root / "runtime/comparison"
    cache = {}
    quality = defaultdict(Counter)
    differences = []
    matches = []
    s = read(root / "data/moneypuck/current.json")["seasons"]["2026"]
    scoring = read(out / "attendance.json")
    for game_id in range(2026020476, 2026020567):
        metadata = part(game_id, "meta")
        game = metadata["identity"]
        src = source(metadata)
        cutoff = src["latest_fact_day"]
        assert cutoff < game["date"]
        f = root / src["moneypuck"]["skaters"]["file"]
        strict = f.is_file()
        if not strict:
            f = root / "data/moneypuck" / s["files"]["by_game/Skaters_2026.csv"]["file"]
        if (f, cutoff) not in cache:
            if strict:
                assert (
                    hashlib.sha256(f.read_bytes()).hexdigest()
                    == src["moneypuck"]["skaters"]["sha256"]
                )
            cache[f, cutoff] = participation(
                f,
                (datetime.fromisoformat(cutoff) + timedelta(days=1)).date().isoformat(),
            )
        base = cache[f, cutoff]
        fact = results.lookup(root, game_id, details=True)
        for i, side in enumerate(("HOME", "AWAY")):
            tm = game[side.lower()]
            prior = metadata["expected_roster"]["players"][side]
            real = {
                p["player_id"]
                for p in fact["detail"]["players"]
                if p["time"] and p["side"] == side
            }
            output = {"current": set(prior)}
            for depth in (5, 10, 15, 20):
                new = pool(base, tm, depth=depth)
                output[str(depth)] = set(map(int, new["players"]))
            scores = "".join(str(new["scores"].get(str(player_id), 0)) for player_id in prior)
            if scores != scoring[str(game_id)]["scores"][i]:
                differences.append([game_id, tm, scores, scoring[str(game_id)]["scores"][i]])
            for name, ids in output.items():
                for cat in (["all", "strict"] if strict else ["all"]):
                    quality[cat, name].update(
                        real=len(real),
                        pred=len(ids),
                        hit=len(real & ids),
                        ok=int(real.issubset(ids)),
                        n=1,
                    )
            matches.append(
                dict(
                    gid=game_id,
                    club=tm,
                    strict=strict,
                    day=cutoff,
                    played=sorted(real),
                    current=sorted(prior),
                    candidate=sorted(output["10"]),
                )
            )
    report = {k + "_" + v: dict(count) for (k, v), count in quality.items()}
    print("Scores", len(differences), differences[:2])
    print(report)
    (out / "roster_metrics.json").write_text(
        json.dumps(dict(metrics=report, exceptions=differences), indent=2),
        encoding="utf-8",
    )
    (out / "roster_facts.json").write_text(json.dumps(matches), encoding="utf-8")


if __name__ == "__main__":
    audit()
