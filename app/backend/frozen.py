from functools import lru_cache

from ice_engine.core.files import read_json
from services import activity as activity
from services.fixtures import load_calendar
from services.results import observations
from services.summary import OVERVIEW_FIELDS, TEAM_FIELDS, player_metric, player_summary, published_summary

from app.backend.database import read_part


@lru_cache(maxsize=2)
def _index(path, stamp):
    return read_json(path)


def _read_section(root, kind, gid, version, part):
    return read_part(root, kind, gid, version, part)


def section(root, kind, gid, version, view, player_id, side, metric, receipt=None):
    meta = _read_section(root, kind, gid, version, "meta")
    if meta is None:
        return None
    if meta["game_id"] != int(gid):
        raise ValueError("Карточка относится к другому матчу")
    if kind == "personal":
        detail = summary = meta
    else:
        detail = meta | receipt
        summary = published_summary(detail)
    if not summary or summary["release_id"] != version:
        return None
    if player_id is not None:
        row = _read_section(root, kind, gid, version, f"player/{side}/{int(player_id)}")
        if not row or (row["side"], row["player_id"]) != (side, player_id):
            return None
        reply = player_metric(row, metric, version, summary["context"])
        return activity.enrich(root, summary, detail, row, metric, reply)
    result = summary.copy()
    if view in ("roster", "full"):
        rows = _read_section(root, kind, gid, version, "roster")
        if rows is None:
            raise ValueError("В выпуске отсутствует состав")
        result["players"] = [player_summary(row) for row in rows if row["player_id"] is not None]
    if view in ("overview", "full"):
        data = _read_section(root, kind, gid, version, "team")
        if not data or data.get("summary", data)["game_id"] != int(gid):
            raise ValueError("Отсутствуют командные распределения")
        team = data["forecast"]
        result["activity"] = activity.overview(root, summary, team, detail)
        fields = TEAM_FIELDS if view == "full" else OVERVIEW_FIELDS
        result["forecast"] = {k: team[k] for k in fields if k in team}
    return result


def archive(root, gid, version, view, player_id, side, metric):
    if not version:
        path = root / "data/models/banks.json"
        version = _index(path, path.stat().st_mtime_ns).get(str(gid), {}).get("release_id")
    if not version:
        return None
    return section(root, "personal", gid, version, view, player_id, side, metric)


def goalie(root, gid, version, card, result, kind, side, player_id, metric):
    doc = read_part(root, 'goalies', gid, version, 'meta')
    if not doc or doc["game_id"] != int(gid) or doc["version"] != version or doc['key'] != card['key']:
        return None
    if kind == 'summary':
        return result
    # Факты загружаем отдельно, чтобы их правки не меняли прогноз
    facts = observations(root,gid,load_calendar(root)) or {}
    verified = facts.get('goalies',[])
    result.update(fact_version=facts.get('fact_version'), probabilities=doc['probabilities'],
                  scenarios=doc['scenarios'],unrepresented_score_mass=doc['unrepresented_score_mass'])
    if kind == 'roster':
        result['goalies'] = doc['goalies']
        result['appeared_goalies'] = [dict(side=r['side'],player_id=r['player_id'],name=r.get('name'),
                                          role='G',played=True,time=r.get('time')) for r in verified if r['played']==1]
        return result
    if kind == 'player' and metric in ('time','saves','shots','against'):
        row = next((r for r in doc['goalies'] if (r['side'],r['player_id'] or 0)==(side,player_id)),None)
        if row:
            actual = next((r for r in verified if r['side']==side and r['player_id']==player_id),None)
            stats = read_part(root, "goalies", gid, version, f"{side}-{player_id}")
            if stats:
                return result | row | {metric:stats[metric], "actual":actual}
    return None
