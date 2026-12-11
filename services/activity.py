import json
import sqlite3
import zlib
from bisect import bisect_left
from collections import Counter
from contextlib import closing
from dataclasses import dataclass, field
from functools import lru_cache
from hashlib import sha256
from itertools import accumulate
from math import ceil, floor, fsum, isfinite
from pathlib import Path

from ice_engine.core.files import (
    atomic_write,
    digest,
    file_hash,
    input_hash,
    input_path,
    json_bytes,
    read_json,
)

from .fixtures import instant, load
from .moneypuck import training_fact
from .pregame import collect_sources, read_register
from .results import FINAL, close_counts

SCHEMA = "activity-v1"
SIDES = ("HOME", "AWAY")
SCOPE = "REGULATION_P1_P3"


def require(ok):
    if not ok:
        raise ValueError("Incompatible activity data")


def error_bound(law):
    tail = max(
        law.get("tail_mass_upper") or 0,
        law.get("absolute_probability_error") or 0,
        (law.get("omitted_known_grid_mass") or 0) + (law.get("full_grid_tail_mass_upper") or 0),
    )
    require(isfinite(tail) and 0 <= tail <= 1)
    return tail


def grid(law):
    probabilities = law["probabilities"]
    lo, hi = law["displayed_support"]
    require(law.get("axis", "INTEGER_ASCENDING") == "INTEGER_ASCENDING")
    require(
        type(lo) is int
        and lo >= 0
        and hi == lo + len(probabilities) - 1
        and probabilities
        and all(isfinite(x) and 0 <= x <= 1 for x in probabilities)
    )
    require(-1e-8 <= 1 - fsum(probabilities) <= error_bound(law) + 1e-8)
    return lo, probabilities


def discrete(p, lo=0, **meta):
    cdf = list(accumulate(p))
    hi = lo + len(p) - 1
    law = dict(
        displayed_support=[lo, hi],
        probabilities=p,
        cdf=cdf,
        mean=fsum((i + lo) * x for i, x in enumerate(p)),
        median=lo + bisect_left(cdf, 0.5),
        mode=lo + p.index(max(p)),
        central_intervals={"95": [lo + bisect_left(cdf, 0.025), min(hi, lo + bisect_left(cdf, 0.975))]},
        **meta
    )
    grid(law)
    return law


def total(pair, metric):
    require(
        pair["axes"] == list(SIDES)
        and pair["units"] == {"shots": "TEAM_SOG", "goals": "TEAM_GOALS"}[metric]
        and pair["support"] == "NONNEGATIVE_INTEGERS"
        and pair["condition"] == "UNCONDITIONAL"
    )
    rows = pair["probabilities"]
    h, w = pair["displayed_shape"]
    require(h == len(rows) > 0 and w > 0 and all(len(r) == w for r in rows))
    p = [0.0] * (h + w - 1)
    for i, r in enumerate(rows):
        for j, x in enumerate(r):
            require(isfinite(x) and x >= 0)
            p[i + j] += x
    require(abs(fsum(p) - pair.get("displayed_mass", fsum(p))) <= 1e-8)
    require(abs(fsum(p) + pair.get("omitted_known_grid_mass", 0) - 1) <= 1e-8)
    return discrete(
        p,
        tail_mass_upper=error_bound(pair),
        tail_first_moment_upper=pair.get("full_grid_tail_first_moment_upper"),
        accuracy=pair.get("accuracy"),
        units=metric,
    )


def peak(law):
    """Проверка моды и отображаемых процентов по всем возможным значениям."""
    min_value, probabilities = grid(law)
    if (law.get("mode_status")=="NUMERICALLY_UNCERTAIN" or ("mode" in law and law["mode"] is None)
            or law.get("scenarios") or law.get("accuracy")=="SCENARIO_ESTIMATE"):
        return None
    bound = error_bound(law)
    residual = abs(1 - fsum(probabilities))
    if residual > 1e-14:
        bound = max(bound, residual)
    top = max(probabilities)
    modes = [i for i,x in enumerate(probabilities) if x == top]
    i = modes[0]
    if "mode" in law and law["mode"] not in [min_value+j for j in modes]:
        return None
    runner = max((x for j,x in enumerate(probabilities) if j != i), default=0)
    if bound and top - runner <= 2 * bound:
        return None
    groups = [fsum(probabilities[:i]), top, fsum(probabilities[i+1:])]
    if any(round(100*(v-bound),2) != round(100*(v+bound),2) for v in groups):
        return None
    return dict(mode=min_value+i, alternatives=[min_value+j for j in modes[1:]], groups=groups)


def participation(law, participation_probability):
    valid = type(participation_probability) in (int, float) and 0 <= participation_probability <= 1
    out = dict(
        p_play=participation_probability if valid else None,
        p_absent=1 - participation_probability if valid else None,
        p_zero_and_play=None,
        p_zero_given_play=None,
        calibration_status="NOT_EVALUATED",
        scenario=True,
        status="UNDEFINED",
        discrepancy=None,
    )
    if not valid or not law:
        return out
    try:
        min_value, probabilities = grid(law)
        require(min_value == 0)
    except (ValueError, TypeError, KeyError):
        return out | dict(status="CONFLICT")
    gap = max(0.0, 1 - probabilities[0] - participation_probability)
    out.update(discrepancy=gap)
    if gap > 1e-6:
        return out | dict(status="CONFLICT")
    out["p_zero_and_play"] = max(0.0, probabilities[0] - (1 - participation_probability))
    if not participation_probability:
        return out
    if gap / participation_probability > 1e-6 or max(error_bound(law), abs(1 - fsum(probabilities))) / participation_probability > 0.0005:
        return out | dict(status="UNCERTAIN")
    return out | dict(p_zero_given_play=max(0.0, 1 - (1 - probabilities[0]) / participation_probability), status="OK")


def conditional(law, a, positive=False):
    state = participation(law, a)
    if state["status"] != "OK":
        return None
    p = law["probabilities"]
    den = 1 - p[0] if positive else a
    if den <= 0:
        return None
    # При ошибке округления берём распределение
    # на границе допустимых значений
    divisor = max(den, 1 - p[0])
    tail = error_bound(law) / divisor
    if tail > 0.0005:
        return None
    q = [] if positive else [state["p_zero_given_play"]]
    q.extend(x / divisor for x in p[1:])
    if not q or not -1e-8 <= 1 - fsum(q) <= tail + 1e-8:
        return None
    result = discrete(
        q,
        int(positive),
        condition="S>=1" if positive else "T>0",
        tail_mass_upper=tail,
        tail_first_moment_upper=(law.get("tail_first_moment_upper") or 0) / divisor,
        accuracy=law.get("accuracy"),
        precision_sources=dict(numerator=law.get("accuracy"),denominator="POSITIVE_MASS" if positive else "SCENARIO_ESTIMATE",
                               joint_bound=None),
        mathematical_support=dict(minimum=int(positive),maximum=(law.get("mathematical_support") or {}).get("maximum")),
        units=law.get("units"),
    )
    if law.get("scenarios") or law.get("accuracy")=="SCENARIO_ESTIMATE":
        result.update(mode=None,mode_status="NUMERICALLY_UNCERTAIN")
    return result


def reference(kind="MISSING", **fields):
    result = dict(
        kind=kind,
        status="NO_HISTORY",
        value=None,
        numerator=None,
        n=None,
        first_day=None,
        last_day=None,
        cutoff=None,
        source_version=None,
        source_hash=None,
        excluded_by_reason=None,
        values=None,
    )
    result.update(fields)
    if result["value"] is not None:
        result["status"] = "SMALL" if 5 <= (result["n"] or 0) < 10 else "OK"
    return result


def window(records, entity, metric, key, season, cutoff):
    taken = []
    skipped = Counter()
    seen = set()
    for rec in sorted(records, key=lambda r: (r["day"], r["gid"]), reverse=True):
        require(rec["day"] < cutoff)
        if rec["season"] not in ([season] if entity == "match" else [season, season - 1]):
            continue
        if rec["gid"] in seen:
            continue
        seen.add(rec["gid"])
        if entity == "match":
            pair = [side.get(metric) for side in rec["teams"].values()]
            value = sum(pair) if len(pair) == 2 and None not in pair else None
            club = None
        elif entity == "team":
            if key not in rec["teams"]:
                continue
            club = key
            value = rec["teams"][key].get(metric)
        else:
            actor = rec["players"].get(str(key))
            if not actor:
                continue
            if actor["appearance"] != "PLAYED":
                skipped[actor["appearance"]] += 1
                continue
            club = actor["club"]
            value = actor.get(metric)
        if type(value) != int or value < 0 or metric == "time" and not 0 < value <= 3600:
            skipped["MISSING_VALUE"] += 1
            continue
        taken.append((rec["day"], value, club, rec["gid"]))
        if entity != "match" and len(taken) == 20:
            break
    sample_size = len(taken)
    values = [x[1] for x in taken]
    return reference(
        "SEASON" if entity == "match" else "LAST20",
        n=sample_size,
        numerator=sum(values),
        values=values,
        value=sum(values) / sample_size if sample_size >= (20 if entity == "match" else 5) else None,
        cutoff=cutoff,
        first_day=taken[-1][0] if sample_size else None,
        last_day=taken[0][0] if sample_size else None,
        excluded_by_reason=dict(skipped),
        changed_club=len({x[2] for x in taken}) > 1,
        game_ids=[x[3] for x in taken],
    )


def history_comparison(law, ref, entity):
    """За пределами окна сглаженные оценки нужны только для диагностики."""
    window = ref.get("window", ref)
    required = 20 if entity=="match" else 5
    league = (window.get("kind")=="LEAGUE20" and entity in ("team","match") and window.get("n")==20)
    if ((not league and window.get("kind") != ("SEASON" if entity=="match" else "LAST20"))
            or (window.get("n") or 0) < required or window.get("value") is None):
        return compare(law, reference())
    result=compare(law,window)
    lo, masses = grid(law)
    above = fsum(x for i,x in enumerate(masses,lo) if i >= result["threshold"])
    bound = max(error_bound(law), abs(1-fsum(masses)))
    if round(100*max(0.,above-bound),2) == round(100*min(1.,above+bound),2):
        result["p_above"]=above
    else:
        result.update(p_above=None,status="UNCERTAIN")
    result["history_mean"]=window["numerator"]/window["n"]
    return result


def compare(law, ref):
    lo, p = grid(law)
    mu = fsum((i + lo) * x for i, x in enumerate(p))
    err = error_bound(law)
    moment = law.get("tail_first_moment_upper") or 0
    require(isfinite(moment) and moment >= 0)
    reference_value = ref["value"]
    precise = (
        not err or moment and round(mu, 2) == round(mu + moment, 2) or err < 1e-10 and fsum(p) >= 1 - 1e-12
    )
    result = dict(
        mean=mu if precise else None,
        delta=None,
        p_above=None,
        p_below=None,
        p_equal=None,
        threshold=None,
        empirical_above=None,
        delta_pp=None,
        bounds=dict(mass=err, first_moment=moment),
        accuracy=law.get("accuracy"),
        precision_sources=law.get("precision_sources"),
        status=ref["status"],
    )
    if reference_value is None:
        return result
    sample_size = ref["n"] or 1
    s = ref["numerator"] if ref["n"] else reference_value
    require(isfinite(s) and s >= 0 and sample_size > 0 and abs(reference_value - s / sample_size) < 1e-10)
    if ref.get("values") is not None:
        require(len(ref["values"]) == sample_size and sum(ref["values"]) == s)
    below = fsum(x for i, x in enumerate(p, lo) if i * sample_size < s)
    above = fsum(x for i, x in enumerate(p, lo) if i * sample_size > s)
    equal = fsum(x for i, x in enumerate(p, lo) if i * sample_size == s) if s % sample_size == 0 else None
    result.update(threshold=int(s // sample_size) + 1, delta=mu - reference_value if precise else None)
    if ref.get("values") is not None:
        result["empirical_above"] = sum(x * sample_size > s for x in ref["values"]) / sample_size
    if err and any(
        round(max(0, x - err) * 100, 2) != round(min(1, x + err) * 100, 2)
        for x in (below, above, equal)
        if x is not None
    ):
        return result | dict(status="UNCERTAIN")
    result.update(p_above=above, p_below=below, p_equal=equal)
    if result["empirical_above"] is not None:
        result["delta_pp"] = 100 * (above - result["empirical_above"])
    return result


def appearance(played=None, time=None, shots=None, goals=None, conflict=False):
    if any(v is not None and (type(v) is not int or v<0) for v in (time,shots,goals)):
        return "CONFLICT"
    proof = any(x is not None and x > 0 for x in (time, shots, goals))
    if conflict or (proof or played is True) and (played is False or time == 0):
        return "CONFLICT"
    if proof or played is True:
        return "PLAYED"
    return "ABSENT" if played is False or time == 0 else "UNKNOWN"


def observation(facts, key, metric, condition):
    row = facts.athletes.get(key, {})
    raw = {m:facts.players.get(m,{}) for m in ("shots","goals","time")}
    present = key in raw[metric] or metric in row
    original = raw[metric].get(key,row.get(metric))
    complete = metric in ("shots","goals") and (metric in facts.complete_counts or facts.complete_authors)
    values = {}
    conflicts = set()
    for m, fields in raw.items():
        x = fields.get(key,row.get(m))
        if (facts.player_fields.get(m)=="CONFLICT" or x is not None and (type(x) is not int or x<0)
                or m in row and key in fields and row[m] != fields[key]):
            conflicts.add(m)
            x = None
        values[m] = x
    state = appearance(row.get("played"),**values,
        conflict=bool(row.get("conflict") or row.get("duplicate_team") or row.get("ambiguous_club")))
    value = values[metric]
    origin = "DIRECT" if value is not None else "NO_EVIDENCE"
    if state=="CONFLICT" or metric in conflicts:
        value,origin=None,"CONFLICT"
    elif state=="ABSENT" and metric!="time":
        value,origin=0,"CONFIRMED_ABSENCE"
    elif not present and complete:
        value,origin=0,"COMPLETE_AUTHOR_LIST"
    eligible = state=="PLAYED" and value is not None
    allowed = condition=="0" or eligible and (condition=="1" or condition=="2" and metric=="shots" and value>0)
    reason = ("CONFLICT" if origin=="CONFLICT" else "PARTICIPATION_UNKNOWN" if state=="UNKNOWN"
              else "ABSENT" if state=="ABSENT" else "MISSING" if value is None
              else "CONDITION_NOT_MET" if not allowed else "OBSERVED")
    return dict(appearance=state,metric=metric,condition=condition,side=key[0],player_id=key[1],
                fact_version=facts.fact_version,record_present=key in facts.athletes or any(key in v for v in raw.values()),
                field_present=present,raw_value=original,complete_for_metric=complete,value_origin=origin,
                metric_value=value,evidence=values,scope=SCOPE,marker=value if allowed else None,
                eligible_for_played_history=eligible,display_reason=reason)


def _comparison_event(law, source, boundary, history_sum, sample_size, pairs, error, maximum):
    result = dict(source=source,boundary=boundary,peak=maximum,status="UNCERTAIN",
                  reason="Недостаточная точность распределения",mean=None,
                  below=None,above=None,p_below=None,p_equal=None,p_above=None)
    if maximum is None:
        result["peak_reason"]="NUMERICALLY_UNCERTAIN"
        if law.get("units")=="REGULATION_SECONDS" and type(law.get("median")) is int:
            result["median"]=law["median"]
    if history_sum is None:
        return result
    pairs = list(pairs)
    result.update(mean=history_sum/sample_size,below=ceil(history_sum/sample_size)-1,above=floor(history_sum/sample_size)+1)
    for key, sign in (("p_below",-1),("p_equal",0),("p_above",1)):
        mass = fsum(x for k,x in pairs if ((k*sample_size>history_sum)-(k*sample_size<history_sum)) == sign)
        if (sign == 0 and history_sum%sample_size or sign == -1 and history_sum == 0 or
            round(100*max(0,mass-error),2)==round(100*min(1,mass+error),2)):
            result[key] = mass
    if None not in (result["p_below"],result["p_above"],result["p_equal"]):
        require(abs(result["p_below"]+result["p_equal"]+result["p_above"]-1)<=error+1e-8)
        result.update(status="OK",reason=None)
    return result


def comparison_cards(law, ref, entity):
    """Сравниваем все целые значения до группировки и округления для вывода."""
    min_value, probabilities = grid(law)
    mu = fsum(k*x for k,x in enumerate(probabilities,min_value))
    bound = error_bound(law)
    if abs(1-fsum(probabilities)) > 1e-14:
        bound = max(bound,abs(1-fsum(probabilities)))
    moment = law.get("tail_first_moment_upper")
    reliable = not bound or (moment is not None and isfinite(moment) and moment >= 0
        and (ceil(mu),floor(mu),round(mu,2)) == (ceil(mu+moment),floor(mu+moment),round(mu+moment,2)))
    mode = peak(law)

    history_window = ref.get("window",ref)
    sample_size = history_window.get("n")
    status = history_window.get("source_status") or ("UNBOUND" if sample_size is None else
        "INSUFFICIENT" if sample_size < (20 if entity=="match" else 5) else "READY")
    data = dict(n=sample_size,kind=history_window.get("kind"),cutoff=history_window.get("cutoff"),
                entity=entity,source_status=status,
                provenance={key:history_window.get(key) for key in ("first_day","last_day","source_version","source_hash",
                            "as_of","replacement_reason","side","unit","original_n","game_ids")},
                small=entity!="match" and sample_size is not None and 5<=sample_size<10,
                changed_club=history_window.get("changed_club",False),numerator=history_window.get("numerator"),counts=None,
                forecast=_comparison_event(law, "FORECAST","MEAN",mu if reliable else None,1,enumerate(probabilities,min_value),bound,mode),
                history=None,frequency=None)
    if status != "READY":
        return data
    if history_comparison(law,ref,entity).get("history_mean") is None:
        data.update(source_status="INCOMPATIBLE",n=None)
        return data
    history_sum = history_window["numerator"]
    require(type(history_sum) is int and history_sum>=0 and type(sample_size) is int)
    data["history"] = _comparison_event(law, "FORECAST","HISTORY",history_sum,sample_size,enumerate(probabilities,min_value),bound,mode)
    values = history_window.get("values")
    if values and all(type(v) is int and v>=0 for v in values):
        counts = sorted(Counter(values).items())
        data["counts"] = counts
        data["frequencies"] = [(k,x/sample_size) for k,x in counts]
        top = max(x for _,x in counts)
        modes = [k for k,x in counts if x==top]
        m = modes[0]
        empirical = dict(mode=m,alternatives=modes[1:],groups=[
            sum(x for k,x in counts if k<m)/sample_size,top/sample_size,sum(x for k,x in counts if k>m)/sample_size])
        data["frequency"] = _comparison_event(law, "EMPIRICAL","HISTORY",history_sum,sample_size,((k,x/sample_size) for k,x in counts),0,empirical)
    return data


POLICY="moneypuck-asof-v1"


def eligible(game, target, cutoff, at):
    return (game.get("game_type")==2 and game["state"] in FINAL and game["game_id"]!=target["game_id"]
            and game["season"] in (target["season"],target["season"]-1)
            and game["date"]<cutoff and game["home"]!=game["away"]
            and (not game.get("start_time_utc") or instant(game["start_time_utc"]) is not None
                 and instant(game["start_time_utc"])<at))


def choose(project, game, fallback, data, index):
    at=instant(data["as_of"])
    if not at or not eligible(game,data["fixture"],data["information_cutoff"],at):
        return None
    clubs=[game[s.lower()] for s in SIDES]
    if (not fallback["final"] or fallback["game_type"]!=2 or not instant(fallback["known"])
            or instant(fallback["known"])>at or set(clubs)!=set(fallback["teams"])
            or (game["game_id"],game["date"],game["season"],*clubs)!=
               tuple(fallback[x] for x in ("gid","day","season","home","away"))):
        return None
    result=fallback | dict(teams={k:dict(v) for k,v in fallback["teams"].items()},
                           players={k:dict(v) for k,v in fallback["players"].items()})
    prior=dict(source="PINNED",version=digest(fallback),known_at=fallback["known"],reason="AVAILABILITY_UNPROVEN")
    sources={metric:prior for metric in ("shots","goals","time","player_shots","player_goals")}
    result["selection"]=sources
    doc=training_fact(project,game,at)
    if not doc:
        return result
    key,known=digest(doc),doc["verified_at"]
    proof=dict(source="MONEYPUCK",version=key,known_at=known,reason="CONFIRMED")
    totals={}
    for metric in ("shots","goals"):
        pair=doc.get(metric)
        if isinstance(pair,list) and len(pair)==2 and all(type(x) is int and x>=0 for x in pair):
            for club,x in zip(clubs,pair):
                result["teams"][club][metric]=x
            sources[metric]=proof
            totals[metric]=pair
    result["known"]=max(instant(known),instant(result["known"])).isoformat()
    rows={(p["side"],p["player_id"]):p for p in doc["named"]["players"]}
    complete=("shots","goals") if doc["named"]["complete_shot_and_goal_authors"] else ()
    clock=True
    if len({player_id for _,player_id in rows})!=len(rows):
        return result
    for metric in complete:
        if not close_counts({k:player_row[metric] for k,player_row in rows.items() if metric in player_row},totals.get(metric)):
            continue
        sources["player_"+metric]=proof
        for player_id,actor in result["players"].items():
            actor[metric]=0 if actor["club"] in clubs else None
    for (side,player_id),player_row in rows.items():
        if player_row.get("role") in ("G","GOALIE"):
            continue
        club=clubs[SIDES.index(side)]
        actor=result["players"].setdefault(str(player_id),dict(club=club,shots=None,goals=None,time=None))
        conflict=actor["club"]!=club or actor.get("appearance")=="CONFLICT"
        for metric in ("shots","goals"):
            if sources["player_"+metric] is proof:
                actor[metric]=player_row.get(metric,0)
        if clock and type(player_row.get("time")) is int:
            actor["time"]=player_row["time"]
            sources["time"]=proof
            actor["clock_version"]=key
        actor["appearance"]=appearance(player_row.get("played"),actor["time"],actor["shots"],actor["goals"],conflict)
    return result


def prepare_records(project,data,records,cache):
    year=data["fixture"]["season"]
    if not data["fixture"].get("game_id"):
        # Старые записи без номера целевого матча
        # нельзя повторно связать с этим матчем
        return [r | dict(selection=dict(source="PINNED_ONLY", reason="NO_TARGET_ID",
                                        known_at=r["known"],version=digest(r))) for r in records]
    key=(POLICY,year,data["fixture"]["game_id"],data["as_of"],data["information_cutoff"],digest(records))
    if key not in cache:
        games=load(project,year)["games"]
        index={}
        selected=[]
        for r in records:
            g=games.get(str(r["gid"]),{}).get("game")
            if g:
                row=choose(project,g,r,data,index)
                if row:
                    selected.append(row)
        cache[key]=selected
    return [r for r in cache[key] if r["gid"]!=data["fixture"]["game_id"]]


# Отбор матчей для сравнения и сохранение выборки
ROOT = "data/forecasts/upcoming/detail_inputs"
ERRORS = (
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    AttributeError,
    OSError,
    ArithmeticError,
    sqlite3.Error,
    zlib.error,
)


def checked(project, ref):
    p = input_path((project / ref["file"]).resolve())
    require(p.is_relative_to((project / ROOT).resolve()) and input_hash(p) == ref["sha256"])
    return p


def validate(data, detail):
    cutoff = data["information_cutoff"]
    game = detail["identity"]
    require(
        data["schema"] == "nhl.personal.pregame.v1"
        and data["fixture"] == game
        and data["as_of"] == detail["as_of"]
        and cutoff == detail["information_cutoff"] <= game["date"]
        and data["task"]["proof"] == detail["calculation"]["input_sha256"]
        and instant(data["as_of"]) <= instant(detail["issued_at"]) < instant(game["start_time_utc"])
    )
    for side in SIDES:
        s = data["sources"][side + "/TEAM_HISTORY"]
        require(
            s["side"] == side
            and s["max_game_date"] < cutoff
            and instant(s["known_at"]) <= instant(data["as_of"])
        )


@lru_cache(maxsize=12)
def packet(project, path, stamp, key):
    require(file_hash(path) == key)
    data = json.loads(path.read_bytes())
    (reference,) = [r for r in data["task"]["allow"].values() if r["tables"] == ["pregame"]]
    p = checked(project, reference)
    with closing(sqlite3.connect(p.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        ((day, h, blob),) = db.execute(
            "SELECT day,sha256,body FROM pregame WHERE gid=?", (data["fixture"]["game_id"],)
        ).fetchall()
    raw = zlib.decompress(blob)
    require(sha256(raw).hexdigest() == h)
    doc = json.loads(raw)
    rate_data = doc["docs"]["component"]["rate"]
    game = data["fixture"]
    require(
        day == rate_data["day"] == doc["date"] == game["date"]
        and doc["game_id"] == rate_data["id"] == game["game_id"]
        and doc["season"] == rate_data["season"] == game["season"]
        and max(rate_data["last_read_date"], doc["max_history"]) < data["information_cutoff"]
        and [side["team"] for side in rate_data["sides"]] == [game["home"], game["away"]]
    )
    return data, rate_data, reference["sha256"]


@lru_cache(maxsize=32)
def frozen(path, stamp, recipe, as_of):
    index = json.loads(path.read_bytes())
    require(index["recipe"] == recipe and index["as_of"] == as_of and index["schema"] == SCHEMA)
    require(digest(index["refs"]) == index["hash"])
    return index["refs"]


def references(project, detail, side=None, pid=None):
    if project is None or (detail.get("context") or {}).get("origin") != "LIVE_PREMATCH":
        return {}, None, None
    try:
        recipe = detail["calculation_recipe"]
        path = (project / recipe["file"]).resolve()
        require(path.is_relative_to((project / ROOT).resolve()))
        data, rate_data, source_hash = packet(project, path, path.stat().st_mtime_ns, recipe["sha256"])
        validate(data, detail)
        refs = {}
        if pid is None:
            proof = read_json(checked(project, data["sources"]["HOME/TEAM_HISTORY"]))
            days = {r["game_id"] for r in proof["admitted"] if r["day"] < data["information_cutoff"]
                    and r["game_id"] != detail["game_id"] and str(r["game_id"]) in proof["official_finals"]}
            if len(days) < 20:
                rate_data = None
        if pid is not None:
            require(type(pid) is int and pid > 0 and side in SIDES)
        label = f"{side}-{pid}" if pid else "overview"
        pin = project / ROOT / SCHEMA / recipe["sha256"] / (label + ".json")
        if pin.exists():
            refs = frozen(pin, pin.stat().st_mtime_ns, recipe["sha256"], data["as_of"])
            for reference in refs.values():
                require(
                    reference["cutoff"] == data["information_cutoff"]
                    and (not reference["last_day"] or reference["last_day"] < reference["cutoff"])
                    and len(set(reference["game_ids"])) == len(reference["game_ids"]) == reference["n"]
                    and detail["game_id"] not in reference["game_ids"]
                )
        if pid is None and refs:
            refs = attach_league(pin.parent, detail, refs)
        return refs, rate_data, source_hash
    except FileNotFoundError:
        return {"_error":"READ_ERROR"}, None, None
    except ERRORS:
        return {"_error":"CONFLICT"}, None, None


def select(inputs, detail, entity, metric, side=None, pid=None):
    refs, rate_data, source_hash = inputs
    cutoff = detail.get("information_cutoff")
    key = f"{entity}/{side}/{pid}/{metric}"
    if "_error" in refs:
        return reference(cutoff=cutoff, source_status=refs["_error"])
    prior = refs.get(key, reference(cutoff=cutoff,source_status="INCOMPATIBLE" if refs else "UNBOUND"))
    if prior.get("kind")=="LEAGUE20":
        return prior
    if not rate_data or metric != "shots" or entity == "team" or (entity=="match" and prior["n"] is not None and prior["n"] < 20):
        return prior
    base = dict(cutoff=cutoff, source_version=rate_data["fit_version"], source_hash=source_hash, last_day=rate_data["last_read_date"])
    if entity == "match":
        means = [r["context"][3] for r in rate_data["sides"] if len(r["context"]) == 4]
        require(len(means) == 2 and all(0 < x < 100 for x in means))
        return reference("LEAGUE", value=sum(means), **base) | {"window":prior}
    if entity == "player":
        rows = [r for r in rate_data["sides"][SIDES.index(side)]["nodes"] if r[0] == pid]
        if len(rows) != 1:
            return prior
        r = rows[0]
        require(len(r) >= 7 and r[1] in ("F", "D") and all(type(x) == int and x >= 0 for x in r[4:7]))
        n = r[6]
        require(n <= 20 and (not n or 0 < r[5] <= 3600 * n))
        if n < 5 and prior["n"] is not None:
            return prior
        return reference("MODEL", n=n, numerator=r[4], value=r[4] / n if n >= 5 else None, **base) | {"window":prior}
    return prior


def record(row):
    game = row["frame"]
    teams = {
        club: {m: r["counts"][key][0] for m, key in [("shots", "sog"), ("goals", "goals")]}
        for club, r in row["sides"].items()
    }
    players = {}
    for club, player_id, player_data in row["actors"]:
        if player_data["role"] != "SKATER":
            continue
        time = player_data["time"].get("reg")
        shots, goals = (player_data["counts"][m][0] for m in ("sog", "goals"))
        flag = player_data["time"].get("reg_play")
        state = appearance(
            None if flag is None else bool(flag),
            time,
            shots,
            goals,
            str(player_id) in players or player_data.get("duplicate_team", False),
        )
        players[str(player_id)] = dict(club=club, shots=shots, goals=goals, time=time, appearance=state)
    return dict(
        home=game.get("home"), away=game.get("away"), game_type=game.get("game_type"),
        final=game.get("completion_status")=="FINAL_ATTESTED" and not game.get("hard_conflict"),
        day=game["game_date"],
        gid=game["game_id"],
        season=game["season"],
        teams=teams,
        players=players,
        known=row["known_at"],
    )


def pinned_records(project, data, cache):
    source = data["sources"]["HOME/TEAM_HISTORY"]
    require(source["sha256"] == data["sources"]["AWAY/TEAM_HISTORY"]["sha256"])
    proof = read_json(checked(project, source))
    year = data["fixture"]["season"]
    cutoff = data["information_cutoff"]
    asof = instant(data["as_of"])
    received = instant(proof["source_received_at"])
    require(received <= asof and (not proof["admitted"] or instant(proof["maximum_known_at"]) <= asof))
    key = digest([proof[k] for k in ("moneypuck","official_finals","admitted","source_received_at")])
    if key not in cache:
        names = {}
        for name, obj in proof["moneypuck"].items():
            suffix = ".json" if name == "games" else ".csv"
            path = project / "data/moneypuck/objects" / (obj["sha256"] + suffix)
            require(path.resolve().parent == (project / "data/moneypuck/objects").resolve()
                    and obj["file"] == path.relative_to(project).as_posix() and file_hash(path) == obj["sha256"])
            names[name] = path
        require(set(names) == {"skaters","goalies","lines","shots","games"})
        games = load(project, year)["games"]
        selected = {}
        for game_id, signature in proof["official_finals"].items():
            row = games[game_id]
            g = row["game"]
            require(str(g["game_id"]) == game_id and g["season"] == year and
                    signature == digest([g[k] for k in ("date","home","away","state","last_period_type","final_score")]))
            selected[game_id] = row
        facts, _ = collect_sources(project, {"games":selected}, asof, cutoff, received, names)
        admitted = {r["game_id"]:r["day"] for r in proof["admitted"]}
        rows = [record(facts[game_id]) for game_id in admitted]
        require(all(admitted[r["gid"]] == r["day"] for r in rows))
        cache[key] = rows
    return cache[key], proof["rejected"]


@dataclass
class _HistoryWindows:
    histories: list
    reasons: dict
    version: str
    path: Path
    recipe: str
    data: dict
    refs: dict = field(default_factory=dict)

    def add(self, kind, side=None, pid=None):
        game = self.data["fixture"]
        entity = pid or (game[side.lower()] if side else None)
        for m in (["shots", "goals", "time"] if pid else ["shots", "goals"]):
            x = window(self.histories, kind, m, entity, game["season"], self.data["information_cutoff"])
            x.update(source_version=SCHEMA, source_hash=self.version)
            if kind == "match":
                x["excluded_by_reason"] = dict(
                    Counter(x["excluded_by_reason"]) + Counter(self.reasons.values())
                )
            self.refs[f"{kind}/{side}/{pid}/{m}"] = x

    def store(self, label):
        atomic_write(
            self.path / (label + ".json"),
            json_bytes(
                dict(
                    schema=SCHEMA, recipe=self.recipe, as_of=self.data["as_of"], hash=digest(self.refs), refs=self.refs
                )
            ),
        )
        self.refs.clear()


def prepare(project, ids, *, inputs=None, cache=None):
    """Используем только исходные данные, закреплённые за этим расчётом."""
    if inputs is None:
        inputs = read_register(project)["inputs"]
    if cache is None:
        cache = {}
    for game_id in ids:
        reference = inputs[str(game_id)]
        path = project / ROOT / SCHEMA / reference["sha256"]
        if (path / "overview.json").exists():
            continue
        data = json.loads(checked(project, reference).read_bytes())
        asof = instant(data["as_of"])
        cutoff = data["information_cutoff"]
        histories, reasons = pinned_records(project, data, cache)
        require(all(r["day"] < cutoff and instant(r["known"]) <= asof and r["gid"] != game_id for r in histories))
        histories=prepare_records(project,data,histories,cache)
        version = digest([POLICY,histories, reasons])
        windows = _HistoryWindows(histories, reasons, version, path, reference["sha256"], data)

        path.mkdir(parents=True, exist_ok=True)

        atomic_write(path/"selection.json",json_bytes(dict(policy=POLICY,version=version,
            games={str(r["gid"]):r["selection"] for r in histories})))

        for side in SIDES:
            for player_id in data["expected_roster"]["players"][side]:
                windows.add("player", side, player_id)
                windows.store(f"{side}-{player_id}")
        windows.add("match")
        for side in SIDES:
            windows.add("team", side)
        fallback = league_windows(histories, data, windows.refs, version)
        if fallback:
            body = dict(method=LEAGUE,recipe=reference["sha256"],as_of=data["as_of"],
                        gid=game_id,cutoff=cutoff,windows=fallback)
            atomic_write(path/"league.json",json_bytes(dict(body=body,sha256=digest(body))))
        windows.store("overview")


def envelope(summary):
    return dict(
        schema=SCHEMA,
        scope="REGULATION_P1_P3",
        origin=(summary.get("context") or {}).get("origin"),
        **{k: summary.get(k) for k in ("game_id", "release_id", "forecast_version")},
    )


def item(inputs, detail, entity, metric, law, side=None, pid=None):
    row = dict(
        entity=entity,
        side=side,
        player_id=pid,
        metric=metric,
        condition="1" if pid else "0",
        unit="seconds" if metric == "time" else "SOG" if metric == "shots" else "goals",
        reference=reference(),
        comparison=None,
        status="UNDEFINED" if pid else "NO_MATRIX",
        reason=None,
    )
    try:
        ref = select(inputs, detail, entity, metric, side, pid)
        row.update(reference=ref, archive=(detail.get("context") or {}).get("origin") != "LIVE_PREMATCH")
        if law:
            row["cards"] = comparison_cards(law,ref,entity)
            row["model_comparison"] = compare(law, ref)
            values = history_comparison(law, ref, entity)
            row.update(comparison=values, status=values["status"])
        row["source_status"] = row["cards"]["source_status"] if law else "NO_LAW"
    except ERRORS:
        row.update(status="CONFLICT",source_status="CONFLICT")
        if law:
            try:
                row["cards"] = comparison_cards(law,reference(source_status="CONFLICT"),entity)
            except ERRORS:
                row["source_status"]="NO_LAW"
    if row["status"] not in ("OK", "SMALL"):
        row["reason"] = row["status"]
    return row


def overview(project, summary, forecast, detail=None):
    detail = detail or summary
    inputs = references(project, detail)
    result = envelope(summary) | dict(as_of=detail.get("as_of"),cutoff=detail.get("information_cutoff"))
    for metric, key, metric_field in [("shots", "shots_pair", "team_sog"), ("goals", "score_pair", "team_goals")]:
        law = None
        teams = forecast.get(metric_field) or []
        if forecast.get(key):
            try:
                projected = total(forecast[key], metric)
                require(
                    len(teams) == 2
                    and abs(projected["mean"] - sum(t["mean"] for t in teams))
                    <= 1e-8 + (projected["tail_first_moment_upper"] or 0)
                )
                law = projected
            except ERRORS:
                pass
        if law and not forecast[key].get("omitted_known_grid_mass") and law.get("tail_first_moment_upper") is not None:
            # Для неотрицательных счётчиков сумма моментов хвостов
            # ограничивает каждый из них сверху
            matrix = forecast[key]["probabilities"]
            bounded = []
            for t,axis in zip(teams,(matrix,zip(*matrix))):
                p = list(map(fsum,axis))
                if (t.get("tail_first_moment_upper") is None and t["displayed_support"] == [0,len(p)-1]
                        and all(abs(x-y)<1e-12 for x,y in zip(p,t["probabilities"]))):
                    t = t | dict(tail_first_moment_upper=law["tail_first_moment_upper"])
                bounded.append(t)
            teams = bounded
        result[metric] = dict(
            match=item(inputs, detail, "match", metric, law) | dict(law=law, peak=peak(law) if law else None),
            teams=[item(inputs, detail, "team", metric, t, s) for s, t in zip(SIDES, teams)],
        )
    return result


def enrich(project, summary, detail, row, metric, reply):
    if (
        not reply
        or metric not in ("shots", "time", "goals")
        or not row.get("player_id")
        or row.get("role") in ("G", "GOALIE")
    ):
        return reply
    try:
        a = (row.get("participation") or {}).get("probability")
        raw = row[metric]
        base = raw["unconditional"] if metric == "time" else raw
        state = participation(base, a)
        law = raw["conditional"] if metric == "time" and state["status"] == "OK" else conditional(base, a)
        value = item(
            references(project, detail, row["side"], row["player_id"]),
            detail,
            "player",
            metric,
            law,
            row["side"],
            row["player_id"],
        )
        if state["status"] != "OK":
            value.update(status=state["status"], reason=state["status"])
        return reply | dict(activity=envelope(summary) | value | dict(participation=state))
    except ERRORS:
        return reply


LEAGUE = "verified-regulation-league20-v1"


def league_windows(records, data, refs, source_hash):
    """Берём подтверждённые данные, доступные к моменту расчёта."""
    fixture = data["fixture"]
    cutoff, at = data["information_cutoff"], instant(data["as_of"])
    unique, conflicts = {}, set()
    for history_record in records:
        game_id = history_record["gid"]
        if (game_id == fixture.get("game_id") or history_record["day"] >= cutoff or history_record.get("game_type") != 2
                or history_record["season"] not in (fixture["season"],fixture["season"]-1)
                or not instant(history_record["known"]) or instant(history_record["known"]) > at):
            continue
        if not history_record.get("final") or history_record.get("conflict") or (game_id in unique and history_record != unique[game_id]):
            conflicts.add(game_id)
            continue
        unique[game_id] = history_record
    rows = sorted((history_record for game_id,history_record in unique.items() if game_id not in conflicts),
                  key=lambda r:(r["day"],r["gid"]),reverse=True)
    windows = {}
    for metric,unit in (("shots","SOG"),("goals","goals")):
        selected = []
        for history_record in rows:
            sides = (history_record["home"],history_record["away"])
            if sides[0]==sides[1] or set(sides)!=set(history_record["teams"]):
                continue
            pair = [history_record["teams"][club].get(metric) for club in sides]
            if all(type(x) is int and x>=0 for x in pair):
                selected.append((history_record,pair))
            if len(selected)==20:
                break
        if len(selected)<20:
            continue
        for i,side in enumerate((*SIDES,None)):
            entity = "team" if side else "match"
            key = f"{entity}/{side}/None/{metric}"
            ref = refs.get(key,{})
            n = ref.get("n")
            if (ref.get("status")!="NO_HISTORY" or ref.get("value") is not None
                    or type(n) is not int or not 0<=n<(5 if side else 20)
                    or ref.get("kind")!=("LAST20" if side else "SEASON")):
                continue
            values = [pair[i] if side else sum(pair) for _,pair in selected]
            windows[key] = reference("LEAGUE20",n=20,numerator=sum(values),value=sum(values)/20,
                values=values,game_ids=[history_record["gid"] for history_record,_ in selected],cutoff=cutoff,as_of=data["as_of"],
                original_n=n,side=side,unit=unit,replacement_reason="INSUFFICIENT",
                first_day=selected[-1][0]["day"],last_day=selected[0][0]["day"],
                source_hash=source_hash,source_version=LEAGUE)
    return windows


def bind_league(project, meta):
    """Связываем дополнительные данные с прогнозом,
    когда у него появился постоянный идентификатор."""
    recipe = meta["calculation_recipe"]["sha256"]
    folder = project/ROOT/SCHEMA/recipe
    path = folder/"league.json"
    if not path.is_file():
        return
    record = json.loads(path.read_bytes())
    body = record["body"]
    require(record["sha256"]==digest(body) and body["method"]==LEAGUE and body["recipe"]==recipe
            and body["as_of"]==meta["as_of"] and body["cutoff"]==meta["information_cutoff"]
            and body["gid"]==meta["game_id"])
    binding = dict(release_id=meta["release_id"],forecast_version=meta["forecast_version"],body=body)
    atomic_write(folder/("league-"+meta["release_id"]+".json"),
                 json_bytes(dict(binding=binding,sha256=digest(binding))))


def attach_league(folder, detail, refs):
    if not any(r.get("status")=="NO_HISTORY" for r in refs.values()):
        return refs
    path = folder/("league-"+detail["release_id"]+".json")
    if not path.is_file():
        return refs
    doc=json.loads(path.read_bytes())
    binding=doc["binding"]
    body=binding["body"]
    require(digest(binding)==doc["sha256"] and binding["release_id"]==detail["release_id"]
            and binding["forecast_version"]==detail["forecast_version"] and body["method"]==LEAGUE
            and body["recipe"]==detail["calculation_recipe"]["sha256"] and body["gid"]==detail["game_id"]
            and body["as_of"]==detail["as_of"] and body["cutoff"]==detail["information_cutoff"])
    result=dict(refs)
    for key,history_window in body["windows"].items():
        prior=refs[key]
        if prior["status"]!="NO_HISTORY" or prior["value"] is not None:
            continue
        entity,side,player_id,metric=key.split("/")
        require(entity in ("team","match") and player_id=="None" and str(history_window["side"])==side
                and history_window["unit"]=={"shots":"SOG","goals":"goals"}[metric] and history_window["original_n"]==prior["n"]
                and history_window["kind"]=="LEAGUE20" and history_window["source_version"]==LEAGUE and history_window["source_hash"]==prior["source_hash"]
                and history_window["last_day"]<history_window["cutoff"]==body["cutoff"] and history_window["as_of"]==body["as_of"]
                and len(set(history_window["game_ids"]))==len(history_window["game_ids"])==history_window["n"]==len(history_window["values"])==20
                and detail["game_id"] not in history_window["game_ids"] and all(type(x) is int and x>=0 for x in history_window["values"]))
        result[key]=history_window
    return result


def backfill(project, centre, game_id=None, limit=8):
    reader = centre._reader()
    inputs = read_register(project)["inputs"]
    latest = max((int(k) for k,r in reader.calendar["games"].items()
                  if r["game"]["state"] in ("OFF","FINAL")), default=0)
    ids = [game_id] if game_id else sorted(map(int, inputs), key=lambda g: abs(g-latest))
    result = dict(prepared=[], failed={}, skipped=0)
    cache = {}
    for gid in ids:
        if len(result["prepared"]) >= limit:
            break
        if not game_id and (project / ROOT / SCHEMA / inputs[str(gid)]["sha256"] / "overview.json").exists():
            continue
        try:
            detail, _ = centre._published(reader, gid, None)
            if not detail or detail["context"]["origin"] != "LIVE_PREMATCH":
                result["skipped"] += 1
                continue
            reference = detail["calculation_recipe"]
            path = checked(project, reference)
            data, _, _ = packet(project, path, path.stat().st_mtime_ns, reference["sha256"])
            validate(data, detail)
            require(data["fixture"]["game_id"] == gid)
            if (project / ROOT / SCHEMA / reference["sha256"] / "overview.json").exists():
                result["skipped"] += 1
                continue
            prepare(project, [gid], inputs={str(gid):reference}, cache=cache)
            result["prepared"].append(gid)
        except ERRORS as exc:
            result["failed"][gid] = type(exc).__name__ + " " + str(exc)
    return result
