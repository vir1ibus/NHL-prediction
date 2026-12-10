import gzip
import json
import re

# Привязка прогнозов вратарей к версии прогноза матча
from collections import defaultdict
from datetime import date, timedelta
from functools import lru_cache
from hashlib import sha256
from math import fsum

from threadpoolctl import threadpool_limits

from app.backend import database
from config.paths import relocated
from ice_engine.core.files import atomic_write, digest, file_hash, json_bytes, read_json, state_lock
from services.activity import checked
from services.activity import validate
from services.fixtures import classify
from services.fixtures import instant
from services.fixtures import load_calendar
from services.fixtures import now_utc
from services.model_registry import admitted, checked as verified
from services.releases import Reader

from . import OUTPUT, WORK
from .base import RULES, SEED, engine, sample_live
from .facts import SIDES, read_rows
from .learning import History, ordinal, projected_starts
from .projections import display_roster, goalie_row, lookup, parameters, read_projection
from .samples import score_bytes
from .scenario_view import present

ROOT = WORK / "upcoming"
SCOPE = "REGULATION_P1_P3"
FORMAT = "goalies-r1-parent-v1"
METRICS = ("time", "saves", "shots", "against")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def address(root, gid, version):
    check(type(gid) is int and re.fullmatch("[0-9a-f]{64}", version), "INVALID_KEY")
    return root / ROOT / str(gid) / version


def identity(parent_forecast):
    x = parent_forecast["identity"]
    return x["game_id"], x["date"], x["home"], x["away"], x["start_time_utc"]


def parent(parent_forecast, game):
    game_id, _, home, away, start = identity(parent_forecast)
    check(identity(dict(identity=game)) == identity(parent_forecast) and home != away and game["game_type"] == 2,
          "SCHEDULE_MISMATCH")
    check(parent_forecast["scope"] == SCOPE and parent_forecast["context"]["origin"] == "LIVE_PREMATCH"
          and parent_forecast["context"]["mode"] == "MAIN" and parent_forecast["context"]["release_id"] == parent_forecast["release_id"]
          and parent_forecast["context"]["game_id"] == game_id, "PARENT_MISMATCH")
    check(instant(parent_forecast["as_of"]) <= instant(parent_forecast["issued_at"]) < instant(start)
          and parent_forecast["information_cutoff"] <= game["date"], "INVALID_CUTOFF")


@lru_cache(maxsize=2)
def timeline(path, stamp, expected):
    check(file_hash(path) == expected, "ROSTER_HASH")
    return [r for r in read_rows(path) if r.get("captured_at") and r["kind"] == "SNAPSHOT"]


def protocol(root):
    # Читаем исходный протокол целиком для проверки подписи модели
    with gzip.open(root / OUTPUT / "protocol.json.gz", "rt", encoding="utf-8") as handle:
        proof = json.load(handle)
    check(proof["rules"] == RULES and digest({k:v for k,v in proof.items() if k not in ("seal","frozen")}) == proof["seal"],
          "UNVERIFIED_METHOD")
    return proof


# Заявка определяет список кандидатов, участие пока не подтверждено
def candidates(root, parent_forecast):
    proof = protocol(root)
    path = root / OUTPUT / "roster_timeline.jsonl.gz"
    rows = timeline(path, path.stat().st_mtime_ns, proof["roster_evidence"])
    latest, owner = {}, {}
    at = instant(parent_forecast["as_of"])
    for row in sorted(rows, key=lambda x:x["captured_at"]):
        if instant(row["captured_at"]) > at or row["date"] >= parent_forecast["information_cutoff"]:
            continue
        latest[row["club"]] = row
        for player_id, _ in row["players"]:
            owner[player_id] = row["club"]
    result = []
    for side in SIDES:
        club = parent_forecast["identity"][side.lower()]
        row = latest.get(club)
        if not row or ordinal(parent_forecast["identity"]["date"])-ordinal(row["date"]) > RULES["dated_roster_days"]:
            continue
        for player_id, name in row["players"]:
            if type(player_id) is int and player_id > 0 and owner[player_id] == club and name:
                result.append(dict(side=side,role="G",name=name,player_id=player_id,candidate=True,
                                   club=club,known_at=row["captured_at"],source=row["sha256"]))
    # После истечения срока заявки учитываем участие в предыдущих матчах
    table=root/ROOT/"membership.json"
    if table.exists() and instant(proof["frozen"]) <= at:
        stored=read_json(table)
        clubs=stored["clubs"]
        check(stored["seal"]==proof["seal"] and stored["key"]==digest([proof["seal"],clubs]),"MEMBERSHIP_HASH")
        for side in SIDES:
            club=parent_forecast["identity"][side.lower()]
            if any(r["side"]==side for r in result):
                continue
            for player_id,name,day in clubs.get(club,[]):
                if (day < parent_forecast["information_cutoff"] and 0 < ordinal(parent_forecast["identity"]["date"])-ordinal(day)<=240
                        and owner.get(player_id,club)==club and type(player_id) is int and player_id>0 and name):
                    result.append(dict(side=side,role="G",name=name,player_id=player_id,candidate=True,
                                       club=club,known_at=proof["frozen"],source=proof["observations"]))
    return result


def membership(root):
    proof=protocol(root)
    state,_=frozen_state(root,proof["seal"],proof["observations"],proof["roster_evidence"])
    clubs={}
    for club,history in state.teams.items():
        seen={}
        for day,_,players,_ in reversed(history):
            for player_id in players:
                if state.latest[player_id][0]==club:
                    seen.setdefault(player_id,[player_id,state.latest[player_id][2],date.fromordinal(day).isoformat()])
        clubs[club]=list(seen.values())[:3]
    atomic_write(root/ROOT/"membership.json",json_bytes(dict(clubs=clubs,seal=proof["seal"],key=digest([proof["seal"],clubs]))))


@lru_cache(maxsize=1)
def frozen_state(root, seal, facts, roster, folder=None):
    source = folder or root / OUTPUT
    history = source / "facts.jsonl.gz"
    dated = source / "roster_timeline.jsonl.gz"
    check(file_hash(history)==facts and file_hash(dated)==roster, "HISTORY_HASH")
    announcements = list(read_rows(dated))
    state = History(announcements)
    last = ""
    for game in read_rows(history):
        check(last <= game["day"], "UNORDERED_HISTORY")
        last = game["day"]
        state.apply_announcements(ordinal(last))
        state.update(game)
    day = max(last, max(x["date"] for x in announcements))
    state.apply_announcements(ordinal(day)+1)
    return state, day


def fixtures(reader, parent_forecast, last):
    game = parent_forecast["identity"]
    # Для промежуточных матчей берём даты и команды,
    # известные к моменту прогноза
    result = []
    for record in reader.calendar["games"].values():
        x = record["game"]
        if (x["game_type"] == 2 and last < x["date"] < game["date"] and
                record.get("first_seen") and instant(record["first_seen"]) <= instant(parent_forecast["as_of"])
                and {game["home"],game["away"]}.intersection((x["home"],x["away"]))):
            result.append(dict(gid=x["game_id"],day=x["date"],clubs=[x["home"],x["away"]],
                               known=record["first_seen"]))
    result.append(dict(gid=game["game_id"],day=game["date"],clubs=[game["home"],game["away"]]))
    return sorted(result,key=lambda x:(x["day"],x["gid"]))


def validate_rows(rows):
    seen = set()
    for side in SIDES:
        group = [r for r in rows if r["side"] == side]
        check(abs(fsum(r["start"] for r in group)-1) <= 1e-10,"START_MASS")
        for r in group:
            check(r["role"]=="G" and 0 <= r["start"] <= r["participation"]["probability"] <= 1,
                  "INVALID_PROBABILITY")
            player_id = r["player_id"]
            if player_id and player_id > 0:
                check(type(player_id) is int and player_id not in seen and r["name"], "DUPLICATE_GOALIE")
                seen.add(player_id)
            else:
                check(r.get("residual_category") in ("OTHER_GOALIE","OTHER_RELIEF"),"UNKNOWN_RESIDUAL")
    check(all(r["side"] in SIDES for r in rows),"UNKNOWN_SIDE")


# Для повторного расчёта берём параметры, сохранённые на момент прогноза
def bound_model(root, data):
    if data.get("weekly_run"):
        proof = admitted(root, data["weekly_run"], verify_files=True)
        check(proof["direct_fit"]["sha256"] == data["direct_fit_sha256"], "UNPAIRED_VERSION")
        folder = verified(root, proof["files"]["model"]).parent
        history = folder
    else:
        proof = protocol(root)
        folder = root / WORK / "releases" / proof["seal"]
        history = root / OUTPUT
    model, _ = parameters(folder)
    check(model["seal"] == proof["seal"] and model == read_json(history / "model.json"), "MODEL_SEAL")
    state, last = frozen_state(root, proof["seal"], proof["observations"], proof["roster_evidence"], history)
    return proof, folder, model, state, last


def publish(reader, parent_forecast):
    root = reader.project
    game_id, day, home, away, start = identity(parent_forecast)
    version = parent_forecast["release_id"]
    data = read_json(checked(root,parent_forecast["calculation_recipe"]))
    validate(data,parent_forecast)
    proof, folder, model, state, last = bound_model(root, data)
    check(instant(proof["frozen"]) <= instant(parent_forecast["as_of"]), "FIT_AFTER_CUTOFF")
    check(last < parent_forecast["information_cutoff"], "LATE_HISTORY")
    schedule = fixtures(reader,parent_forecast,last)
    sides = projected_starts(state,schedule,model,model["effect"]["prior"],SEED)[game_id]
    for i, group in enumerate(sides):
        check(any(r["id"] for r in group),"NO_NAMED_INPUT")
        for r in group:
            if r["id"]:
                check(state.latest[r["id"]][0] == (home,away)[i] and r["confirmed"] < parent_forecast["information_cutoff"],
                      "PLAYER_EVIDENCE")
    sample = sample_live(root,parent_forecast)
    card = dict(gid=game_id,version=version,sides=sides,elo=(parent_forecast.get("elo_adjustment") or {}).get("q_elo"),
                sample_sha256=sha256(sample).hexdigest())
    sample_data,law = read_projection(root,folder,card,sample=sample)
    check(sample_data["score"].tolist()==parent_forecast["forecast"]["score_pair"]["probabilities"],"WRONG_SCORE")
    parts = {"sample": sample, "score": score_bytes(sample, version)}
    rows, objects = [], {}
    for i, side in enumerate(sides):
        group = display_roster(side)
        for j in range(len(group)):
            row = goalie_row(group,law,i,j)
            rows.append(row)
            player_id = row["player_id"] or 0
            stats = {m:goalie_row(group,law,i,j,m)[m] for m in METRICS}
            key = f"{SIDES[i]}-{player_id}"
            raw = gzip.compress(json_bytes(stats),mtime=0)
            objects[key] = sha256(raw).hexdigest()
            parts[objects[key]] = raw
    validate_rows(rows)
    check(now_utc() < instant(start),"MATCH_STARTED")
    record = dict(schema=FORMAT,scope=SCOPE,gid=game_id,version=version,identity=parent_forecast["identity"],
                  as_of=parent_forecast["as_of"],cutoff=parent_forecast["information_cutoff"],recipe=parent_forecast["calculation_recipe"]["sha256"],
                  seal=proof["seal"],frozen=proof["frozen"],last_day=last,inputs=card,schedule=schedule,
                  alpha=model["effect"]["alpha"],goalies=rows,objects=objects)
    if data.get("weekly_run"):
        record["weekly_run"] = data["weekly_run"]
    record["key"] = digest(record)
    parts["card"] = gzip.compress(json_bytes(record), mtime=0)
    database.save(root, [("live_r1", game_id, version, name, data) for name, data in parts.items()])
    return record


def card_bytes(root, gid, version):
    payload = database.fetch(root, "live_r1", version, gid=gid)
    if payload is not None:
        return gzip.decompress(payload)
    path = address(root, gid, version) / "release.json"
    return path.read_bytes() if path.is_file() else None


def card_hash(root, gid, version):
    raw = card_bytes(root, gid, version)
    return sha256(raw).hexdigest() if raw is not None else None


# Проверяем привязку распределения к исходной карточке по хешу
def metric_bytes(root, gid, version, key, *, source=False):
    check(re.fullmatch("[0-9a-f]{64}", key), "INVALID_METRIC_KEY")
    raw = None if source else database.fetch(root, "live_r1", version, gid=gid, part=key)
    if raw is None:
        raw = (address(root, gid, version) / (key + ".gz")).read_bytes()
    check(sha256(raw).hexdigest() == key, "METRIC_HASH")
    return raw


def sample_bytes(root, doc, *, source=False):
    inputs = doc["inputs"]
    raw = None if source else database.fetch(root, "live_r1", doc["version"], gid=doc["gid"], part="sample")
    if raw is None:
        path = (root / relocated(inputs["path"])).resolve()
        check(path.is_relative_to(root.resolve()), "SAMPLE_PATH")
        raw = path.read_bytes()
    check(sha256(raw).hexdigest() == inputs["sample_sha256"], "R1_SAMPLE_HASH")
    return raw


def load(root,parent_forecast):
    raw = card_bytes(root, parent_forecast["identity"]["game_id"], parent_forecast["release_id"])
    return verify(root, parent_forecast, json.loads(raw)) if raw is not None else None


def verify(root, parent_forecast, doc):
    game_id = parent_forecast["identity"]["game_id"]
    if doc.get("weekly_run"):
        proof = admitted(root, doc["weekly_run"])
        package = read_json(checked(root, parent_forecast["calculation_recipe"]))
        check(package["weekly_run"] == doc["weekly_run"]
              and proof["direct_fit"]["sha256"] == package["direct_fit_sha256"], "UNPAIRED_VERSION")
    else:
        proof = protocol(root)
    check(doc["schema"]==FORMAT and doc["scope"]==SCOPE and doc["version"]==parent_forecast["release_id"]
          and doc["gid"]==game_id and doc["identity"]==parent_forecast["identity"] and doc["as_of"]==parent_forecast["as_of"]
          and doc["recipe"]==parent_forecast["calculation_recipe"]["sha256"]
          and doc["cutoff"]==parent_forecast["information_cutoff"] and doc["last_day"] < doc["cutoff"]
          and instant(doc["frozen"])<=instant(doc["as_of"]) and doc["seal"]==proof["seal"]
          and doc["key"]==digest({k:v for k,v in doc.items() if k!="key"}),"INVALID_PUBLICATION")
    validate_rows(doc["goalies"])
    return doc


# Сохраняем исходную выборку для повтора и распределения для отдельных карточек
def records(root, parent_forecast, expected=None):
    game_id, version = parent_forecast["game_id"], parent_forecast["release_id"]
    raw = card_bytes(root, game_id, version)
    if raw is None and expected is None:
        return []
    check(raw is not None, "MISSING_R1_RELEASE")
    if expected is not None:
        check(sha256(raw).hexdigest() == expected, "R1_RELEASE_HASH")
    doc = verify(root, parent_forecast, json.loads(raw))
    check(set(doc["objects"]) == {f"{r['side']}-{r['player_id'] or 0}" for r in doc["goalies"]},
          "MISSING_GOALIE_METRICS")
    parts = {"card": gzip.compress(raw, mtime=0), "sample": sample_bytes(root, doc)}
    parts["score"] = score_bytes(parts["sample"], version)
    for key in set(doc["objects"].values()):
        parts[key] = metric_bytes(root, game_id, version, key)
    return [("live_r1", game_id, version, name, data) for name, data in parts.items()]


def view(root,gid,version,kind,research,side,player_id,metric,reader=None):
    calendar = reader.calendar if reader else load_calendar(root)
    game = calendar["games"].get(str(gid),{}).get("game")
    if not game:
        return None
    reader = reader or Reader(root,calendar=calendar)
    selected = reader.full(gid, version=version, read_detail=False)
    parent_metadata = selected.get("parent_meta")
    if parent_metadata is None and selected.get("detail"):
        parent_metadata = reader.full(gid, version=version).get("detail")
    if not parent_metadata or parent_metadata["release_id"]!=version:
        return None
    parent(parent_metadata,game)
    try:
        doc = load(root,parent_metadata)
    except (OSError,ValueError,TypeError,KeyError):
        # При повреждении карточки не показываем устаревшие вероятности
        doc = None
    if not doc:
        if kind!="roster" or game["state"] not in ("FUT","PRE") or research or instant(game["start_time_utc"])<=reader.at:
            return None
        return dict(game_id=gid,release_id=version,stat_scope=SCOPE,mode="CANDIDATES",
                    clubs=[game["home"],game["away"]],candidates=candidates(root,parent_metadata))
    if research and research!=doc["key"]:
        return None
    result = dict(game_id=gid,release_id=version,research_id=doc["key"],stat_scope=SCOPE,
                  mode="GOALIE_RESEARCH",clubs=[game["home"],game["away"]],
                  context=dict(game_id=gid,scope=SCOPE,mode="GOALIE_RESEARCH",parent_release_id=version,
                               release_id=doc["key"],law_fingerprint=doc["key"],law_id=RULES["version"],
                               model_policy_id=doc["seal"],elo_alpha=doc["alpha"],origin="RESEARCH_ONLY",
                               selection_policy_version="parent-exact-v1"))
    if kind=="roster":
        return result | dict(goalies=doc["goalies"])
    if kind=="summary":
        return result
    if kind=="player" and side in SIDES and metric in METRICS:
        for row in doc["goalies"]:
            if (row["player_id"] or 0)==player_id and row["side"]==side:
                sha=doc["objects"][f"{side}-{player_id}"]
                packed = metric_bytes(root, gid, version, sha)
                laws=json.loads(gzip.decompress(packed))[metric]
                return result | row | {metric:{k:present(v,metric) for k,v in laws.items()}}
    return None


def enqueue(root,gid,version):
    (root/ROOT/"queue").mkdir(parents=True,exist_ok=True)
    atomic_write(root/ROOT/"queue"/f"{gid}-{version}.json",json_bytes([int(gid),version]))


def run(root, ids=(), limit=8):
    directory=root/ROOT
    with state_lock(directory,wait=False),threadpool_limits(limits=1):
        engine.initialize_worker()
        if not (directory/"membership.json").exists():
            membership(root)
        reader=Reader(root)
        todo=defaultdict(list)
        for path in (directory/"queue").glob("*.json"):
            game_id,version=read_json(path)
            todo[game_id].append(path)
        games=[x["game"] for x in reader.calendar["games"].values()
               if x["game"]["game_type"]==2 and classify(x["game"],reader.at)=="ELIGIBLE"]
        games.sort(key=lambda x:(x["start_time_utc"],x["game_id"]))
        status=directory/"status.json"
        log=read_json(status) if status.exists() else {}
        results={}
        attempts=0
        for game in games:
            game_id=game["game_id"]
            if ids and game_id not in ids:
                continue
            index=reader.index["games"].get(str(game_id),{})
            signature=digest([index.get("published"),index.get("target"),reader.policy.version,
                              identity(dict(identity=game))])
            prev=log.get(str(game_id),{})
            if not ids and game_id not in todo and prev.get("signature")==signature:
                if prev.get("status")=="READY":
                    if prev.get("sha256") and prev["sha256"] == card_hash(root, game_id, prev["version"]):
                        continue
                    if prev.get("legacy") and lookup(root,game_id,prev["version"]):
                        continue
                if prev.get("retry") and instant(prev["retry"])>reader.at:
                    continue
            version=None
            try:
                d=reader.full(game_id).get("detail")
                check(d,"NO_PARENT")
                version=d["release_id"]
                parent(d,game)
                if lookup(root,game_id,version):
                    results[game_id]="EXISTING"
                elif load(root,d):
                    results[game_id]="READY"
                else:
                    attempts+=1
                    publish(reader,d)
                    results[game_id]="PUBLISHED"
                if results[game_id] != "EXISTING" and database.signature(root, "live_r1", version, gid=game_id) is None:
                    database.save(root, records(root, d))
                log[str(game_id)]=dict(signature=signature,version=version,status="READY",at=now_utc().isoformat(),
                                   legacy=results[game_id]=="EXISTING",sha256=card_hash(root, game_id, version))
            except Exception as exc:
                reason=type(exc).__name__+": "+str(exc)[:240]
                results[game_id]=reason
                failures=prev.get("failures",0)+1 if prev.get("version")==version else 1
                log[str(game_id)]=dict(signature=signature,version=version,status="RETRY",reason=reason,
                    failures=failures,retry=(now_utc()+timedelta(minutes=min(120,2**min(7,failures)))).isoformat())
            atomic_write(status,json_bytes(log))
            if game_id in todo:
                for queued in todo[game_id]:
                    queued.unlink(missing_ok=True)
            if attempts>=limit or len(results)>=max(40,limit):
                break
        return results
