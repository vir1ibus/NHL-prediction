from collections import Counter, defaultdict
import json
from ice_engine.baselines.gate import selected_role
from ice_engine.baselines.storage import unpacked
from ice_engine.core.files import digest
from ice_engine.recovery.history import PLAYER_FIELDS, SITUATIONS, WINDOWS
from .contract import MAX_BUDGET, MAX_SLOT, RESIDUALS
from .parent import check

SCHEMA = {name: ("day TEXT,gid INTEGER,sha256 TEXT,body BLOB", "day,gid")
          for name in ("frames", "history_rows", "targets")}
CLOCK_FIELDS = {name: PLAYER_FIELDS.index(name) for name in
                ("reg", "full", "role_rank", "shift_count", "shift_length", "on_off_attempts",
                 "situation_5on5", "situation_5on4", "situation_4on5", "situation_other")}


def row_stream(db, table, day=None):
    fields = "day,gid,sha256,body"
    rows = db.execute(f"SELECT {fields} FROM {table} ORDER BY day,gid" if day is None else
                      f"SELECT {fields} FROM {table} WHERE day=? ORDER BY gid", () if day is None else (day,))
    for d, game_id, sha, raw in rows:
        yield d, game_id, sha, unpacked(raw, sha)


def present(value):
    return type(value) is int and value >= 0


def side_roster(box, actors, pool, same_game_other_ids, gid, team):
    roster, values = box["roster"], box["budget"]
    budget, exact = values["protocol_reg"], values["exact_reg"]
    check(all(k is None or present(k) for k in (budget, exact)),
          f"INVALID_R2_CLOCK_BUDGET. {gid} {team}")
    usable = [r for r in actors if r[3] is not None]
    players = [r for r in usable if r[3]>0 and r[5]==1]
    listed = sum(r[3] for r in usable)
    missing = values["expected_protocol_players"]-len(usable)
    fully_proved = (roster["covered"] and budget is not None and len(players)>0 and missing==0
                    and listed==budget and 0<budget<=MAX_BUDGET and
                    not any(r[0] in same_game_other_ids or r[1]=="U" for r in players))
    outside = [r for r in players if r[0] not in pool]
    reason = ("RECOVERED_SUBSET" if fully_proved else "PROTOCOL_REG_UNAVAILABLE" if budget is None else
              "ROSTER_UNPROVED" if not roster["covered"] else "NAMED_CLOCKS_OR_ROLES_INCOMPLETE")
    return dict(budget=budget, exact=exact, covered=bool(roster["covered"]), complete=fully_proved, reason=reason,
                listed_reg_seconds=listed, expected_protocol=values["expected_protocol_players"], measured_rows=len(usable),
                positive_count=len(players), outside_count=len(outside), outside_seconds=sum(p[3] for p in outside),
                counts=[sum(r[1]==role for r in players) for role in ("F", "D")],
                outside_by_role=[sum(r[1]==role for r in outside) for role in ("F","D")],
                actors=players)


def historical_features(raw, wanted, day):
    fields, measured = {}, Counter()
    for level, team, actor, last, pool_hash, _, data in raw["time_and_roles"]:
        if level!="PLAYER" or (team,int(actor)) not in wanted:
            continue
        check(last is None or last<day, f"R2_HISTORICAL_FEATURE_NOT_PAST. {team}/{actor}/{day}")
        wins=[]
        for w, stats in zip(WINDOWS,data["player"]):
            if stats is None:
                wins.append(None)
                continue
            values={label:stats[ix] for label,ix in CLOCK_FIELDS.items()}
            # Для ролей в R2 берём смены, звенья и ситуации за весь матч.
            # Для модели времени на льду берём данные из reg за три периода
            win={k:values[k] for k in ("reg","full","role_rank","shift_count","shift_length")}
            win["situation_share"]=[values["situation_"+s][2] for s in SITUATIONS]
            for name in ("reg","full","shift_count","shift_length"):
                measured[name]+=int(win[name][0]>0)
            measured["past_situations"]+=sum(int(v[0]>0) for v in win["situation_share"])
            wins.append(win)
        combinations=data["line_5on5"]
        if combinations:
            check(combinations["as_of_max"]<day, f"R2_COMBINATION_AFTER_CUTOFF. {team}/{actor}/{day}")
            measured["past_5on5_combinations"]+=1
        fields[team,int(actor)]=dict(latest=last,source_games=data["source_games"],club_games=data["club_source_games"],
            windows=wins,club_history=data["club_history"],line_5on5=None if combinations is None else
            {k:combinations[k] for k in ("as_of_max","games","windows")})
    check(fields.keys()==wanted,"R2_PLAYER_HISTORY_KEYS_DO_NOT_MATCH_POOL")
    return fields, measured


def frame(doc, forecast_sha, pools, frozen, now, split, year, teams):
    check((doc["as_of_date"],doc["split"],doc["season"])==(now,split,year)
          and now==doc["history_cutoff_exclusive"] and [t["team"] for t in doc["teams"]]==teams
          and (doc["max_history_date"] is None or doc["max_history_date"]<now)
          and (doc["parent_feature_max_history_date"] is None or doc["parent_feature_max_history_date"]<now),
          f"BASELINES_FORECAST_NOT_ON_R2_CALENDAR. {doc['game_id']}")
    wanted={(team, p["player_id"]) for team in teams for p in pools[team][1]}
    features, measured=historical_features(frozen,wanted,now)
    sides=[]
    for b0 in doc["teams"]:
        team=b0["team"]
        pool_hash, people=pools[team]
        ids=[x["player_id"] for x in people]
        check(ids==sorted(set(ids)) and ids==[p[0] for p in b0["players"]] and
              pool_hash==b0["pool_sha256"]==digest(ids)
              and [r[0] for r in b0["residuals"]]==list(RESIDUALS), f"BASELINES_R2_POOL_MISMATCH. {doc['game_id']} {team}")
        players=[]
        for original, node in zip(people,b0["players"]):
            person=node[0]
            check(node[1]==selected_role(original["historical_role"])
                  and (original["last_date"] is None or original["last_date"]<now),
                  f"R2_PLAYER_ROLE_OR_DATE_MISMATCH. {doc['game_id']} {person}")
            players.append(dict(id=person,role=node[1],last_date=original["last_date"],
                last_team=original["last_observed_team"],mean_seconds=node[5][2],
                history=features[team,person]))
        sides.append(dict(team=team,pool_sha256=pool_hash,players=players))
    candidate_phase=dict(id=doc["game_id"],day=now,split=split,year=year,sides=sides,
        feature=doc["feature_version"],pool_version=doc["candidate_pool_version"],
        baseline_id=doc["forecast_id"],baseline_sha256=forecast_sha,max_feature_day=doc["parent_feature_max_history_date"],
        baseline_history_day=doc["max_history_date"])
    return candidate_phase, measured


def read_actor_teams(db, gid):
    result=defaultdict(list)
    for team,player,details in db.execute("SELECT team,player,details FROM actor_facts WHERE game_id=? "
                                          "AND role='SKATER' ORDER BY team,player",(gid,)):
        obj=json.loads(details)
        time=obj["time"]
        reg,full=time.get("reg"),time.get("full")
        check(reg is None or present(reg) and reg<=MAX_SLOT, f"INVALID_R2_ACTOR_REG_SECONDS. {gid} {player}")
        result[team].append([player,selected_role(obj["position"]),full,reg,time.get("full_play"),time.get("reg_play")])
    return result
