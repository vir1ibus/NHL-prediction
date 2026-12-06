import json
import zlib
from collections import Counter, defaultdict
from contextlib import ExitStack, closing
from datetime import date, timedelta
from hashlib import sha256

from ice_engine.baselines import gate
from ice_engine.core.files import file_hash, read_json
from ice_engine.core.state import inside
from ice_engine.forecast.ice_time import observations
from ice_engine.individual import fit as rates
from ice_engine.recovery.store import reader
from ice_engine.roster import inputs as rosters
from ice_engine.source_archive import contract as source
from ice_engine.team import data as team
from ice_engine.team.parent import check


def manifests(refs):
    catalog = defaultdict(dict)
    for x in read_json(refs["recovery_manifest.json"])["partitions"]:
        desc = x["descriptor"]
        if desc["kind"] not in ("history", "facts", "evaluation"):
            continue
        catalog[desc["month"]][desc["kind"]] = x
    check(all(set(month) == {"history", "facts", "evaluation"} for month in catalog.values()),
          "FORECAST_R2_MONTH_INCOMPLETE")
    return catalog


class Inputs:
    def __init__(self, project, refs, access):
        self.project, self.access = project, access
        self.catalog = manifests(refs)
        self.tables, self.checked = {}, set()
        self.resources = ExitStack()
        self.normal = None

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.resources.close()

    def file(self, month, layer):
        reference = self.catalog[month][layer]
        p = inside(self.project, reference["file"])
        if p not in self.checked:
            check(file_hash(p) == reference["sha256"], "FORECAST_R2_PARTITION_CHANGED")
            self.checked.add(p)
        return p

    def table(self, month, layer):
        key = month, layer
        if key not in self.tables:
            self.tables[key] = self.resources.enter_context(closing(reader(self.file(month,layer))))
        return self.tables[key]

    def load_pregame(self, fixture):
        self.access.authorize_forecast(fixture)
        db = self.table(fixture.day[:7], "history")
        d, year, split, asof, prev, h = db.execute(
            "SELECT day,season,split,as_of_date,max_history_date,frozen_sha256 "
            "FROM forecast_registry WHERE game_id=?", (fixture.game_id,)).fetchone()
        check((d,year,split,asof)==(fixture.day,fixture.season,fixture.split,fixture.day) and (not prev or prev<fixture.day),
              "FORECAST_R2_PREGAME_CUTOFF_CHANGED")
        h2, form, body = db.execute("SELECT sha256,format,body FROM snapshots WHERE game_id=?", (fixture.game_id,)).fetchone()
        raw = zlib.decompress(body)
        check(form == "canonical_json_zlib_v1" and sha256(raw).hexdigest()==h2==h, "FORECAST_R2_PREGAME_SNAPSHOT_CHANGED")
        pools = {t:(key,json.loads(items)) for t,key,items in db.execute(
            "SELECT team,pool_sha256,keys_json FROM frozen_pools WHERE game_id=?", (fixture.game_id,))}
        check(set(pools)=={fixture.home,fixture.away}, "FORECAST_R2_PREGAME_CLUBS_CHANGED")
        frame = dict(id=fixture.game_id,day=fixture.day,year=fixture.season,split=fixture.split,feature=h,r2_max_source_day=prev,
                     sides=[[t,pools[t][0],[[p["player_id"],gate.selected_role(p["historical_role"])] for p in pools[t][1]]]
                            for t in (fixture.home,fixture.away)])
        snapshot = json.loads(raw)
        team_frame = team.project_snapshot(snapshot, frame)
        return frame, pools, snapshot, team_frame

    def load_outcome(self, fixture, frame, pools, team_frame):
        self.access.outcome(fixture)
        facts = self.table(fixture.day[:7], "facts")
        eval_db = self.table(fixture.day[:7], "evaluation")
        if self.normal is None:
            self.normal = self.resources.enter_context(closing(reader(inside(self.project, "data/EDA/moneypuck.sqlite"))))
        return outcome(fixture, frame, pools, team_frame, facts, eval_db, self.normal)


def team_and_players(gid, fixture, pools, facts, evaluation):
    # Точки и условные векторы проверяем по тем же правилам,
    # что и при допуске модели
    sides = gate.group_payload
    side_docs = {team_id:json.loads(v) for team_id,v in facts.execute("SELECT team,details FROM side_facts WHERE game_id=?", (gid,))}
    actors = gate.player_payload(facts,gid)
    keys = defaultdict(dict)
    for team_id,player_id,body in evaluation.execute("SELECT team,player,details FROM evaluation_keys WHERE game_id=? ORDER BY team,player",(gid,)):
        keys[team_id][player_id] = json.loads(body)
    selected = {(team_id,m):tuple(row) for team_id,m,*row in evaluation.execute(
        "SELECT team,mode,team_total,coarse,full,informative,remainder,details FROM conditional_observations "
        "WHERE game_id=? ORDER BY team,mode",(gid,))}
    actual = []
    partial = {}
    for team_id in (fixture.home,fixture.away):
        side = side_docs[team_id]
        pool_id, members = pools[team_id]
        order = [v["player_id"] for v in members]
        people = keys[team_id]
        check(order==sorted(people), "FORECAST_R2_JOIN_KEYS_CHANGED")
        variants = {m:gate.checked_observation(selected[team_id,m],side,actors[team_id],order,people,m,pool_id,f"{gid}/{team_id}/{m}")
                    for m in gate.MODES}
        vectors = {m: x[0] for m,x in variants.items()}
        goals = gate.goal_vector(side,actors[team_id],order,people,vectors[gate.CHANNEL])
        truth = {m:[gate.team_point(side,"sog",m),gate.team_point(side,"goals",m)] for m in gate.MODES}
        n,g = truth[gate.CHANNEL]
        observed = []
        for player_id in order:
            a = people[player_id]
            time = a["time"]
            s,gp = (a["counts"][m] for m in ("sog","goals"))
            reg = time["reg"] if time.get("reg_play")==1 and time.get("reg") else None
            role = gate.selected_role(actors[team_id][player_id]["position"] if player_id in actors[team_id] else
                                      next(x["historical_role"] for x in members if x["player_id"]==player_id))
            observed.append([player_id,s[0],gp[0],reg,time.get("reg_play"),s[1]=="CONFLICT",role])
        actual.append(dict(team=team_id,pool_sha256=pool_id,sides=truth,vectors=vectors,
            proof={m:x[1] for m,x in variants.items()},goals=goals,players=observed,
            budget=side["box"]["budget"]["protocol_reg"],joint=gate.joint_points(side,n,g,team=True)))
        detail = json.loads(selected[team_id,gate.CHANNEL][-1])
        columns = ["player:"+str(player_id) for player_id in order]+["residual:"+k for k in source.RESIDUALS]
        known = dict(detail["known"])
        partial[team_id] = [known.get(k) for k in columns]
    return actual, side_docs, actors, keys, partial


def historical_rows(fixture, actual, side_docs, keys, actors, pools, facts, game_id, admitted):
    baseline, roster, rate_obs, pi_obs, increments = [], [], [], [], []
    full = all(team_data["vectors"][gate.CHANNEL] is not None for team_data in actual)
    skaters = rosters.read_actor_teams(facts,game_id)
    for i, team_data in enumerate(actual):
        team_id = team_data["team"]
        own = {roster_entry["player_id"]:roster_entry for roster_entry in pools[team_id][1]}
        other = actual[1-i]["team"]
        dup = {roster_entry[0] for roster_entry in skaters[other] if roster_entry[3] and roster_entry[5]==1}
        proof = rosters.side_roster(side_docs[team_id]["box"],skaters[team_id],own,dup,game_id,team_id)
        shape = proof["counts"]+proof["outside_by_role"] if proof["complete"] else None
        roster.append([team_id,proof["budget"] if shape else None,shape,
                       [[player_id,r,reg,player_id not in own] for player_id,r,_,reg,_,_ in proof["actors"]]])
        team_shots,team_goals = team_data["sides"][gate.CHANNEL]
        vector = team_data["vectors"][gate.CHANNEL] if full else None
        goals = team_data["goals"] if full else None
        people, used_rate, used_pi = [], [], []
        for player_id,player_shots,player_goals,reg,play,conflict,role in team_data["players"]:
            entry = keys[team_id][player_id]
            sg = gate.joint_points(entry,player_shots,player_goals)
            old_s, old_g = (player_shots if full else None, player_goals if full and sg else None)
            people.append([player_id,role,old_s,old_g,reg,play])
            if r := rates.rate_row(player_id,role,old_s,reg):
                used_rate.append(r)
            if r := rates.conversion_row(player_id,role,old_s,old_g):
                used_pi.append(r)
            if admitted and old_role_candidate(player_shots, reg, play, conflict, player_id, dup):
                increments.append([team_id,player_id,role,player_shots,reg])
        baseline.append([team_id,team_shots,team_goals if team_data["joint"] else None,team_data["budget"],people,
                         vector[-4:] if vector is not None else None,goals[-4:] if goals is not None else None])
        rate_obs.append([team_id,team_shots,used_rate])
        pi_obs.append([team_id,used_pi])
    identity = dict(id=fixture.game_id,day=fixture.day,split=fixture.split)
    return dict(baseline=baseline if admitted else None, roster=identity|dict(teams=roster) if admitted else None,
                rate=identity|dict(sides=rate_obs) if admitted else None, pi=identity|dict(sides=pi_obs) if admitted else None,
                role_increments=increments)


def old_role_candidate(s,seconds,played,conflict,player,dup):
    return not conflict and player not in dup and played==1 and type(seconds) is int and seconds>0 and type(s) is int


def revised(fixture, kind, history, meta, actual, side_docs, actors, raw, old, partial):
    by_player = Counter(p for data in actors.values() for p,player_data in data.items()
                        if player_data["role"]=="SKATER" and (player_data["time"].get("full_play")==1 or player_data["time"].get("reg_play")==1))
    gids, day = fixture.game_id, fixture.day
    individual, sources, events = observations.read_raw(raw,[gids])
    used_rate = {(t,p):[role,s,x] for t,_,rows in (old["rate"] or {}).get("sides",[]) for p,role,s,x in rows}
    used_pi = {(t,p):[role,s,g] for t,rows in (old["pi"] or {}).get("sides",[]) for p,role,s,g in rows}
    delta = observations.regulation_delta(meta)
    eligible = bool(history and meta["confirmed_calendar"] and not meta["hard_conflict"])
    records=[] 
    teams=[]
    for a in actual:
        t=a["team"]
        for p,player_data in sorted(actors[t].items()):
            records.append(observations.actor(t,p,player_data,individual[gids][t,p],used_rate.pop((t,p),None),used_pi.pop((t,p),None),
                                                delta,kind,eligible,by_player[p]>1))
        b=side_docs[t]
        n,g=(observations.resolved(b["counts"][m]) for m in ("sog","goals"))
        covered=b["box"]["event_coverage"]
        teams.append(dict(team=t,N=n,G=g,events=b["event_counts"],protocol=b["protocol_counts"],decision=b["counts"],
                          unknown_author={m:v if covered.get(m) else None for m,v in b["anonymous"].items()},
                          raw_all_game=list(sources[gids].get(t,(None,None))),exact_budget=b["box"]["budget"]["exact_reg"],
                          protocol_covered=b["both_covered"]))
    records.extend(observations.historical_only(t,p,used_rate.get((t,p)),used_pi.get((t,p)))
                   for t,p in sorted(used_rate.keys()|used_pi.keys()))
    exact=[a["vectors"][gate.CHANNEL] for a in actual]
    old_obs=dict(teams=[fixture.home,fixture.away],partial=partial,exact_vector=exact if all(v is not None for v in exact) else None,
                 **{label:[a["sides"][gate.CHANNEL][i] for a in actual] for i,label in enumerate(("N","G"))})
    return dict(game_id=gids,date=day,season=fixture.season,split=fixture.split,teams=[fixture.home,fixture.away],completion=kind,extra_delta=delta,
                earliest_reconstructed=(date.fromisoformat(day)+timedelta(days=1)).isoformat(),
                availability="RECONSTRUCTED_UNKNOWN_PUBLICATION_TIME",history_allowed=eligible,actors=records,sides=teams,
                unknown_raw_events=events.get(gids,[0,0,0]),legacy=old_obs)


def outcome(fixture, frame, pools, team_frame, facts, evaluation, raw):
    day, year, split, kind, history, blob = facts.execute(
        "SELECT day,season,split,duration,history_allowed,details FROM match_facts WHERE game_id=?",
        (fixture.game_id,)).fetchone()
    check((day,year,split)==(fixture.day,fixture.season,fixture.split), "FORECAST_OUTER_FACT_ADDRESS_CHANGED")
    meta=json.loads(blob)
    old, sides, actors, keys, partial=team_and_players(fixture.game_id,fixture,pools,facts,evaluation)
    hist=historical_rows(fixture,old,sides,keys,actors,pools,facts,fixture.game_id,bool(history))
    est=revised(fixture,kind,history,meta,old,sides,actors,raw,hist,partial)
    return dict(game_id=fixture.game_id,day=fixture.day,split=fixture.split,season=fixture.season,actual=dict(sides=old),v2=est,
                history=hist,team_training=dict(frame=team_frame,values=[team.checked_counts(n,g) for _,n,g,*_ in hist["baseline"]])
                if hist["baseline"] else None)
