from collections import Counter, defaultdict
from ice_engine.recovery.rules import CountFact
from .rules import METRICS, joint_sog_goals, keeper_replacement, merge


def summarize_events_reg(rows,teams):
    known=defaultdict(Counter)
    refs=defaultdict(list)
    for row in rows:
        if row["team"] not in teams:
            continue
        p=row["player_id"]
        p=p if isinstance(p,int) and p>0 else None
        stats=known[row["team"]]
        stats["sog",p]+=1
        stats["goals",p]+=int(row["goals"]==1)
        if len(refs[row["team"],p])<10:
            refs[row["team"],p].append([row["source_id"],row["source_row"]])
    return known,refs


def conservative_zero(side,metric):
    return (side["event_counts"][metric][0] is not None and
            bool(side["box"]["event_coverage"].get(metric)) and side["anonymous"][metric]==0)


def actor_facts(gid,team,sides, roster,keep,old_key, prior, confirmed_events, refs, authorities):
    """Не превращаем сумму команды в свидетельство авторства."""
    team_side=sides[team]
    known_events=confirmed_events[team]
    all_ids=roster.keys()|keep.keys()|old_key.keys()|prior.keys()|{player_id for _,player_id in known_events if player_id is not None}
    items,conflicts={},[]
    for player_id in sorted(all_ids):
        record=roster.get(player_id)
        parent=old_key.get(player_id)
        previous=prior.get(player_id,{})
        actual_role=("SKATER" if record is not None else "GOALIE" if player_id in keep else
                     previous.get("role") if previous else "OTHER_UNCLASSIFIED" if ("sog",player_id) in known_events else "UNOBSERVED")
        absent=not record and player_id not in keep and ("sog",player_id) not in known_events and team_side["both_covered"]
        goalkeeper=keep.get(player_id)
        p_time=(record.get("time") if record else goalkeeper.get("time") if goalkeeper else None) or (
            parent.get("toi") if parent else None) or {}
        if not p_time and absent:
            p_time=dict(full=0,reg=0,lower=0,upper=0,full_play=0,reg_play=0,reason="ABSENCE_IN_VERIFIED_PROTOCOL")
        if parent and parent.get("reg_play")==1 and p_time.get("reg_play") is None:
            p_time=dict(p_time,reg_play=1)
        if parent and parent.get("full_play")==1 and p_time.get("full_play") is None:
            p_time=dict(p_time,full_play=1)
        if (team,player_id) in refs:
            if p_time.get("reg")==0 or p_time.get("full")==0:
                p_time={k:v for k,v in p_time.items() if k not in {"reg","full","lower","upper","normalized"}}
                p_time["reason"]="TIME_CONTRADICTS_OBSERVED_REGULATION_EVENT"
            p_time=dict(p_time,reg_play=1,full_play=1)
        positive_legacy=previous.get("participation_status") in ("PLAYED_REGULATION_CONFIRMED","PLAYED_FULL_GAME_CONFIRMED",
            "PLAYED_GAME_NOT_REGULATION_PROVEN")
        if positive_legacy:
            p_time=dict(p_time,full_play=1)
            if previous.get("participation_mask")==1 and previous["participation_status"]=="PLAYED_REGULATION_CONFIRMED":
                p_time["reg_play"]=1
        proof=dict(raw_player=record["aux"]["source"] if record else goalkeeper.get("source") if goalkeeper else None,
                   event_rows=refs.get((team,player_id),()),parent_player_fact=bool(previous))
        out=dict(role=actual_role,position="G" if goalkeeper else (record or previous).get("position"),
                 event={},protocol={},counts={},time=p_time,source_proof=proof,observed=record is not None or (team,player_id) in refs,
                 full_sog=record.get("full_sog") if record else None,
                 observed_event={metric:known_events[metric,player_id] for metric in METRICS})
        for metric in METRICS:
            p_record=record.get(metric) if record is not None else None
            if isinstance(p_record,CountFact):
                p_record=p_record.packed()
            point=(parent["proto"][metric] if parent else None) or p_record or [None,None,None,"NO_DIRECT_PROTOCOL"]
            if point[0] is None and absent and actual_role in ("UNOBSERVED",None) and not positive_legacy:
                point=[0,0,0,"ABSENCE_IN_VERIFIED_PROTOCOL"]
            if conservative_zero(team_side,metric):
                seen=[known_events[metric,player_id],"REGULATION_AUTHORED_EVENT_COUNT"]
            elif parent and parent["event"][metric][0] is not None:
                seen=parent["event"][metric]
            elif previous.get(metric+"_mask")==1 and team_side["event_counts"][metric][0] is not None:
                seen=[previous[metric+"_reg"],"ACCEPTED_FACTS_EXACT_PERSONAL_COUNTER"]
            else:
                seen=[None,"EVENT_PERSONAL_COVERAGE_UNPROVEN"]
            attest=authorities.get((gid,team,player_id,metric))
            out["event"][metric]=seen
            out["protocol"][metric]=point
            out["counts"][metric]=merge(seen[0],point[0],proof=attest,lower=point[1],upper=point[2])
        joint_invalid=joint_sog_goals(out["counts"])
        if joint_invalid or any(c[1] in {"CONFLICT","ATTESTED"} and out["event"][m][0]!=out["protocol"][m][0]
                                for m,c in out["counts"].items()):
            for m,c in out["counts"].items():
                if c[1] not in {"CONFLICT","ATTESTED"}:
                    continue
                e,pv=out["event"][m],out["protocol"][m]
                conflicts.append(dict(phase="R2",game_id=gid,team=team,player_id=player_id,metric=m,
                    scope="regulation",role=actual_role,event=e[0],protocol=pv[0],event_rule=e[1],protocol_rule=pv[-1],
                    event_team=team_side["event_counts"][m][0],protocol_team=team_side["protocol_counts"][m][0],
                    coherent=c[0],sensitivity_value=c[2],status=c[1],reason=c[3],sources=proof))
        items[player_id]=out
    return items,conflicts


def observe_equivalent_totals(teams,sides,actors,events):
    """Командный итог и остатки сохраняют границу определения «все авторы»."""
    for team in teams:
        side=sides[team]
        outcome=side["counts"]
        for metric in METRICS:
            values=[p["counts"][metric][0] for p in actors[team].values()]
            exact_named=sum(n for n in values if n is not None)
            total,status,sensitive,reason=outcome[metric]
            # Если сумма по известным игрокам отличается,
            # сохраняем исходные показатели
            if total is not None and exact_named>total:
                outcome[metric]=(None,"CONFLICT",sensitive,"NEGATIVE_DISJOINT_REMAINDER")
            if outcome[metric][0] is None and status=="UNKNOWN" and side["both_covered"]:
                reliable=(side["box"]["event_coverage"].get(metric) and side["anonymous"][metric]==0)
                required=[p for p,o in actors[team].items() if o["role"] in ("SKATER","GOALIE","OTHER_UNCLASSIFIED")]
                scope_equal=(reliable and all(actors[team][p]["counts"][metric][0] is not None for p in required)
                             and len(required)>0)
                if scope_equal and all(actors[team][p]["counts"][metric][0]==events[team][metric,p] for p in required):
                    outcome[metric]=(exact_named,"RECONSTRUCTED_SUM",exact_named,"PROVEN_DISJOINT_AUTHOR_SET")
        joint_sog_goals(outcome)


def channels(gid,frame,timing,siderows,skaters,goalies,old_candidates,legacy,reg_rows,authorities):
    teams=tuple(dict.fromkeys(t for t in (frame["home"],frame["away"]) if t))
    ev,refs=summarize_events_reg(reg_rows,teams)
    side={}
    keeper_by=defaultdict(dict)
    player_by=defaultdict(dict)
    candidate_by=defaultdict(dict)
    parent_authors=defaultdict(dict)
    for a in goalies:
        keeper_by[a["team"]][a["player"]]=a
    for a in skaters:
        player_by[a["team"]][a["player"]]=a
    for p in old_candidates:
        candidate_by[p["team"]][p["player"]]=p
    for p in legacy["player_game_facts"]:
        parent_authors[p["team_id"]][p["player_id"]]=p
    covered=len(teams)==2 and all(siderows.get(t,{}).get("roster",{}).get("covered") for t in teams)
    for team in teams:
        box=siderows[team]
        e,p=box["event"],box["proto"]
        merged={m:merge(e[m][0],p[m][0],proof=authorities.get((gid,team,None,m))) for m in METRICS}
        if frame["hard_conflict"] or frame["as_of_date"] is None:
            merged={m:merged[m] if merged[m][1]=="ATTESTED" else (None,"UNKNOWN",None,"NO_REGULATION_ADMISSION") for m in METRICS}
        side[team]=dict(event_counts=e,protocol_counts=p,counts=merged,box=box,
              admitted_counts=frame["as_of_date"] is not None and not frame["hard_conflict"],
              anonymous={m:ev[team][m,None] for m in METRICS},both_covered=covered,keeper_ids=sorted(keeper_by[team]),
              goalie_replacement=keeper_replacement(box["goalie"],timing["details"]["completion"],
                  timing["gameplay_duration_seconds"],box["roster"]["covered"]))
    all_actors,conflicts={},[]
    for team in teams:
        data,found=actor_facts(gid,team,side,player_by[team],keeper_by[team],candidate_by[team],
            parent_authors[team],ev,refs,authorities)
        if frame["hard_conflict"] or frame["as_of_date"] is None:
            for value in data.values():
                value["counts"]={m:value["counts"][m] if value["counts"][m][1]=="ATTESTED" else
                                  (None,"UNKNOWN",None,"NO_REGULATION_ADMISSION") for m in METRICS}
        all_actors[team]=data
        conflicts.extend(found)
    if not frame["hard_conflict"] and frame["as_of_date"] is not None:
        observe_equivalent_totals(teams,side,all_actors,ev)
    return side,all_actors,conflicts
