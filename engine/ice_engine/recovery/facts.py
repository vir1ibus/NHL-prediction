from collections import Counter, defaultdict

from .events import as_id, explicit_author_is_known, observed_sog_zero, summarize_events, tallies
from .rules import (
    ROLES,
    SITUATIONS,
    CountFact,
    absent_label,
    bench_clock,
    coverage_proof,
    duration,
    goalie_control,
    nonnegative,
    pair,
    protocol_count,
    protocol_index,
    team_protocol_total,
    time_fact,
    validate_protocol_counts,
)

ABSENT = CountFact(None, None, "NO_VALID_FULL_PROTOCOL")
RESIDUALS = ("OTHER_SKATERS", "GOALIE_EVENTS", "UNKNOWN_AUTHOR", "OTHER_UNCLASSIFIED")
MODES = ("PARENT_ORIGINAL", "PARENT_CORRECTED", "EVENT_REVIEWED", "PROTOCOL_RECOVERED")
METRICS = ("sog", "goals")


def normalized_protocol(rows, family):
    for r in rows:
        yield dict(team=r["team"], player=r["player_id"], toi=r["toi_seconds"], position=r["position"],
            situation=r["situation"], opponent=r["opponent"], day=r["game_date"], row_no=r["source_row"],
            source=f"SQLite:{r['source_id']}", sog=r["sog_against"] if family == "goalies" else r["sog"],
            goals=r["goals_against"] if family == "goalies" else r["goals"], shifts=r.get("shifts"),
            attempts=r.get("attempts"), miss=r.get("misses"), blocked=r.get("blocked_attempts"))


def _protocol_key(row):
    return row["team"], row["player"], row["situation"]


def compare_protocol(raw, old):
    """Сравнение полевых по натуральному ключу и каждое общее значение."""
    raw_groups, old_groups = defaultdict(list), defaultdict(list)
    for row in raw:
        raw_groups[_protocol_key(row)].append(row)
    for row in old:
        old_groups[_protocol_key(row)].append(row)
    common = ("toi", "sog", "goals")
    counts = Counter()
    differences = []
    for item in sorted(raw_groups.keys() | old_groups.keys(), key=repr):
        a, b = raw_groups.get(item, []), old_groups.get(item, [])
        av = {tuple(r.get(f) for f in common) for r in a}
        bv = {tuple(r.get(f) for f in common) for r in b}
        if len(av) > 1 or len(bv) > 1:
            counts["AMBIGUOUS"] += 1
        elif not a:
            counts["OLD_ONLY"] += 1
        elif not b:
            counts["CSV_ONLY"] += 1
        elif av == bv:
            counts["UNCHANGED"] += 1
        else:
            counts["VALUE_CHANGED"] += 1
            ar, br = a[0], b[0]
            for f in common:
                counts["CHANGED_" + f.upper()] += int(ar.get(f) != br.get(f))
            if len(differences) < 8:
                differences.append(dict(key=item, raw=[ar.get(f) for f in common], old=[br.get(f) for f in common],
                                        raw_source=(ar["source"],ar["row_no"]), old_source=(br["source"],br["row_no"])))
    return dict(counts=dict(counts), examples=differences)


def event_scope(dur, events, teams, goalie, old_teams, main, extra):
    """Контроль суммы через другой канал, отдельный от точности автора."""
    result = {}
    for i, team in enumerate(teams):
        counterpart = teams[1-i]
        full_goals = goalie[counterpart]["goals"]
        full_sog = goalie[counterpart]["sog"]
        clocks = dur["completion"] and dur["kind"] in {"REG60","OT","SO"}
        no_unchecked_extra = dur["kind"] == "REG60" or events["reliable_extra"]
        reliable_main = clocks and events["reliable_reg"] and {1,2,3} <= {r["period"] for r in events["reg"]}
        goals_scope = False
        if clocks and full_goals is not None and no_unchecked_extra and reliable_main:
            expected = full_goals + main[team]["goals","empty"] + extra[team]["goals","empty"]
            goals_scope = (main[team]["goals"] + extra[team]["goals"] == expected and
                           events["reg_score"]["gaps"] == 0)
            if dur["kind"] != "REG60":
                goals_scope = goals_scope and events["extra_score"]["gaps"] == 0 and (
                    events["extra_score"]["first"] == events["reg_score"]["end"])
        net_distinct = all(r["empty"] in (0,1) for r in events["reg"] + events["extra"] if r["team"] == team and r["sog"])
        sog_scope = (reliable_main and no_unchecked_extra and net_distinct and full_sog is not None
                     and full_sog + main[team]["sog","empty"] + extra[team]["sog","empty"] ==
                     main[team]["sog"] + extra[team]["sog"])
        result[team] = dict(sog=bool(sog_scope), goals=bool(goals_scope), extra_sog=False, extra_goals=False,
                            full_goalie_sog=full_sog, full_goalie_goals=full_goals, no_unchecked_extra=bool(no_unchecked_extra))
        if dur["kind"] in {"OT","SO"} and clocks and events["reliable_extra"] and not events["extra_score"]["gaps"]:
            # При победе в овертайме ждём один гол за дополнительное время.
            # Перед серией буллитов в овертайме голов нет
            result[team]["extra_goals"] = (dur.get("after_reg_score") is not None and
                (dur["kind"] == "OT" and len(events["extra_score"]["goals"]) == 1
                 or dur["kind"] == "SO" and not events["extra_score"]["goals"]))
            exact_old = old_teams.get(team,{})
            if full_sog is not None and exact_old.get("sog_mask") == 1 and net_distinct:
                result[team]["extra_sog"] = (result[team]["extra_goals"] and
                    full_sog + main[team]["sog","empty"] + extra[team]["sog","empty"]
                    == exact_old["sog_reg"] + extra[team]["sog"])
            result[team]["extra_sog"] |= bool(result[team]["extra_goals"] and sog_scope)
    return result


def point_from_old(row, metric):
    return row.get(metric + "_reg") if row.get(metric + "_mask") == 1 else None


def projection(total, known, candidates, residual, mechanism, frozen):
    if total is None or not frozen:
        return dict(total=total, known=[], remainder=None, complement=[], full=None, coarse=None, informative=0,
                    mechanism=mechanism, reason="NO_EXACT_TOTAL_OR_FIXED_POOL")
    if not nonnegative(total) or any(not nonnegative(n) for n in known.values()) or not known.keys() <= candidates:
        raise RuntimeError("INVALID_OBSERVATION_NODE")
    remainder = total - sum(known.values())
    if remainder < 0:
        raise RuntimeError("NEGATIVE_PROJECTION_REMAINDER")
    names = [[f"player:{p}", known[p]] for p in sorted(known)]
    complement = [f"player:{p}" for p in sorted(candidates-known.keys())] + [f"residual:{k}" for k in RESIDUALS]
    coarse = names + [["residual:COARSENED_REST", remainder]]
    full = None
    if residual is not None and candidates == known.keys() and all(k in residual and nonnegative(residual[k]) for k in RESIDUALS):
        if sum(residual.values()) != remainder:
            raise RuntimeError("FULL_OBSERVATION_SUM_CONFLICT")
        full = names + [[f"residual:{k}", residual[k]] for k in RESIDUALS]
    informative = int(total > 0 and bool(names) and len(candidates)+len(RESIDUALS) > 1)
    return dict(total=total, known=names, remainder=remainder, complement=complement, full=full, coarse=coarse,
                informative=informative, full_informative=int(full is not None and informative),
                mechanism=mechanism, reason="OBSERVATION_CONSERVES_TOTAL")


def _line_history(rows, rosters):
    results = {}
    rejected = Counter()
    conflicts = set()
    for row in rows:
        team, line, value = row["team"], row["line"], row["toi"]
        if (team not in rosters or not isinstance(line,str) or len(line) not in (14,21) or not line.isdecimal()
                or row["situation"] != "5on5" or not nonnegative(value)):
            rejected["INVALID_LINE_FORMAT_OR_SCOPE"] += 1
            continue
        width = {"PAIRING":2, "LINE":3}.get(row["position"])
        members = tuple(sorted(int(line[i:i+7]) for i in range(0,len(line),7)))
        if (len(set(members)) != width or not all(p in rosters[team] and rosters[team][p]["valid_role"]
                and value <= rosters[team][p]["clock"].get("5on5",-1) for p in members)):
            rejected["AMBIGUOUS_OR_UNVERIFIED_MEMBERS"] += 1
            continue
        key = team, line
        if key in results and results[key][3] != value:
            conflicts.add(key)
            rejected["CONFLICTING_LINE_KEY"] += 1
        results.setdefault(key, (team,line,members,value,row["source"],row["row_no"]))
    return [row for key,row in sorted(results.items()) if key not in conflicts], dict(rejected)


def _aux(row, by, t, count_valid, stats, preferred):
    full = t["full"]
    cases = {}
    for situation in SITUATIONS[1:]:
        cell = by.get(situation,{})
        clock = cell.get("toi")
        if not nonnegative(clock) or full is not None and clock > full:
            clock = None
        valid = validate_protocol_counts(cell, preferred)[0]
        cases[situation] = [clock, cell.get("sog") if valid else None, cell.get("goals") if valid else None]
    context = [row.get(k) for k in ("on_for","on_against","off_for","off_against")]
    shifts = row.get("shifts")
    if not nonnegative(shifts):
        shifts = None
    starts = [row.get(k) for k in ("oz","dz","nz","fly")]
    if not all(nonnegative(v) for v in starts) or shifts is None or sum(starts) != shifts:
        starts = None
    return dict(situations=cases, shifts=shifts, shift_starts=starts, attempts=row.get("attempts") if count_valid else None,
                misses=row.get("miss") if count_valid else None, on_off=context if all(nonnegative(v) for v in context) else None,
                raw_rank=row.get("rank") if nonnegative(row.get("rank")) else None,
                raw_pim=row.get("pim"), proof=stats, source=[row.get("source"),row.get("row_no")])


def derive_game(game, raw, normalized, old, old_eval, archive_preferred=True, *, duration_override=None):
    teams = tuple(dict.fromkeys(t for t in (game["home"],game["away"]) if t))
    frozen = bool(game["pregame_sha256"])
    normalized_sk = list(normalized_protocol(normalized["skaters"], "skaters"))
    normalized_g = list(normalized_protocol(normalized["goalies"], "goalies"))
    roster, invalid, sk_audit, sk_ex = protocol_index(raw["skaters"] or normalized_sk, teams, game["game_date"], "skaters")
    gol, g_invalid, g_audit, g_ex = protocol_index(raw["goalies"] or normalized_g, teams, game["game_date"], "goalies")
    outcome = summarize_events(raw["shots"], normalized["shots"], (game["home"],game["away"]),
                               game["game_type"] == 2, archive_preferred)
    clock_d, clock = bench_clock(roster, teams)
    g_stats = goalie_control(gol, teams)
    dur = duration(game, teams, roster, invalid, g_stats, outcome, clock_d, bool(raw["skaters"]))
    if duration_override is not None:
        dur = duration_override(game, dur, teams, roster, invalid, g_stats, outcome, clock_d)
    proofs = coverage_proof(teams, roster, invalid, gol, g_invalid, g_stats, clock, dur, outcome)
    old_side = {r["team_id"]: r for r in old["team_game_facts"]}
    old_players = {(r["team_id"],r["player_id"]): r for r in old["player_game_facts"]}
    old_elig = {r["team_id"]: r for r in old_eval["team"]}
    old_player_keys = {(r["team_id"],r["player_id"]): r for r in old_eval["players"]}
    old_groups = {(r["team_id"],r["observation_mode"]): r for r in old_eval["groups"]}
    pool = defaultdict(dict)
    for pool_entry in old_eval["pool"]:
        pool[pool_entry["team_id"]][pool_entry["player_id"]] = pool_entry["pool_sha256"]
    reg, extra = (tallies(outcome[k]) for k in ("reg","extra"))
    event_proven = event_scope(dur, outcome, teams, g_stats, old_side, reg, extra) if len(teams) == 2 else {}
    played_event_reg = {(r["team"],as_id(r["player"])) for r in outcome["reg"] if as_id(r["player"])}
    played_event_full = played_event_reg | {(r["team"],as_id(r["player"])) for r in outcome["extra"] if as_id(r["player"])}
    protocol_players, skater_rows, goalie_rows, member_errors = defaultdict(dict), [], [], []
    for team in teams:
        for player, entry in roster[team].items():
            row = entry["row"]
            attested = old_players.get((team,player),{})
            time = time_fact(entry,dur,(team,player) in played_event_reg, bool(raw["skaters"]),
                             (team,player) in played_event_full)
            if time["full"] is not None and (attested.get("toi_exact_mask") == 1
                    and nonnegative(attested.get("toi_reg_seconds")) and attested["toi_reg_seconds"] <= time["full"]):
                parent_exact = attested["toi_reg_seconds"]
            else:
                parent_exact = None
            allowed, count_issues = validate_protocol_counts(row,bool(raw["skaters"]))
            if (not entry["valid_role"] or time["reason"] == "FULL_TIME_CONTRADICTION"
                    or time["full"] == 0 and (row.get("sog") or row.get("goals"))):
                allowed = False
                count_issues.append("ROLE_OR_TIME_EVENT_CONFLICT")
            if row and count_issues and len(member_errors) < 10:
                member_errors.append((team,player, row.get("source"),row.get("row_no"),count_issues))
            if not raw["skaters"] and row:
                count_issues.append("NORMALIZED_FALLBACK_COMMON_FIELDS_ONLY")
            values = []
            for metric in METRICS:
                known_team = event_proven.get(team,{}).get("extra_" + metric)
                assigned = extra[team][metric,player] if outcome["reliable_extra"] else 0
                known_extra = assigned if known_team and explicit_author_is_known(extra[team],metric) else None
                bound = extra[team][metric] if known_team else None
                values.append(protocol_count(row.get(metric),dur,allowed,known_extra,bound,assigned))
            sog, goals = values
            if goals.lo is not None and sog.hi is not None and goals.lo > sog.hi:
                member_errors.append((team,player,row.get("source"),row.get("row_no"),["INFEASIBLE_JOINT_PROTOCOL_COUNTS"]))
                sog = goals = CountFact(None,None,"INFEASIBLE_JOINT_PROTOCOL_COUNTS")
            joint, sog, goals = pair(sog, goals, allowed)
            if time["reg"] is None and parent_exact is not None:
                time["reg"] = time["lower"] = time["upper"] = parent_exact
                if parent_exact > 0:
                    time["reg_play"] = 1
                time["reason"] = "ACCEPTED_REGULATION_SECONDS"
            aux = _aux(row,entry["by"],time,allowed,entry["balance"],bool(raw["skaters"]))
            skater = dict(team=team,player=player,position=row.get("position"),time=time,aux=aux,
                full_sog=row.get("sog") if allowed else None,full_goals=row.get("goals") if allowed else None,
                sog=sog,goals=goals,joint=joint,count_issues=count_issues)
            protocol_players[team][player] = skater
            skater_rows.append(skater)
        for player, entry in gol[team].items():
            time = time_fact(entry,dur,False,False)
            row = entry["row"]
            goalie_rows.append(dict(team=team,player=player,time=time,source=[row.get("source"),row.get("row_no")],
                  situation_time={k:v for k,v in entry["clock"].items() if k!="all"},balance=entry["balance"],
                  sog=row.get("sog"),goals=row.get("goals")))
    result_teams, results_players, allocated = {}, [], {}
    handled = defaultdict(dict)
    sides_both = len(teams) == 2 and all(proofs[t]["covered"] for t in teams)
    for team in teams:
        others = [other for other in teams if other != team]
        other = others[0] if others else None
        old_team = old_side.get(team,{})
        precise = old_elig.get(team,{})
        sk = protocol_players[team]
        candidates = set(pool[team])
        covered = proofs[team]["covered"]
        previous_player_values = {}
        event_values, proto_values = {metric_name:{} for metric_name in METRICS}, {metric_name:{} for metric_name in METRICS}
        old_event = {metric_name: point_from_old(old_team,metric_name) for metric_name in METRICS}
        event_team, proto_team, sk_team, event_residue, proto_residue = {}, {}, {}, {}, {}
        for player_id in sorted(candidates):
            skater_data = sk.get(player_id)
            prior_key = old_player_keys.get((team,player_id),{})
            prior_fact = old_players.get((team,player_id),{})
            old_key_counts = {metric_name: prior_key.get(metric_name) for metric_name in METRICS}
            previous_player_values[player_id] = old_key_counts
            absent = False
            if skater_data:
                full_play, reg_play = (skater_data["time"][k] for k in ("full_play","reg_play"))
                proof_source = "PROTOCOL_ICE_TIME"
                counts = dict((metric_name,skater_data[metric_name]) for metric_name in METRICS)
            else:
                across = protocol_players[other].get(player_id) if other else None
                cross_played = across is not None and across["time"]["full_play"] == 1 and player_id not in gol[team]
                full_play = absent_label(sides_both,player_id in roster[team] or player_id in gol[team],
                                         (team,player_id) in played_event_full,cross_played)
                reg_play = absent_label(sides_both,player_id in roster[team] or player_id in gol[team],
                                        (team,player_id) in played_event_reg,cross_played)
                absent = full_play == 0 and reg_play == 0
                proof_source = "RECONSTRUCTED_OTHER_TEAM" if cross_played else "RECONSTRUCTED_COMPLETE_ROSTER" if absent else "UNKNOWN"
                zero = CountFact(0,0,"RECONSTRUCTED_PROVEN_ABSENCE") if absent else ABSENT
                counts = dict.fromkeys(METRICS,zero)
            if reg_play is None and prior_key.get("played_label") is not None:
                reg_play = prior_key["played_label"]
                proof_source = "PARENT_PARTICIPATION"
            if (team,player_id) in played_event_reg and reg_play is None:
                reg_play = 1
                proof_source = "OBSERVED_REGULATION_EVENT"
            if (team,player_id) in played_event_full and full_play is None:
                full_play = 1
                if proof_source == "UNKNOWN":
                    proof_source = "OBSERVED_GAME_EVENT"
            for metric_name in METRICS:
                supported = event_proven.get(team,{}).get(metric_name,False)
                count = reg[team][metric_name,player_id]
                author_known = explicit_author_is_known(reg[team],metric_name)
                if supported and author_known and (count or observed_sog_zero(supported,author_known,count)==0):
                    event_values[metric_name][player_id] = (count,"PROVEN_EVENT_COUNT" if count else "PROVEN_EVENT_ZERO")
                elif old_key_counts[metric_name] is not None and not set(outcome["uncertain_periods"]) & {None,1,2,3}:
                    event_values[metric_name][player_id] = (old_key_counts[metric_name],"ACCEPTED_EVENT_COUNT")
                else:
                    event_values[metric_name][player_id] = (None,"EVENT_COVERAGE_OR_ATTRIBUTION_NOT_PROVEN")
                proto_values[metric_name][player_id] = counts[metric_name].exact
            event_s,event_g = (event_values[metric_name][player_id] for metric_name in METRICS)
            if event_s[0] is not None and event_g[0] is not None and event_g[0]>event_s[0]:
                for metric_name in METRICS:
                    if not event_values[metric_name][player_id][1].startswith("PROVEN_EVENT_"):
                        event_values[metric_name][player_id] = (None,"INCOMPATIBLE_EVENT_PAIR_SCOPE")
            results_players.append(dict(team=team,player=player_id,pool_hash=pool[team][player_id],old=old_key_counts,
                event={metric_name:event_values[metric_name][player_id] for metric_name in METRICS},proto={metric_name:counts[metric_name].packed() for metric_name in METRICS},
                previous_reg_participation=prior_key.get("played_label"), strict_reg_participation=(
                    prior_fact.get("participation_status") if prior_fact.get("participation_mask")==1 else None),
                full_play=full_play,reg_play=reg_play,play_source=proof_source,observation=int(bool(skater_data and skater_data["aux"]["source"][0])),
                old_toi=prior_key.get("toi_seconds"), toi=skater_data["time"] if skater_data else
                    dict(full=0,reg=0,lower=0,upper=0,reason=proof_source) if absent else None))
        for metric_name in METRICS:
            unsupported_conflict = bool(set(outcome["uncertain_periods"]) & {None,1,2,3})
            supported = event_proven.get(team,{}).get(metric_name,False)
            if supported:
                event_team[metric_name] = (reg[team][metric_name],"INDEPENDENT_FULL_GOALIE_CHANNEL_AND_REGULATION_EVENTS")
            elif (metric_name=="goals" and dur["completion"] and dur.get("after_reg_score") is not None
                  and event_proven.get(team,{}).get("extra_goals",False)):
                event_team[metric_name] = (dur["after_reg_score"][teams.index(team)],"VALIDATED_ENTERING_OVERTIME_SCORE")
            elif old_event[metric_name] is not None and not unsupported_conflict:
                event_team[metric_name] = (old_event[metric_name],"ACCEPTED_EVENT_COUNT")
            else:
                event_team[metric_name] = (None,"EVENT_SCOPE_NOT_PROVEN")
            eg = defaultdict(int)
            for (scope, pid), value in ((k,v) for k,v in reg[team].items() if isinstance(k,tuple) and k[0]==metric_name and k[1]!="empty"):
                if pid is None:
                    eg["UNKNOWN_AUTHOR"] += value
                elif pid in gol[team]:
                    eg["GOALIE_EVENTS"] += value
                elif pid in roster[team] and roster[team][pid]["valid_role"]:
                    if pid not in candidates:
                        eg["OTHER_SKATERS"] += value
                elif pid not in candidates:
                    eg["OTHER_UNCLASSIFIED"] += value
            event_residue[metric_name] = dict((key,eg[key]) for key in RESIDUALS) if supported and not eg["UNKNOWN_AUTHOR"] else None
            if covered and all(skater_record[metric_name].exact is not None for skater_record in sk.values()):
                sk_team[metric_name] = sum(skater_record[metric_name].exact for skater_record in sk.values())
            else:
                sk_team[metric_name] = None
            # Даже при известном счёте гол без указания игрока
            # не добавляем к сумме по протоколу
            opposing_goalie = g_stats.get(other,{})
            closed_net = (dur["kind"]=="REG60" and opposing_goalie.get("time_sum")==3600
                          and opposing_goalie.get("situations") and reg[team][metric_name,"empty"]==0
                          and opposing_goalie.get(metric_name) is not None and outcome["reliable_reg"])
            allowed_other = (bool(supported or closed_net) and explicit_author_is_known(reg[team],metric_name)
                             and eg["OTHER_UNCLASSIFIED"]==0)
            total = team_protocol_total(sk_team[metric_name],eg["GOALIE_EVENTS"],0,eg["UNKNOWN_AUTHOR"],allowed_other)
            scope_total = opposing_goalie[metric_name] if closed_net else event_team[metric_name][0]
            if total is not None and scope_total == total:
                proto_team[metric_name] = (total,"COMPLETE_SKATERS_AND_FULL_GOALIE_CHANNEL" if closed_net else
                                       "COMPLETE_SKATERS_PLUS_IDENTIFIED_NON_SKATER_EVENTS")
                proto_residue[metric_name] = dict(OTHER_SKATERS=sum(skater_data[metric_name].exact for player_id,skater_data in sk.items() if player_id not in candidates),
                                       GOALIE_EVENTS=eg["GOALIE_EVENTS"],UNKNOWN_AUTHOR=0,OTHER_UNCLASSIFIED=0)
            else:
                proto_team[metric_name] = (None,"INDEPENDENT_ALL_AUTHOR_RESIDUAL_NOT_ESTABLISHED")
                proto_residue[metric_name] = None
            known_count = sum(v for v,_ in event_values[metric_name].values() if v is not None)
            if event_team[metric_name][0] is not None and known_count > event_team[metric_name][0]:
                event_team[metric_name] = (None,"SAVED_TOTAL_AND_INDIVIDUAL_COUNTS_CONFLICT")
                event_residue[metric_name] = None
        if (event_team["sog"][0] is not None and event_team["goals"][0] is not None
                and event_team["goals"][0] > event_team["sog"][0]):
            event_team = dict.fromkeys(METRICS,(None,"INFEASIBLE_EVENT_PAIR"))
            event_residue = dict.fromkeys(METRICS)
        old_names = {player_id:r["sog"] for player_id,r in previous_player_values.items() if r["sog"] is not None}
        parent_nodes = old_groups.get((team,"FULL_ALLOCATION"),{})
        parent_full = ({k.split(":",1)[1]: v for k,v in parent_nodes.get("groups", []) if k.startswith("residual:")}
                       if parent_nodes.get("available") else None)
        parent_projection = projection(precise.get("exact_team_sog") if precise.get("coarse") else None,
                                  old_names,candidates,parent_full,"OUTCOME_DEPENDENT_MISSINGNESS",frozen)
        old_projection = parent_projection | dict(informative=int(precise.get("coarse_informative") or 0),
            full_informative=int(parent_projection["full"] is not None and bool(old_names)))
        for version,counter,source,residue,mechanism in (
            ("EVENT_REVIEWED",event_team["sog"][0],{player_id:v[0] for player_id,v in event_values["sog"].items() if v[0] is not None},
             event_residue["sog"],"OUTCOME_DEPENDENT_MISSINGNESS"),
            ("PROTOCOL_RECOVERED",proto_team["sog"][0],{player_id:v for player_id,v in proto_values["sog"].items() if v is not None},
             proto_residue["sog"],"COMPLETE_PROTOCOL" if covered else "UNKNOWN_MECHANISM"),
        ):
            if residue is not None and counter is not None and candidates==source.keys() and sum(source.values())+sum(residue.values())!=counter:
                residue = None
            entry = projection(counter,source,candidates,residue,mechanism,frozen)
            handled[team][version] = entry
        handled[team]["PARENT_ORIGINAL"] = old_projection
        handled[team]["PARENT_CORRECTED"] = parent_projection
        for version in MODES:
            handled[team][version]["pool_hash"] = precise.get("pool_sha256")
        time_rows = [entry["time"] for entry in sk.values() if entry["position"] in ROLES]
        times = [t["full"] for t in time_rows if t["full"] is not None]
        reg_times = [t["reg"] for t in time_rows if t["reg"] is not None]
        intervals = [t for t in time_rows if t["lower"] is not None]
        budget = dict(observed_full=sum(times) if times else None,observed_reg=sum(reg_times) if reg_times else None,
            protocol_full=sum(times) if covered and times and len(times)==len(sk) else None,
            protocol_reg=sum(reg_times) if covered and reg_times and len(reg_times)==len(sk) else None,
            exact_reg=old_team.get("team_toi_reg_seconds") if old_team.get("budget_mask")==1 else None,
            lower_reg=sum(v["lower"] for v in intervals) if intervals else None,
            upper_reg=sum(v["upper"] for v in intervals) if covered and intervals and len(intervals)==len(sk) else None,
            known_full=len(times), known_reg=len(reg_times), known_intervals=len(intervals),
            expected_protocol_players=len(sk), role_seconds={role:sum(entry["time"]["full"] or 0 for entry in sk.values() if entry["position"]==role)
                                                             for role in sorted(ROLES)},
            situation_seconds={s:clock[team][s]["skater_integral"] for s in SITUATIONS if clock[team][s]["available"]>0})
        result_teams[team] = dict(event=event_team,proto=proto_team,skater=sk_team,old=old_event,
                                  observed_counts=dict(reg_event={metric_name:reg[team][metric_name] for metric_name in METRICS},
                                      full_skater={metric_name:sum(entry["full_"+metric_name] for entry in sk.values())
                                           if sk and all(entry["full_"+metric_name] is not None for entry in sk.values()) else None for metric_name in METRICS}),
                                  budget=budget, goalie=g_stats[team], roster=proofs[team],
                                  event_coverage=event_proven.get(team,{}))
    for mode in MODES:
        by = [handled[t][mode] for t in teams]
        both = len(by)==2
        allocated[mode] = dict(coarse=int(both and all(entry["coarse"] is not None for entry in by)),
                full=int(both and all(entry["full"] is not None for entry in by)),
                informative=int(both and all(entry["informative"] for entry in by)),
                full_informative=int(both and all(entry.get("full_informative") for entry in by)),
                positive_volume=sum(entry.get("total") is not None and entry["total"]>0 for entry in by))
    lined, bad_lines = _line_history(raw["lines"],roster)
    return dict(duration=dur,clock=clock,scoring=outcome,skater_rows=skater_rows,goalie_rows=goalie_rows,lines=lined,
                line_audit=bad_lines, player_keys=results_players, sides=result_teams, allocated=allocated,
                projections=handled,protocol_audit={"skaters":sk_audit,"goalies":g_audit,
                    "examples":sk_ex+g_ex+member_errors[:10]}, crosswalk=compare_protocol(raw["skaters"],normalized_sk)
                    if raw["skaters"] else {"counts":{},"examples":[]})
