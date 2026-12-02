from collections import Counter, defaultdict
from dataclasses import dataclass
from .events import as_id

SITUATIONS = ("all", "5on5", "5on4", "4on5", "other")
ROLES = {"C", "L", "R", "LW", "RW", "D", "F"}
STRENGTH = {"5on5": 5, "5on4": 5, "4on5": 4}
OPPOSITE_STRENGTH = {"5on5": "5on5", "5on4": "4on5", "4on5": "5on4"}


def nonnegative(value):
    return type(value) is int and value >= 0


def span(values):
    if not values:
        return None
    return [min(values), max(values)]


def protocol_index(rows, teams, day, family):
    """Блокируем конфликт ключа, даже если одна из строк удобна для суммы."""
    index = defaultdict(dict)
    invalid = defaultdict(set)
    audits = Counter()
    examples = []
    for row in rows:
        team, member, situation = row["team"], row["player"], row["situation"]
        if (team not in teams or as_id(member) is None or situation not in SITUATIONS
                or row.get("opponent") not in (None, next((t for t in teams if t != team), None))
                or row.get("day") not in (None, day)):
            audits["INVALID_PROTOCOL_KEY_OR_SCOPE"] += 1
            if team in teams:
                invalid[team].add((member, situation))
            if len(examples) < 12:
                examples.append((row.get("source"), row.get("row_no"), "INVALID_PROTOCOL_KEY_OR_SCOPE"))
            continue
        key = member, situation
        if key in index[team]:
            original = index[team][key]
            excluded = {"source", "row_no"}
            same = all(original.get(k) == v for k, v in row.items() if k not in excluded)
            audits["EQUIVALENT_PROTOCOL_COPY" if same else "CONFLICTING_PROTOCOL_KEY"] += 1
            if not same:
                invalid[team].add(key)
            if len(examples) < 12:
                examples.append((row.get("source"), row.get("row_no"), "EQUIVALENT_COPY" if same else "CONFLICT"))
            continue
        index[team][key] = row
    if len(teams) == 2:
        left = {player_id for player_id, _ in index[teams[0]]}
        right = {player_id for player_id, _ in index[teams[1]]}
        for member in left & right:
            audits["PLAYER_ON_BOTH_SIDES"] += 1
            for team in teams:
                invalid[team].update(key for key in index[team] if key[0] == member)
    parsed = {}
    for team in teams:
        ids = sorted({player_id for player_id, _ in index[team]})
        parsed[team] = {}
        for player_id in ids:
            by_situation = {s: index[team][player_id,s] for s in SITUATIONS if (player_id,s) in index[team] and (player_id,s) not in invalid[team]}
            all_row = by_situation.get("all", {})
            valid_role = all_row.get("position") in (ROLES if family == "skaters" else {"G"})
            clocks = {s: r["toi"] for s, r in by_situation.items() if nonnegative(r.get("toi"))}
            diff = clocks["all"] - sum(clocks[s] for s in SITUATIONS[1:]) if len(clocks) == len(SITUATIONS) else None
            if diff is None:
                audits["BALANCE_MISSING_SITUATION"] += 1
            elif diff:
                audits["BALANCE_CONFLICT"] += 1
            else:
                audits["BALANCE_EXACT"] += 1
            if not valid_role:
                audits["ROLE_UNPROVEN"] += 1
            parsed[team][player_id] = dict(by=by_situation, row=all_row, valid_role=valid_role, clock=clocks, balance=diff)
    return parsed, invalid, dict(audits), examples


def validate_protocol_counts(row, auxiliary_required):
    offending = []
    ns, ng = row.get("sog"), row.get("goals")
    if not nonnegative(ns) or not nonnegative(ng) or ng > ns:
        return False, ["BAD_GOALS_OR_SOG"]
    rules = (("sog","goals","saved"), ("unblocked","sog","miss"),
             ("attempts","unblocked","blocked"), ("saved_unblocked","saved","miss"))
    for total, a, b in rules:
        values = [row.get(k) for k in (total, a, b)]
        if all(nonnegative(n) for n in values):
            if values[0] != values[1] + values[2]:
                offending.append(total)
        elif auxiliary_required or any(v is not None and not nonnegative(v) for v in values):
            offending.append(total + "_MISSING_OR_INVALID")
    return not offending, offending


def bench_clock(roster, teams):
    stats = {}
    for team in teams:
        stats[team] = {}
        rows = roster[team]
        for sit in SITUATIONS:
            clock = Counter()
            total, covered = 0, 0
            exceptions = []
            penalty_high = short = 0
            for player, entry in rows.items():
                r = entry["by"].get(sit, {})
                t, b = r.get("toi"), r.get("bench")
                if nonnegative(t):
                    total += t
                if not (nonnegative(t) and nonnegative(b)):
                    if len(exceptions) < 5:
                        exceptions.append((player, r.get("source"), r.get("row_no"), t, b))
                    continue
                covered += 1
                clock[t+b] += 1
                penalty_high += int((r.get("pim") or 0) >= 10)
                short += int(0 < t <= 120)
            unanimous = next(iter(clock)) if len(clock) == 1 and covered == len(rows) and covered else None
            multiplier = STRENGTH.get(sit)
            identity = (None if multiplier is None or unanimous is None else total == multiplier * unanimous)
            if len(clock) > 1:
                refs = {}
                for player, entry in rows.items():
                    r = entry["by"].get(sit,{})
                    t,b = r.get("toi"),r.get("bench")
                    if nonnegative(t) and nonnegative(b) and t+b not in refs and len(refs)<8:
                        refs[t+b] = (player,r.get("source"),r.get("row_no"),t,b)
                exceptions.extend(refs.values())
            stats[team][sit] = dict(expected=len(rows), available=covered, distinct=len(clock),
                seconds=unanimous, bounds=span(clock), modal=clock.most_common(1)[0] if clock else None,
                skater_integral=total, multiplier=multiplier, integral_exact=identity,
                high_penalty_rows=penalty_high, short_rows=short, examples=exceptions)
    ds = [stats[t]["all"]["seconds"] for t in teams]
    d = ds[0] if len(ds) == 2 and ds[0] == ds[1] and ds[0] is not None else None
    return d, stats


def goalie_control(goalies, teams):
    result = {}
    for team in teams:
        rows = [r for r in goalies[team].values() if r["row"].get("position") == "G"]
        times = [r["row"]["toi"] for r in rows if nonnegative(r["row"].get("toi"))]
        populated = bool(rows) and len(rows) == len(goalies[team]) == len(times) and sum(times) > 0
        result[team] = dict(n=len(rows), times=times, time_sum=sum(times) if times else None,
            situation_balanced=sum(r["balance"] == 0 for r in rows), time_covered=populated)
        if populated and all(r["balance"] == 0 for r in rows):
            result[team]["situations"] = {s:sum(r["clock"][s] for r in rows) for s in SITUATIONS[1:]}
        else:
            result[team]["situations"] = {}
        for metric in ("sog", "goals"):
            nums = [r["row"].get(metric) for r in rows]
            result[team][metric] = (sum(nums) if populated and all(nonnegative(n) for n in nums)
                                     and all(nonnegative(r["row"].get("sog")) and r["row"]["goals"] <= r["row"]["sog"]
                                             for r in rows if nonnegative(r["row"].get("goals"))) else None)
    return result


def period_four(events):
    chain = events["extra_score"]
    last = chain["goals"]
    first = chain["first"]
    if (events["reliable_extra"] and first is not None and first[0] == first[1] and not chain["gaps"]
            and len(last) == 1 and last[0] is events["extra"][-1]
            and 3600 <= last[0]["clock"] <= 3900 and 5 not in events["seen"]):
        return last[0]["clock"], first
    return None, first


def duration(game, teams, rosters, invalid, goalies, events, bench_d, raw_player):
    kind, day = game["game_type"], game["game_date"]
    old = game["duration_class"]
    old_done = game["completion_status"] in ("FINAL_ATTESTED", "RECONSTRUCTED_SUPPORTED")
    if kind != 2 or len(teams) != 2 or not day or game["calendar_status"] in {"CONFLICT","UNASSIGNED","FUTURE","UNFINISHED"}:
        return dict(kind="UNKNOWN", d=None, d_max=None, completion=False, quality="UNKNOWN", reason="OUTSIDE_VALID_REGULAR_CALENDAR")
    goals = []
    for team in teams:
        roster = rosters[team]
        ok = bool(roster) and not invalid[team] and all(entry["valid_role"] and entry["row"]
            and nonnegative(entry["row"].get("toi")) and validate_protocol_counts(
                entry["row"], raw_player)[0] for entry in roster.values())
        goals.append(sum(r["row"]["goals"] for r in roster.values()) if ok else None)
    finish, entering_extra = period_four(events)
    flags_after_reg = any(p is not None and p > 3 for p in events["seen"])
    empty = sum(r["empty"] == 1 for r in events["reg"] + events["extra"])
    goalie_clock_ok = bench_d is not None and all(g["time_covered"] and g["time_sum"] <= bench_d for g in goalies.values())
    event_final = events["reg_score"]["end"]
    decisive = (all(g is not None for g in goals) and goals[0] != goals[1]) or (
        event_final is not None and event_final[0] != event_final[1] and events["reliable_reg"]
        and not events["reg_score"]["gaps"])
    if raw_player and bench_d == 3600 and not flags_after_reg and goalie_clock_ok and decisive:
        return dict(kind="REG60", d=3600, d_max=0, completion=True, quality="RECONSTRUCTED_PROTOCOL",
                    reason="UNANIMOUS_SKATER_CLOCKS_DECISIVE_FULL_SCOPE", goalie_short=any(g["time_sum"] < 3600 for g in goalies.values()),
                    empty_net_events=empty)
    if finish is not None and bench_d == finish and goalie_clock_ok:
        return dict(kind="OT", d=finish, d_max=finish-3600, completion=True, quality="RECONSTRUCTED_PROTOCOL",
                    reason="UNANIMOUS_SKATER_CLOCKS_TERMINAL_OT_GOAL", after_reg_score=entering_extra, empty_net_events=empty)
    so_play = (bench_d == 3900 and goalie_clock_ok and bool(events["so"]) and events["reliable_extra"]
               and not events["extra_score"]["gaps"] and not events["extra_score"]["goals"]
               and entering_extra is not None and entering_extra[0] == entering_extra[1]
               and goals == list(entering_extra))
    if so_play:
        return dict(kind="SO", d=3900, d_max=300, completion=True, quality="RECONSTRUCTED_PROTOCOL",
                    reason="TIED_PLAY_3900_AND_OBSERVED_SHOOTOUT", after_reg_score=entering_extra, empty_net_events=empty)
    if old_done and old in {"REG60","OT","SO"}:
        if (old == "REG60" and flags_after_reg or bench_d is not None
                and ((old == "REG60" and bench_d != 3600) or (old != "REG60" and bench_d <= 3600))):
            return dict(kind="UNKNOWN", d=None, d_max=None, completion=True, quality="CONFLICT",
                        reason="CLOCK_OR_PERIOD_CONTRADICTS_PRIOR_DURATION")
        d = 3600 if old == "REG60" else finish if old == "OT" else 3900
        return dict(kind=old, d=d, d_max=(d-3600 if d is not None else 300), completion=True,
            quality="CONFIRMED" if game["completion_status"] == "FINAL_ATTESTED" else "PARENT_RECONSTRUCTED",
            reason="ACCEPTED_DURATION_WITH_RAW_CROSSCHECK", after_reg_score=entering_extra, empty_net_events=empty)
    complete_unknown = bool(raw_player and goalie_clock_ok and 3600 <= bench_d <= 3900 and
        all(g is not None for g in goals) and (
            goals[0] != goals[1] or (event_final is not None and bool(events["so"]))))
    return dict(kind="UNKNOWN", d=None, d_max=None, completion=old_done or complete_unknown,
                quality="OBSERVED_ONLY" if old_done or complete_unknown else "UNKNOWN",
                reason="COMPLETED_BUT_DURATION_NOT_PROVEN" if old_done or complete_unknown else "INSUFFICIENT_DURATION_EVIDENCE")


def strength_coverage(side, own_keeper, away_keeper, duration_seconds):
    """Время в разных составах сверяем в секундах
    по отдельному протоколу вратарей."""
    time = own_keeper["situations"]
    opponent = away_keeper["situations"]
    if not time or not opponent:
        return False, None
    if any(time[a] != opponent[b] for a, b in OPPOSITE_STRENGTH.items()):
        return False, None
    if any(side[s]["skater_integral"] != STRENGTH[s]*time[s] for s in STRENGTH):
        return False, None
    d_other = duration_seconds - sum(time[s] for s in STRENGTH)
    compatible = (0 <= time["other"] <= d_other and 0 <= opponent["other"] <= d_other
                  and 0 <= side["other"]["skater_integral"] <= 6*d_other)
    return compatible, (d_other if compatible else None)


def coverage_proof(teams, roster, invalid, goalie_idx, goalie_invalid, goalies, clock, duration_, events):
    """Допуск полноты только при совпадении протокола, часов и состава."""
    proof = {}
    d = duration_["d"]
    reg_rows = events["reg"]
    for i, team in enumerate(teams):
        other = teams[1-i] if len(teams) == 2 else None
        r, g = roster[team], goalie_idx[team]
        all_str = clock[team]["all"]
        counter_clock, residual_time = strength_coverage(clock[team],goalies[team],goalies[other],d) if d and other else (False,None)
        bench_supported = (d is not None and all(clock[team][s]["integral_exact"] is True for s in STRENGTH)
                           and all(clock[team][s]["seconds"] is not None for s in SITUATIONS)
                           and sum(clock[team][s]["seconds"] for s in SITUATIONS[1:]) == d
                           and other is not None and all(clock[team][a]["seconds"] == clock[other][b]["seconds"]
                               for a,b in OPPOSITE_STRENGTH.items()))
        clock_coverage = (d is not None and all_str["seconds"] == d and (counter_clock or bench_supported))
        known_authors = {as_id(row["player"]) for row in reg_rows + events["extra"] if row["team"] == team} - {None}
        proper_members = set(r) | set(g)
        valid_roster = (bool(r and g) and not invalid[team] and not goalie_invalid[team] and not set(r) & set(g)
                        and all(entry["valid_role"] and entry["balance"] == 0 and entry["row"] and
                                0 <= entry["row"]["toi"] <= (d or 0) for entry in r.values())
                        and all_str["skater_integral"] >= 3*(d or 1) and all_str["skater_integral"] <= 6*(d or 0))
        covered = (clock_coverage and valid_roster and
                   known_authors <= proper_members and all(by["valid_role"] for by in g.values()))
        proof[team] = dict(covered=bool(covered), clock=clock_coverage, cross_strength=bool(counter_clock or bench_supported),
                          strength_clock_source=("GOALIE_SITUATIONS_AND_SKATER_INTEGRALS" if counter_clock else
                                                 "UNANIMOUS_SITUATION_CLOCKS" if bench_supported else "UNPROVEN"),
                          other_upper_duration=residual_time,
                          roster_integral_and_roles=valid_roster, unmatched_authors=sorted(known_authors-proper_members),
                          n_skaters=len(r), n_goalies=len(g), all_clock_agreement=all_str["seconds"])
    return proof


def time_fact(record, dur, has_reg_evidence, full_rule, contradiction=False):
    full = record["clock"].get("all")
    if not record["valid_role"] or full is None:
        return dict(full=None, reg=None, lower=None, upper=None, normalized=None, full_play=None, reg_play=None,
                    reason="MISSING_OR_CONFLICTING_FULL_ROW")
    if ((dur["d"] is not None and full > dur["d"]) or full > 3900
            or full == 0 and (has_reg_evidence or contradiction)):
        return dict(full=None, reg=None, lower=None, upper=None, normalized=None, full_play=None, reg_play=None,
                    reason="FULL_TIME_CONTRADICTION")
    low = high = exact = None
    if dur["d_max"] is not None and dur["completion"]:
        low, high = max(0, full-dur["d_max"]), min(full,3600)
        if low == high:
            exact = low
    if full == 0 and full_rule and dur["completion"]:
        low = high = exact = 0
    did_play = 1 if full > 0 else 0 if full_rule and dur["completion"] else None
    reg_play = 1 if has_reg_evidence or low is not None and low > 0 else 0 if exact == 0 else None
    return dict(full=full, reg=exact, lower=low, upper=high, full_play=did_play, reg_play=reg_play,
                normalized=3600*full/dur["d"] if dur["d"] and dur["completion"] else None,
                reason="PROVED_REGULATION_SECONDS" if exact is not None else "INTERVAL" if low is not None else "FULL_GAME_ONLY")


@dataclass(frozen=True)
class CountFact:
    lo: int | None
    hi: int | None
    rule: str

    @property
    def exact(self):
        return self.lo if self.lo == self.hi else None

    def packed(self):
        return [self.exact, self.lo, self.hi, self.rule]


def protocol_count(full, dur, valid, extra_known=None, extra_team=None, assigned_extra=0):
    if not valid or not nonnegative(full) or not dur["completion"]:
        return CountFact(None, None, "FULL_PROTOCOL_COUNT_NOT_PROVEN")
    if dur["kind"] == "REG60":
        return CountFact(full, full, "DIRECT_REG60_PROTOCOL")
    if full == 0:
        if assigned_extra:
            return CountFact(None, None, "FULL_AND_EXTRA_CONFLICT")
        return CountFact(0, 0, "FULL_ZERO_NONNEGATIVE_COMPONENTS")
    if extra_known is not None:
        if not (0 <= extra_known <= full):
            return CountFact(None, None, "FULL_AND_EXTRA_CONFLICT")
        return CountFact(full-extra_known, full-extra_known, "PROVEN_EXTRA_SUBTRACTION")
    if assigned_extra > full:
        return CountFact(None, None, "FULL_AND_EXTRA_CONFLICT")
    lo = max(0, full-extra_team) if extra_team is not None else 0
    hi = full-assigned_extra
    if lo > hi:
        return CountFact(None, None, "INFEASIBLE_EXTRA_INTERVAL")
    return CountFact(lo, hi, "REGULATION_BOUNDS" if lo != hi else "COLLAPSED_COUNTER_BOUNDS")


def pair(s, g, compatible):
    """При пустом пересечении исключаем пару.
    Подтверждённое значение сохраняем целиком."""
    if not compatible or (g.lo is not None and s.hi is not None and g.lo > s.hi):
        return False, s, g
    if s.exact == 0 and g.exact is None and g.rule not in {"FULL_AND_EXTRA_CONFLICT","INFEASIBLE_EXTRA_INTERVAL"}:
        g = CountFact(0, 0, "GOALS_SUBSET_OF_PROVEN_ZERO_SOG")
    return s.exact is not None and g.exact is not None, s, g


def absent_label(covered, candidate_present, contrary_event, other_team_positive):
    if contrary_event or candidate_present:
        return None
    return 0 if covered or other_team_positive else None


def team_protocol_total(skater_sum, goalie_events, other_unclassified, unknown_author, same_scope):
    if (not same_scope or unknown_author or not nonnegative(skater_sum)
            or not nonnegative(goalie_events) or not nonnegative(other_unclassified)):
        return None
    return skater_sum + goalie_events + other_unclassified
