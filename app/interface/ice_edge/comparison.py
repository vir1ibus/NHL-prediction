from dataclasses import dataclass, field

from ice_engine.sources.moneypuck import SyncError
from services.activity import observation

from .source import observed_match
from .source import SCOPE, SourceError

SIDES = ("HOME", "AWAY")
TEAM_TARGETS = {"goals": "TEAM_GOALS", "shots": "TEAM_SOG"}
PLAYER_TARGETS = {"goals": "PLAYER_GOALS", "shots": "PLAYER_SOG", "time": "PLAYER_POSITIVE_REG_SECONDS"}
ABSENT = "—"


@dataclass
class MatchFacts:
    finished: bool = False
    teams: dict = field(default_factory=dict)
    players: dict = field(default_factory=dict)
    complete_authors: bool = False
    source_label: str = ""
    issues: list = field(default_factory=list)
    athletes: dict = field(default_factory=dict)
    complete_counts: set = field(default_factory=set)
    team_status: str = "NOT_LOADED"
    player_status: str = "NOT_LOADED"
    player_fields: dict = field(default_factory=dict)

    fact_version: str | None = None
    freshness: str = ""
    reasons: dict = field(default_factory=dict)
    goalies: dict = field(default_factory=dict)

    def reason(self, metric):
        code = self.reasons.get(metric)
        if code=="CONFLICT":
            return "Показатели источников расходятся."
        if code=="NO_INDEPENDENT_TOTAL":
            return "Нет подтверждённого командного итога."
        if metric=="time":
            return "Нет точного времени за три периода."
        return "Нет данных за три периода."

    def player_value(self, metric, identity):
        return observation(self,identity,metric,"0")["metric_value"]

    def appeared(self):
        if not self.finished:
            return set()
        keys=set(self.athletes).union(*self.players.values())
        return {k for k in keys if k[0] in SIDES and type(k[1]) is int and k[1]>0
                and observation(self,k,"shots","0")["appearance"]=="PLAYED"}

    def outcome(self):
        goals = self.teams.get("goals", {})
        if not self.finished or not all(side in goals for side in SIDES):
            return None
        h, a = (goals[side] for side in SIDES)
        return "home_win" if h > a else "away_win" if h < a else "draw"


def _values(facts, target):
    group = facts.get(target) or {}
    return (group.get("values") or ()) if group.get("status") == "OK" else ()


def _valid_count(value):
    return type(value) is int and value >= 0


def regulation_facts(game, archive=None):
    archive = archive or {}
    facts = MatchFacts(finished=archive.get("completion") in {"REG60", "OT", "SO"})
    groups = (archive.get("facts") or {}) if archive.get("stat_scope") == SCOPE else {}
    for metric, target in TEAM_TARGETS.items():
        facts.teams[metric] = {r["side"]: r["value"] for r in _values(groups, target)
                               if r.get("side") in SIDES and r.get("coordinate") == "TEAM" and _valid_count(r.get("value"))}
    for metric, target in PLAYER_TARGETS.items():
        facts.players[metric] = {(r["side"], r["coordinate"]): r["value"] for r in _values(groups, target)
                                 if r.get("side") in SIDES and type(r.get("coordinate")) is int
                                 and _valid_count(r.get("value")) and (metric != "time" or r["value"] > 0)}
    for row in _values(groups, "PLAYER_REG_SECONDS"):
        if (row.get("side") in SIDES and type(row.get("coordinate")) is int
                and _valid_count(row.get("value")) and row["value"] <= 3600):
            facts.players["time"].setdefault((row["side"], row["coordinate"]), row["value"])

    return facts


def fill_local_facts(facts, game, row):
    if not (row and row.get("identity") == {key: game[key] for key in ("game_id", "date", "season", "home", "away")}
            and row.get("stat_scope") == SCOPE and row.get("known_fact_used_for_forecast") is False):
        return
    version = row.get("fact_version")
    players = row["players"]
    goalies = row.get("goalies", ())
    partial = False
    if version:
        players = [p for p in players if p.get("fact_version", version) == version]
        goalies = [p for p in goalies if p.get("fact_version", version) == version]
        partial = len(players) != len(row["players"]) or len(goalies) != len(row.get("goalies", ()))
        if partial:
            facts.issues.append("Часть личной статистики ещё обновляется.")
    facts.finished = row.get("team_status")!="NOT_FINISHED"
    facts.teams = {metric:dict(zip(SIDES,row["teams"].get(metric,()))) for metric in TEAM_TARGETS}
    facts.players = {}
    facts.athletes = {}
    facts.complete_authors = False
    facts.complete_counts = set()
    facts.fact_version = row.get("fact_version")
    facts.freshness = row.get("freshness","")
    facts.reasons = row.get("reasons",{})
    facts.goalies = {(r["side"],r["player_id"]):r for r in goalies}
    facts.team_status = row["team_status"]
    facts.player_status = "PARTIAL" if partial else row["player_status"]
    facts.player_fields = row.get("player_fields", {})
    if not partial:
        facts.complete_counts.update(row["complete_counts"])
    for player in players:
        side, player_id = player["side"], player["player_id"]
        if side not in SIDES or type(player_id) is not int or player_id <= 0:
            continue
        prior=facts.athletes.get((side,player_id),{})
        if any(prior[k]!=player[k] for k in prior.keys() & player.keys()):
            player=player | {"conflict":True}
        other=("HOME" if side=="AWAY" else "AWAY",player_id)
        if other in facts.athletes:
            facts.athletes[other]=facts.athletes[other] | {"duplicate_team":True}
            player=player | {"duplicate_team":True}
        facts.athletes[side, player_id] = prior | player
        for metric in PLAYER_TARGETS:
            value = player.get(metric)
            if _valid_count(value) and (metric != "time" or value <= 3600):
                facts.players.setdefault(metric, {})[side,player_id] = value


def fill_from_synced(facts, game, row, *, unique_fixture=False):
    if not row:
        return
    if not unique_fixture and any(row.get(k) != game[k] for k in ("game_id", "season", "date", "home", "away")):
        return
    added = False
    for metric in TEAM_TARGETS:
        pair = row.get(metric)
        if not isinstance(pair, (list, tuple)) or len(pair) != 2 or not all(map(_valid_count, pair)):
            continue
        archived = facts.teams[metric]

        if any(side in archived and archived[side] != value for side, value in zip(SIDES, pair)):
            continue
        if len(archived) < 2:
            archived.update(zip(SIDES, pair))
            added = True
    if added:
        facts.finished = True
        facts.source_label = "Командная статистика дополнена опубликованными результатами за три периода."


def load_match_facts(source, game, path):
    issues = []
    try:
        archive = source.get(path + "/observations")["data"]
    except SourceError:
        archive = None
        issues.append("Не удалось загрузить результаты из архива.")

    result = regulation_facts(game, archive)
    if source.mode == "live" and any(len(v) < 2 for v in result.teams.values()):
        try:
            matched = observed_match(game, "archive")
            if matched.row is not None:
                fill_from_synced(result, game, matched.row, unique_fixture=True)
        except (SyncError, OSError, ValueError, KeyError):
            issues.append("Дополнительные результаты сейчас недоступны.")
    result.issues = issues
    return result


def regulation_score(game, facts):
    if facts.outcome() is None:
        return "Счёт за 60 минут не подтверждён"
    goals = facts.teams["goals"]
    return f"{game['home']} {goals['HOME']}:{goals['AWAY']} {game['away']} за 60 минут"
