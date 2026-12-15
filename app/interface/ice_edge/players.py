import logging
from bisect import bisect_left
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path

import streamlit as st

from services import activity, players
from services.players import names

from . import charts
from .calendar import local_zone
from .calendar import history_date
from .distribution import activity_labels, comparison_events, plot_data, plot_library
from .project import PROJECT
from .source import CENTRE, SourceError

METRICS = ("shots", "goals", "time")
GOALIE_METRICS = ("saves", "against", "shots", "time")
GOALIE_CONDITIONS = ("if_start", "if_relief")
RESIDUAL_GOALIES = {"OTHER_GOALIE": "Другой стартовый вратарь", "OTHER_RELIEF": "Другой вратарь на замену"}
ROLES = {"G": "Вратарь", "GOALIE": "Вратарь", "F": "Нападающий", "D": "Защитник", "C": "Центрфорвард", "L": "Левый нападающий",
         "R": "Правый нападающий", "LW": "Левый нападающий", "RW": "Правый нападающий"}


def names_for(rows, clubs, source):
    people = []
    for row in rows:
        player_id, side, role = row.get("player_id"), row.get("side"), row.get("role")
        goalie = role in ("G", "GOALIE")
        goalie_forecast = goalie and "start" in row
        candidate = goalie and row.get("candidate") is True and not goalie_forecast
        fact_only = bool(row.get("fact_only"))
        if side not in clubs or (not goalie_forecast and (
                type(player_id) is not int or (goalie and not fact_only and not candidate) or row.get("residual_category"))):
            continue
        player_id = player_id or 0
        latin = source.name(player_id) if player_id > 0 else RESIDUAL_GOALIES.get(row.get("residual_category"), row.get("name"))
        if latin == f"Player ID {player_id}":
            latin = row.get("name")
        aliases = row.get("aliases") or ()
        aliases = (aliases,) if isinstance(aliases, str) else aliases
        person = names(player_id, latin, row.get("name"), *aliases) | {
            "id": player_id, "key": f"{side}:{player_id}", "side": side, "club": clubs[side],
            "played": player_id > 0 and row.get("played") is True, "fact_only": fact_only,
            "role": ROLES.get(role, "Позиция не указана")}
        if person["name"].startswith("Player ID "):
            person.update(name="Игрок", latin="Игрок")
        if candidate:
            people.append(person | dict(group="G",candidate=True,chance=None,display="",played=False))
            continue
        if goalie:
            fact = row.get("keeper_fact") or {}
            lines = []
            if fact.get("played") == 1:
                lines.append({1:"Стартовал", 0:"Вышел на замену"}.get(fact.get("start"),"Играл · роль неизвестна"))
                for key, label in [("time","Время"), ("saves","Сейвы"), ("against","Пропущено"), ("shots","Броски по воротам")]:
                    value = fact.get(key)
                    if type(value) is int:
                        lines.append(label + " " + (charts.clock(value) if key=="time" else str(value)))
            elif fact.get("played") == 0:
                lines.append("Не выходил за 60 минут")
            person["keeper"] = " · ".join(lines)
            if player_id <= 0:
                person.update(name=latin, latin=latin)
        if goalie_forecast:
            seconds = row["mean_seconds_if_played"]
            chance = row["participation"]["probability"]
            anonymous_relief = row.get("residual_category") == "OTHER_RELIEF"
            people.append(person | {"group": "G", "chance": row["start"], "anonymous_relief": anonymous_relief,
                "display": charts.percent(row["relief"] if anonymous_relief else row["start"]),
                "start": charts.percent(row["start"]),
                "play": charts.percent(chance), "relief": charts.percent(row["relief"]),
                "duration": charts.clock(round(seconds)) if seconds is not None else "—",
                "clean": charts.percent(row["clean_if_played"]) if chance else "—",
                "played_clean": charts.percent(row["played_and_clean"]),
                "save_rate": charts.percent(row["save_fraction_if_faced"]) if row["save_fraction_if_faced"] is not None else "—"})
            continue
        probability = (row.get("participation") or {}).get("probability")
        group = "G" if goalie else "D" if role == "D" else "F" if role in ROLES else "unknown"
        people.append(person | {"group": group, "chance": probability,
            "display": "Факт" if fact_only else charts.percent(probability) if probability is not None else "—"})
    return sorted(people, key=lambda row: (row["chance"] is None, -(row["chance"] or 0), row["name"], row["id"]))


@st.cache_resource(show_spinner=False)
def player_component():
    script = plot_library() + "\n" + Path(__file__).with_name("player_five.mjs").read_text("utf-8") + "\n" + Path(__file__).with_suffix(".mjs").read_text("utf-8")
    return st.components.v2.component("ice_players", js=script)


def summary_stats(law):
    p = law["probabilities"]
    low = law["displayed_support"][0]
    return dict(event=1 - p[0] if low == 0 else 1.,
                median=low + bisect_left(list(accumulate(p)), .5),
                mean=sum((low+i)*x for i,x in enumerate(p)), mode=(activity.peak(law | {"displayed_support":[low,low+len(p)-1]}) or {}).get("mode"))


def given_appearance(law, chance):
    return activity.conditional(law,chance)


def positive_shots(law):
    if law["displayed_support"][0]!=0:
        return None,None
    probability = 1 - law["probabilities"][0]
    if probability <= 0:
        return None, probability
    pmf = [p / probability for p in law["probabilities"][1:]]
    cdf = list(accumulate(pmf))
    lo, hi = (bisect_left(cdf, value) + 1 for value in (.025, .975))
    return law | {"mean":sum(i*p for i,p in enumerate(pmf,1)), "tail_mass_upper":min(1., (law.get("tail_mass_upper") or 0.)/probability), "probabilities": pmf, "cdf": cdf, "displayed_support": [1, law["displayed_support"][1]],
                  "central_intervals": {"95": [lo, hi] if hi <= len(pmf) else None}}, probability


def separate_goalie_fact(observed, metric):
    played, started = observed.get("played"), observed.get("start")
    if played == 0:
        return dict(label="Не выходил за 60 минут", message="Сравнение с прогнозом неприменимо.")
    value = observed.get(metric)
    if played == 1 and started in (0, 1):
        message = ("Начал матч, прогноз на замену неприменим." if started
                   else "Вышел на замену, прогноз на старт неприменим.")
    elif played == 1 or value is not None:
        message = "Роль не подтверждена, сравнение с прогнозом недоступно."
    else:
        return None
    title = {"saves": "Сейвы", "against": "Пропущенные голы", "shots": "Броски по воротам",
             "time": "Время на льду"}[metric]
    display = "—" if value is None else charts.clock(value) if metric == "time" else str(value)
    return dict(label=f"Факт за 60 минут · {title} {display}", message=message)


def metric_payload(source, release, facts, player, action):
    player_id, side = player["id"], player["side"]
    metric = action["metric"]
    goalie = player["group"] == "G" and not player.get("fact_only")
    conditional = goalie or action["conditional"]
    row, status = None, "unavailable"
    if not goalie and action.get("condition") is not None and (
        action["condition"] not in (("0","1","2") if metric=="shots" else ("0","1"))
        or (action["condition"]!="0") != conditional):
        return dict(status="error",notes=["Условие не соответствует показателю."])
    if release and not player.get("fact_only"):
        try:
            if bool(release.get("research_id")) != goalie:
                raise SourceError("VERSION_MISMATCH")
            if goalie:
                row = source.get(f'{CENTRE}goalies/{release["game_id"]}', view="player", side=side, player_id=player_id,
                                 version=release["release_id"], research=release["research_id"], metric=metric)["data"]
                if row and row["research_id"] != release["research_id"]:
                    raise SourceError("VERSION_MISMATCH")
            else:
                endpoint = f'{CENTRE}releases/{release["game_id"]}/players/{player_id}'
                row = source.get(endpoint, side=side, version=release["release_id"], metric=metric)["data"]
            if row and release.get("context") and row.get("context") != release["context"]:
                raise SourceError("VERSION_MISMATCH")
            if row and (row["side"], row["player_id"] or 0, row.get("release_id", release["release_id"])) != (
                    side, player_id, release["release_id"]):
                raise SourceError("VERSION_MISMATCH")
        except SourceError as exc:
            row, status = None, "unavailable" if exc.status_code == 404 else "error"
    block=(row or {}).get("activity")
    if row and not goalie and not player.get("fact_only") and not action.get("condition") and "chance" in player:
        action=action | {"condition":"1" if conditional else "0"}
    if block and not isinstance(block,dict):
        block=None
    if block and (block.get("origin")!=(release.get("context") or {}).get("origin") or block.get("schema")!="activity-v1" or block.get("scope")!=activity.SCOPE
        or any(block.get(k)!=release.get(k) for k in ("release_id","game_id","forecast_version"))
        or block.get("unit") != {"shots":"SOG","goals":"goals","time":"seconds"}.get(metric)
        or (block.get("side"),block.get("player_id"),block.get("metric"),block.get("condition"))!=(side,player_id,metric,"1")
        or block.get("participation",{}).get("p_play")!=player.get("chance")):
        row,block,status=None,None,"error"
    law = (row or {}).get(metric)
    condition=action.get("condition","2" if conditional else "0")
    disabled=[]
    evidence=None
    state=None
    observed = (row or {}).get("actual") or {}
    if goalie and (not facts.finished or getattr(facts,"fact_version",None)):
        observed = facts.goalies.get((side,player_id),{}) if facts.finished else {}
    measured = observed.get(metric) if goalie else facts.player_value(metric, (side, player_id)) if facts.finished else None
    notes = []
    excluded = False
    actual_role = None
    role_fact = None
    if not goalie and not player.get("fact_only") and not law and row:
        disabled=["1","2"]
        notes.append("В этом выпуске нет распределения показателя.")
    if not goalie and not player.get("fact_only") and law:
        a=player.get("chance")
        state=activity.participation(law.get("unconditional") if metric=="time" else law,a)
        if state["status"]!="OK" or metric=="time" and not law.get("conditional"):
            disabled.append("1")
            notes.append({"CONFLICT":"Вероятности выхода и события несовместимы.",
                          "UNCERTAIN":"Точность условной оценки недостаточна."}.get(state["status"],"Распределение при выходе недоступно."))
        if metric=="shots" and (not law.get("probabilities") or law["probabilities"][0]>=1 or "1" in disabled and a is not None
                or a and activity.conditional(law,a,positive=True) is None):
            disabled.append("2")
            notes.append("Условие хотя бы одного броска недоступно при нулевой или недостаточно точной вероятности.")
        if condition in disabled:
            law=None
            status="undefined"
    if goalie:
        requirement = action.get("condition")
        if requirement not in GOALIE_CONDITIONS:
            requirement = "if_start" if player["chance"] > 0 else "if_relief"
        law = (law or {}).get(requirement)
        matched = observed.get("played")==1 and observed.get("start") in (0,1) and (
            observed["start"]==1 if requirement=="if_start" else observed["start"]==0)
        excluded = not matched
        if facts.finished and excluded:
            role_fact = separate_goalie_fact(observed, metric)
        if observed.get("played")==0:
            measured = None
        if measured is not None:
            played, started = observed.get("played"), observed.get("start")
            if played == 0:
                actual_role = "не выходил"
            elif played == 1 and started == 1:
                actual_role = "начал матч"
            elif played == 1 and started == 0:
                actual_role = "вышел на замену"
            else:
                actual_role = "роль неизвестна"
        elif observed.get("played") == 0:
            notes.append("Вратарь не выходил на лёд.")
        elif observed.get("played")==1:
            notes.append({1:"Вратарь начал матч.",0:"Вратарь вышел на замену."}.get(observed.get("start"),"Роль не подтверждена."))
        if observed.get("shots") == 0:
            notes.append("Доля отражённых бросков в матче — нет бросков в створ.")
    elif metric == "time":
        law = (law or {}).get("conditional" if conditional else "unconditional")
        excluded = conditional and measured == 0
    elif conditional and action.get("condition") == "1":
        if law:
            law = given_appearance(law, player.get("chance"))
        excluded = facts.players.get("time", {}).get((side,player_id)) == 0
    elif metric == "shots" and conditional:
        if law and law.get("probabilities"):
            if player.get("chance") is not None:
                chance = 1-law["probabilities"][0]
                law = activity.conditional(law,player["chance"],positive=True)
            else:
                law, chance = positive_shots(law)
            notes.append("Шанс хотя бы одного броска · " + charts.percent(chance))
        excluded = measured == 0
    if not goalie and facts.finished:
        evidence=activity.observation(facts,(side,player_id),metric,condition)
        measured=evidence["marker"]
        excluded=evidence["marker"] is None
        if evidence["appearance"]=="CONFLICT":
            notes.append("Факты участия противоречат друг другу.")
        elif evidence["appearance"]=="UNKNOWN" and (measured is not None or not player.get("played")):
            notes.append("Факт участия неизвестен.")
            if condition=="1":measured=None
        elif evidence["appearance"]=="ABSENT":
            notes.append("Не выходил на лёд.")
    summary = extra_stats = None
    positive_only = not goalie and conditional and metric == "shots" and action.get("condition") != "1"
    if not goalie and not player.get("fact_only"):
        if conditional and not law and (player.get("chance") == 0 or positive_only and row):
            status = "undefined"
        if law and law.get("probabilities"):
            stats = summary_stats(law)
            condition_label = ("Если был хотя бы один бросок" if positive_only else "При выходе на лёд" if conditional
                         else "С учётом пропуска")
            fmt = charts.clock if metric == "time" else str
            mean = charts.clock(round(stats["mean"])) if metric == "time" else f'{stats["mean"]:.2f}'.replace(".", ",")
            event = {"shots":"≥1 бросок", "goals":"≥1 гол", "time":"Выход на лёд"}[metric]
            summary = (f'{condition_label} · {event} {charts.percent(stats["event"])} · '
                       f'Медиана {fmt(stats["median"])}')
            extra_stats = "Мода не определена с нужной точностью" if stats["mode"] is None else f'Мода {fmt(stats["mode"])}'
            if metric=="time" and conditional:
                summary=f'{condition_label} · Медиана {fmt(stats["median"])}' 
            if law.get("tail_mass_upper"):
                extra_stats += " · Верхняя граница вероятности за пределами расчёта " + charts.percent(law["tail_mass_upper"])
    if not goalie and state and law and not player.get("fact_only"):
        if metric!="time" and state["status"]=="OK":
            if condition=="0":
                notes.append("Ноль во всех сценариях · "+charts.percent(law["probabilities"][0])+
                             " = пропуск "+charts.percent(state["p_absent"])+" + выход без события "+charts.percent(state["p_zero_and_play"]))
            elif condition=="1":
                notes.append("Ноль среди выходов · "+charts.percent(state["p_zero_given_play"]))

    if facts.finished and metric == "time" and measured is None and evidence and evidence["appearance"] == "PLAYED":
        measured = evidence["metric_value"]
        excluded = True
    actual = None
    if measured is not None:
        actual = charts.clock(measured) if metric == "time" else str(measured)
        if actual_role:
            actual += " · " + actual_role
    chart = None
    if law and law.get("probabilities"):
        low, high = law["displayed_support"]
        marker = measured if not excluded and type(measured) is int and low <= measured <= high else None
        chart, window = plot_data([law], [player["name"]], metric, [marker],
                                  positive=positive_only or (conditional and metric == "time"))
        chart["finished"] = facts.finished
        if not goalie and not player.get("fact_only") and condition=="1":
            if block and block.get("cards"):
                cards=block["cards"]

                if activity.peak(law) is None:
                    cards=dict(cards)
                    for group in ("forecast","history"):
                        if cards.get(group):
                            cards[group]=cards[group] | dict(peak=None,peak_reason="NUMERICALLY_UNCERTAIN",
                                median=law.get("median") if metric=="time" else None)
                chart["activity"]=[activity_labels(block | dict(cards=cards))]
            elif law.get("probabilities"):
                try:
                    chart["activity"]=[dict(cards=activity.comparison_cards(
                        law,activity.reference(source_status="READ_ERROR"),"player"))]
                except (KeyError,TypeError,ValueError):
                    pass

        if chart.get("activity"):
            label = chart["activity"][0]
            label["events"] = comparison_events(law, label.get("cards", {}), chart["bins"])
        if measured is not None and not excluded and any(
                b["start"] <= measured <= b["end"] and b["p"][0] is not None for b in chart["bins"]):
            chart["facts"] = [measured]
    fact_line = None
    if facts.finished:
        fact_line = "Факт: " + (actual if actual is not None else "—")
        if evidence:
            reason=evidence["display_reason"]
            if reason=="CONFLICT":
                fact_line="Данные расходятся"
            elif reason=="PARTICIPATION_UNKNOWN":
                fact_line+=" · Участие неизвестно"
            elif reason=="ABSENT":
                fact_line+=" · Не выходил"
            elif reason=="CONDITION_NOT_MET":
                fact_line+=" · Условие не выполнено"
        elif goalie and observed.get("played")==0:
            fact_line="Не выходил"
        if chart:
            known = measured
            if evidence and evidence["appearance"] in ("PLAYED", "ABSENT"):
                known = evidence["metric_value"]
            if evidence and evidence["appearance"] == "UNKNOWN" and condition != "0":
                known = None
            note = actual_role or ""
            if evidence:
                note = {"CONFLICT":"Данные расходятся", "PARTICIPATION_UNKNOWN":"Участие неизвестно",
                        "ABSENT":"Не выходил", "CONDITION_NOT_MET":"Условие не выполнено"}.get(reason, "")
            chart["observations"] = [dict(value=known, note=note, separate=bool(role_fact))]
    if actual is not None and (not chart or chart["facts"] == [None]):
        if not goalie and metric == "shots" and measured == 0:
            actual += " бросков"
        suffix = " · условие не выполнено" if excluded and actual_role!="роль неизвестна" else ""
        notes.insert(0, "Факт за 60 минут · " + actual + suffix)
        if chart and not excluded:
            notes.insert(1, "Факт за пределами графика.")
        actual = None
    if measured is None and facts.finished and player_id and not (evidence and evidence["appearance"] in ("UNKNOWN","CONFLICT") and evidence["metric_value"] is not None):
        notes.append("Время за 60 минут не подтверждено" if metric == "time" else "Факт за 60 минут · — · " + facts.reason("goalies" if goalie else "player_"+metric))
        coverage = facts.player_fields.get(metric)
        if not goalie and coverage in ("NOT_LOADED", "NOT_PROVIDED"):
            notes.append("Данные по игрокам ещё не загружены." if coverage == "NOT_LOADED"
                         else "В источнике нет данных по этому показателю.")
    if chart is None:
        return {"status": status, "notes": notes, "fact_line":fact_line,"role_fact":role_fact,"disabled":disabled,"evidence":evidence}
    return {"status": "ready", "fact_line":fact_line,"role_fact":role_fact,"disabled":disabled,"evidence":evidence,"summary": summary, "extra_stats": extra_stats, "chart": chart | {"player": player_id}, "notes": notes, "actual": actual}


@dataclass
class _PlayerActions:
    ss: object
    roster: dict
    component_key: str
    key: str
    action_key: str
    pick_key: str

    def choose_metric(self):
        action = self.ss[self.component_key].get("request") or {}
        person = self.roster.get(action.get("player"))
        goalie = person and person["group"] == "G" and not person["fact_only"]
        metrics = GOALIE_METRICS if goalie else METRICS
        if (person and action.get("metric") in metrics
                and type(action.get("ticket")) is str and type(action.get("conditional")) is bool
                and (action.get("condition") in GOALIE_CONDITIONS if goalie else
                     action.get("condition") in (("0","1","2") if action["metric"]=="shots" else ("0","1"))
                     and action["conditional"]==(action["condition"]!="0"))):
            self.ss[self.action_key] = action
            self.ss[self.pick_key] = action["player"]

    def choose_history(self):
        query = self.ss[self.component_key].get("history") or {}
        person = self.roster.get(query.get("player"))
        if person and person["id"] and query.get("identity")==self.key and isinstance(query.get("ticket"),str):
            self.ss[self.key+"five"]=query
            self.ss[self.pick_key]=query["player"]


def render_player_selector(people, clubs, key, source, release, facts, requested, *, goalie_release=None, game=None):
    ss = st.session_state
    roster = {row["key"]: row for row in people}
    action_key, pick_key, link_key = (key + part for part in ("action", "picked", "player_link"))
    component_key = key + "players"
    target = next((p for p in people if requested and requested[0] and p["id"] == requested[0]), None)
    if ss.get(link_key) != requested:
        ss[link_key] = requested
        ss[pick_key] = target["key"] if target else None
        ss.pop(action_key, None)
    unavailable = bool(requested and requested[0] is not None and not target)

    actions = _PlayerActions(ss, roster, component_key, key, action_key, pick_key)

    root = PROJECT
    action = ss.get(action_key)
    payload = None
    if action and action["player"] in roster:
        person = roster[action["player"]]
        selected_release = release
        if person["group"] == "G" and not person["fact_only"] and goalie_release is not None:
            selected_release = goalie_release
        cached = ss.get("ice_metric_response")
        token = ("chart15-v2",key,action["ticket"],person["key"],person["group"],action.get("metric"),
                 action.get("condition"),(selected_release or {}).get("release_id"),
                 (selected_release or {}).get("research_id"),getattr(facts,"fact_version",None))
        if cached and cached[0]==token:
            payload = cached[1]
        else:
            payload = metric_payload(source, selected_release, facts, person, action) | {
                "ticket": action["ticket"],"player":action["player"],"metric":action.get("metric"),"condition":action.get("condition")}
            ss["ice_metric_response"] = token,payload

    answer = None
    query = ss.get(key+"five")
    if query and game and query["player"]==ss.get(pick_key) and (member:=roster.get(query["player"])):
        try:
            stamp = players.version(root)
            zone = local_zone()
            identity = (key,query["ticket"],member["key"],member["group"],str(zone))
            previous = ss.get("ice_history_response")
            if previous and previous[0] == (*identity, stamp):
                answer = previous[1]
            else:
                stamp, result = players.stable_history(
                    root, game, member["id"], member["side"], member["group"] == "G", stamp)
                answer = query | result | {"groups": {
                    group: [row | history_date(row, zone) for row in rows]
                    for group, rows in result.get("groups", {}).items()
                }}
                ss["ice_history_response"] = (*identity, stamp), answer
        except Exception:
            logging.getLogger(__name__).exception("Player history unavailable")
            answer = query | {"status":"error"}
            ss.pop("ice_history_response", None)
    player_component()(key=component_key, isolate_styles=False,
        data={"identity": key, "game_id": (game or {}).get("game_id"), "research": (goalie_release or release or {}).get("research_id"), "five": answer, "fact_version": getattr(facts,"fact_version",None), "players": people, "teams": clubs, "selected": ss.get(pick_key), "payload": payload,
              "link": requested, "unavailable": unavailable, "auto_open": target["key"] if target and requested[1] and not action else None},
        on_request_change=actions.choose_metric, on_history_change=actions.choose_history)
