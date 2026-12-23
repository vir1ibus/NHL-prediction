from dataclasses import replace
from html import escape

import streamlit as st

from ice_engine.ratings import OUTCOMES
from services.activity import comparison_cards, grid, reference

from . import charts
from .calendar import (
    FINISHED,
    PROJECT,
    centre_identity,
    club_name_for_card,
    side_name,
)
from .calendar import start_at
from .calendar import time_label
from .comparison import SIDES, MatchFacts, fill_local_facts
from .components import key_for, required_choice
from .distribution import activity_labels, comparison_events, plot_data, render_plot
from .meetings import markup
from .players import names_for, render_player_selector
from .score_grid import render_score_grid
from .source import CENTRE, SourceError

UNITS = {"shots": "Броски в створ", "goals": "Голы", "time": "Мин:с"}


def collect_facts(source, game, observed, *, archive_available=True):
    finished = game.get("state") in FINISHED or "state" not in game
    blank = MatchFacts(finished=finished, teams={"goals": {}, "shots": {}})
    if not finished:
        return blank
    game_id = game["game_id"]
    facts = blank
    try:
        local = source.get(f"{CENTRE}observations/{game_id}")["data"]
    except SourceError:
        facts.issues.append("Не удалось загрузить локальную статистику.")
    else:
        fill_local_facts(facts, game, local)
        if not facts.fact_version:
            facts.issues.append("Пока нет статистики за три периода.")
    return facts


def title(game, names, facts, zone, *, status=None, status_note=None):
    rendered = time_label(game, zone, with_date=True, show_schedule=not facts.finished and not status)
    league = "НХЛ · Завершён" if facts.finished else "НХЛ"
    goals = facts.teams["goals"]
    score = f"{goals['HOME']}:{goals['AWAY']}" if all(k in goals for k in SIDES) else None
    start = start_at(game)
    tick = score or (start.astimezone(zone).strftime("%H:%M") if start and not facts.finished and not status else "—")
    label = "Счёт за 60 минут" if facts.finished else status or ("Начало матча" if start else "Время уточняется")
    final = game.get("final_score")
    phase = game.get("last_period_type")
    if (facts.finished and score is None and phase in ("REG", "OT", "SO")
            and isinstance(final, (list, tuple)) and len(final) == 2
            and all(type(value) is int and value >= 0 for value in final)):
        tick = f"{final[0]}:{final[1]}"
        label = {"REG": "Счёт за 60 минут", "OT": "Итог после ОТ", "SO": "Итог по буллитам"}[phase]
    heading = " — ".join(names)
    st.html(f'<header class="ice-centre-head" aria-label="{escape(heading)}" data-game-id="{game["game_id"]}">'
            f'<div class="ice-centre-date"><span>{league}</span><time>{escape(rendered)}</time></div>'
            f'<h1 class="ice-centre-teams" aria-label="{escape(heading)}"><span>{escape(names[0])}</span>'
            f'<span class="ice-centre-score"><strong>{tick}</strong><small>{label}</small></span>'
            f'<span>{escape(names[1])}</span></h1></header>')


def outcome_panel(release, realized, zone):
    probabilities = (release or {}).get("probabilities", {})
    labels = ("Победа хозяев", "Ничья", "Победа гостей")
    cells = []
    for key, label in zip(OUTCOMES, labels, strict=True):
        current = ' class="ice-result-observed"' if key == realized and probabilities else ""
        descriptor = '<span class="ice-sr-only">Фактический исход за 60 минут</span>' if current else ""
        p = escape(charts.percent(probabilities[key])) if probabilities else "—"
        cells.append(f'<div{current} data-outcome="{key}"><strong>{p}</strong><span>{label}</span>{descriptor}</div>')
    if release is None:
        note = "Прогноз пока недоступен."
    else:
        origin = (release.get("context") or {}).get("origin")
        note = {"LIVE_PREMATCH": "", "LATE_RELEASE": "Выпущен после начала матча",
                "HISTORICAL_RECONSTRUCTION": "Архивная реконструкция"}.get(
                    origin, "Не подтверждено, что это предматчевый прогноз")
    st.html(f'<section class="ice-centre-outcome" data-release="{(release or {}).get("release_id", "")}">'
            '<h2>Исход за 60 минут' + (' · '+escape(note) if note else '') + '</h2><div class="ice-centre-outcomes">'
            + "".join(cells) + '</div></section>')


def distribution(laws, names, metric, actual, key, *, player_id=None, positive=False, activity=None):
    if not all(law and law.get("probabilities") for law in laws):
        st.caption("Распределение для выбранного условия недоступно.")
        return
    is_time = metric == "time"
    data, window = plot_data(laws, names, metric, actual, positive=positive)
    title = UNITS[metric] if not is_time else "Время на льду"
    if player_id is not None:
        title += " · " + names[0]
    st.html(f'<header class="ice-centre-plot-title"><h3>{escape(title)}</h3></header>')
    if activity:
        data["activity"] = [activity_labels(row) for row in activity]
        if len(activity)==1 and activity[0].get("entity")=="match":
            data["total"]=True
            data["peak"]=activity[0].get("peak")
    render_plot(data, key, player_id)


def team_laws(release, field, metric):
    raw = release["forecast"].get(field) or []
    result = [None, None]
    for i, side in enumerate(SIDES):
        law = raw[i] if isinstance(raw, (tuple, list)) and i < len(raw) else None
        if not isinstance(law, dict) or law.get("status", "OK") not in ("OK", "OK_APPROXIMATE"):
            continue
        if (law.get("units", "COUNT") not in ("COUNT", "SHOTS" if metric == "shots" else "GOALS",
                                             "SOG" if metric == "shots" else "goals")
                or law.get("metric", metric) != metric or law.get("side", side) != side
                or law.get("scope", "REGULATION_P1_P3") != "REGULATION_P1_P3"
                or law.get("condition", "UNCONDITIONAL") != "UNCONDITIONAL"
                or any(k in law and law[k] != release.get(k)
                       for k in ("release_id", "game_id", "research_id", "forecast_version"))):
            continue
        try:
            grid(law)
        except (ValueError, KeyError, TypeError):
            continue
        result[i] = law
    return result


def overview(release, facts, names, game, zone, key):
    observed = facts.outcome()
    outcome_panel(release, observed, zone)
    if facts.finished:
        shots = facts.teams["shots"]
        values = ''.join(
            f'<span data-side="{side}">{escape(name)} <b>{shots[side] if type(shots.get(side)) is int else "—"}</b></span>'
            for side, name in zip(SIDES, names)
        )
        st.html(f'<div class="ice-regulation-shots"><strong>Броски в створ за 60 минут</strong>{values}</div>')
    if release is None:
        st.html(markup(PROJECT,game,{},names,zone))
        return
    forecast = release["forecast"]
    block=release.get("activity") or {}
    if (not isinstance(block,dict) or block.get("origin")!=(release.get("context") or {}).get("origin") or block.get("schema")!="activity-v1" or block.get("scope")!="REGULATION_P1_P3"
            or any(block.get(k)!=release.get(k) for k in ("release_id","game_id","forecast_version"))):
        block={}
    actual = {metric: tuple(facts.teams[metric].get(side) for side in SIDES) for metric in ("goals","shots")}
    views = {}
    for metric,field in (("shots","team_sog"),("goals","team_goals")):
        pair = actual[metric]
        rows = block.get(metric,{}).get("teams",[])
        labels = []
        laws = team_laws(release, field, metric)
        for i,law in enumerate(laws):
            if law is None:
                labels.append({})
                continue
            row = rows[i] if i<len(rows) else {}
            if (row.get("side"),row.get("metric"),row.get("condition"),row.get("entity"),row.get("unit")) != (
                    SIDES[i],metric,"0","team","SOG" if metric=="shots" else "goals"):
                row = {}
            labels.append(dict(cards=row.get("cards") or comparison_cards(law,reference(source_status="INCOMPATIBLE"),"team")))
        ready = [i for i, law in enumerate(laws) if law]
        data = dict(bins=[], means=[None,None], outside=[None,None], metric=metric)
        if ready:
            data,_ = plot_data([laws[i] for i in ready], [names[i] for i in ready], metric, [pair[i] for i in ready])
            if len(ready) == 1:
                missing = 1 - ready[0]
                for values in [data["means"], data["outside"], *(b["p"] for b in data["bins"])]:
                    values.insert(missing, None)
            for i in ready:
                labels[i]["events"] = comparison_events(laws[i], labels[i]["cards"], data["bins"])
        views[metric] = data | dict(activity=labels, finished=facts.finished, names=list(names),
                               facts=list(pair), available=[bool(law) for law in laws])
        total = block.get(metric,{}).get("match",{})
        if total.get("law") and total.get("unit")==("SOG" if metric=="shots" else "goals") and total.get("metric")==metric and total.get("entity")=="match" and total.get("condition")=="0":
            data,_ = plot_data([total["law"]],["Всего за матч"],metric,[sum(pair) if None not in pair else None])
            label = activity_labels(total)
            label["events"] = comparison_events(total["law"], label.get("cards", {}), data["bins"])
            views[metric+"_total"] = data | dict(activity=[label], finished=facts.finished)
    render_plot(dict(views=views),key+"activity",None)
    if block:
        st.html(markup(PROJECT,game,block,names,zone))
    else:
        st.caption("Последние матчи недоступны.")
    with st.container(border=True, key="ice_score_matrix"):
        render_score_grid(forecast["score_pair"], names, actual["goals"], key=key+"score", release_id=release["release_id"])


def player_panel(source, game, release, facts, names, key, requested, *, goalies=None):
    clubs = dict(zip(SIDES, names, strict=True))
    published = (release or {}).get("players", [])
    if goalies:
        # Объединяем составы с сохранением версий прогнозов
        published = [r for r in published if r.get("role") not in ("G", "GOALIE")] + [r for r in goalies["goalies"] if facts.finished or not r.get("residual_category")]
        key = key_for(key, goalies.get("research_id") or "candidates")
        if facts.finished and not facts.fact_version and not facts.issues:
            actuals = {(r["side"], r["player_id"]): r for r in goalies.get("appeared_goalies", [])}
            times = {k:r["time"] for k,r in actuals.items() if type(r.get("time")) is int}
            facts = replace(facts, athletes=actuals | facts.athletes,
                            players=facts.players | {"time": times | facts.players.get("time", {})})
    represented = {(r["side"], r["player_id"]) for r in published if r.get("player_id")
                   and (r.get("role") not in ("G", "GOALIE") or "start" in r)}
    research_only = (release or {}).get("research_id")
    if not research_only and not (goalies or {}).get("research_id"):
        st.caption("Прогноз участия пока недоступен")
    observed = set() if research_only else set(facts.athletes).union(*facts.players.values())
    fact_only = [facts.athletes.get((side, player_id), {}) | {"side": side, "player_id": player_id, "fact_only": True}
                 for side, player_id in sorted(observed - represented)]
    appeared = facts.appeared()
    people = names_for([row | {"keeper_fact": facts.goalies.get((row.get("side"), row.get("player_id")), {}), "played": (row.get("side"), row.get("player_id")) in appeared}
                        for row in published + fact_only], clubs, source)
    if not people:
        st.info("Оценки для игроков пока недоступны.")
        return
    render_player_selector(people, clubs, key, source, release, facts, requested, goalie_release=goalies, game=game)


@st.fragment(run_every=15)
def watch_goalies(source, gid, version):
    try:
        if source.get(f"{CENTRE}goalies/{gid}",version=version,view="summary")["data"]:
            st.rerun()
    except SourceError:
        pass


def research_roster(source, game, summary):
    endpoint = f'{CENTRE}goalies/{game["game_id"]}'
    version = summary["release_id"]
    try:
        data = source.get(endpoint, version=version, view="roster")["data"]
    except SourceError as exc:
        if exc.status_code == 404:
            return None
        raise
    if not data:
        return None
    if data.get("mode") == "CANDIDATES":
        clubs = [game["home"],game["away"]]
        rows = data.get("candidates",[])
        if (data.get("release_id")!=version or data.get("game_id")!=game["game_id"]
                or data.get("clubs")!=clubs or data.get("stat_scope")!="REGULATION_P1_P3"
                or any(r.get("side") not in SIDES or r.get("club")!=game[r["side"].lower()]
                       or not r.get("candidate") or r.get("role")!="G" or "start" in r
                       or type(r.get("player_id")) is not int or r["player_id"]<=0 for r in rows)):
            raise SourceError("VERSION_MISMATCH")
        return data | dict(goalies=rows)
    context = data.get("context") or {}
    if (data.get("clubs") is not None and data["clubs"] != [game["home"],game["away"]]):
        raise SourceError("VERSION_MISMATCH")
    if (not data.get("research_id") or data.get("release_id") != version or data.get("game_id") != game["game_id"]
            or context.get("mode") != "GOALIE_RESEARCH" or context.get("parent_release_id") != version
            or context.get("release_id") != data["research_id"] or context.get("game_id") != game["game_id"]
            or context.get("scope") != "REGULATION_P1_P3"
            or not isinstance(data.get("goalies"), list)
            or any(r.get("role") != "G" or "start" not in r for r in data["goalies"])):
        raise SourceError("VERSION_MISMATCH")
    return data


@st.fragment
def match_views(source, game, summary, facts, names, zone, key, requested):
    ss = st.session_state
    observed_players = any(facts.players.values()) or bool(facts.appeared())
    player_data = bool(summary or observed_players)
    if ss.get(key+"view_link") != requested:
        ss[key+"view_link"] = requested
        ss[key+"section"] = "Игроки" if requested and player_data else "Обзор"
        ss[key+"view_target"] = requested
    with st.container(key="ice_match_tabs"):
        view = required_choice("Раздел матча", ("Обзор", "Игроки"), disabled=not player_data,
                               label_visibility="collapsed", key=key+"section")
    if view == "Обзор":
        ss[key+"view_target"] = None
    elif ss.get(key+"view_target") is None:
        requested = (None, False)
    if not summary:
        if view == "Игроки" and player_data:
            player_panel(source, game, None, facts, names, key, requested)
        else:
            overview(None, facts, names, game, zone, key)
            if requested and requested[0] is not None and not player_data:
                st.caption("Для этого матча пока нет составов и личной статистики.")
        return
    try:
        data = source.get(f'{CENTRE}releases/{game["game_id"]}', version=summary["release_id"],
                          view="roster" if view == "Игроки" else "overview")["data"]
        if data is None:
            st.info("Выпуск по этой ссылке недоступен.")
            if view == "Игроки" and observed_players:
                player_panel(source, game, None, facts, names, key, requested)
            return
        if (not centre_identity(game, data) or data.get("release_id") != summary["release_id"]
                or data.get("probabilities") != summary["probabilities"]):
            raise SourceError("VERSION_MISMATCH")
        if data.get("context") != summary.get("context"):
            raise SourceError("VERSION_MISMATCH")
        if view == "Игроки":
            if not data.get("players"):
                st.info("У выбранного выпуска нет личной детализации.")
            try:
                goalies = research_roster(source, game, summary)
            except SourceError:
                goalies = None

            if goalies and goalies.get("mode")=="CANDIDATES":
                watch_goalies(source,game["game_id"],summary["release_id"])
            player_panel(source, game, data, facts, names, key, requested, goalies=goalies)
        else:
            overview(data, facts, names, game, zone, key)
    except SourceError as exc:
        transient = exc.code in {"TIMEOUT", "CONNECTION"} or (exc.status_code or 0) >= 500
        st.warning("Не удалось загрузить прогноз этого матча." if transient else str(exc))
        st.button("Повторить загрузку прогноза", key=key+"retry", on_click=source.clear)
        if view == "Игроки" and observed_players:
            player_panel(source, game, None, facts, names, key, requested)


def render_centre(source, entry, summary, version, zone, *, forecast_error=None, requested=None):
    game = entry["row"]
    game_id = game["game_id"]
    summary = centre_identity(game, summary)
    facts = collect_facts(source, game, entry.get("observed"), archive_available=forecast_error is None)
    names = [side_name(game, side) if game.get(side + "_identity") else club_name_for_card(game, side)
             for side in ("home", "away")]
    key = key_for("centre", source.mode, game_id, (summary or {}).get("release_id"))
    title(game, names, facts, zone, status=entry.get("status"), status_note=entry.get("status_note"))
    if forecast_error:
        st.warning("Не удалось загрузить прогноз этого матча.")
        st.button("Повторить загрузку прогноза", key="ice_centre_retry", on_click=source.clear)
    if version and not summary:
        st.caption("Выпуск по этой ссылке недоступен.")
    ss = st.session_state
    ss.ice_release_info = (key, game_id, summary, source.mode) if summary else None
    match_views(source, game, summary, facts, names, zone, key, requested)
