import sqlite3
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from uuid import uuid4

import streamlit as st

from ice_engine.sources.teams import ALIASES
from ice_engine.sources.teams import CLUBS
from ice_engine.sources.teams import UTAH
from ice_engine.sources.teams import _norm
from services import players as player_index

from .project import PROJECT
from .source import CENTRE, SourceError


def clear_filters():
    ss = st.session_state
    for kind in ("club", "player"):
        for suffix in ("", "_lookup", "_epoch", "_apply"):
            ss.pop("ice_board_" + kind + suffix, None)
    for old in ("ice_board_search", "ice_board_team"):
        ss.pop(old, None)


def _team_rank(term, code):
    return (term != code.casefold(), code not in ALIASES.get(term, ()), CLUBS[code][0])


def team_matches(query):
    term = _norm(query)
    matches = set()
    if term in ALIASES:
        matches.update(ALIASES[term].intersection(CLUBS))
    elif term:
        for name, codes in ALIASES.items():
            if term in name:
                matches.update(codes.intersection(CLUBS))
    rank = partial(_team_rank, term)
    options = []
    for code in sorted(matches, key=rank):
        ru, en = UTAH[max(UTAH)] if code == "UTA" else CLUBS[code]
        options.append({"id": code, "name": ru, "detail": f"{code} · {en}"})
    return query, options, "Команды не найдены."


# При возврате из истории сверяем оба идентификатора с локальными справочниками
def restore_filters(filters):
    if not isinstance(filters, list) or len(filters) != 2:
        return
    code, player_id = filters
    clear_filters()
    if isinstance(code, str) and code in CLUBS:
        st.session_state.ice_board_club = (code, team_matches(code)[1][0]["name"])
    if type(player_id) is int and 0 < player_id < 10**10:
        try:
            with player_index.database(PROJECT) as db:
                person = db and db.execute("SELECT latin FROM names WHERE pid=?", (player_id,)).fetchone()
            if person:
                st.session_state.ice_board_player = (player_id, person[0])
        except sqlite3.Error:
            return


@st.cache_resource(show_spinner=False)
def picker_component():
    return st.components.v2.component("ice_player_picker",
        js=Path(__file__).with_suffix(".mjs").read_text("utf-8"))


def directory_matches(source, query):
    try:
        result = source.get(CENTRE + "player-directory", q=query)["data"]
    except SourceError:
        return query, [], "Поиск игроков временно недоступен."
    options = []
    for row in result["players"]:
        clubs = ", ".join(f"{v['club']} {v['season']}/{str(v['season']+1)[-2:]}" for v in row["teams"][:2])
        options.append({"id": row["player_id"], "name": "Игрок" if row["name"].startswith("Player ID ") else row["name"], "detail": clubs})
    status = "Игроки не найдены." if result["index"].get("version") else "Поиск временно недоступен."
    return query, options, status


@dataclass
class _FilterActions:
    ss: object
    source: object
    key: str
    widget: str
    is_club: bool
    disabled: bool

    def lookup(self, term):
        return team_matches(term) if self.is_club else directory_matches(self.source, term)

    def commit(self, value):
        self.ss[self.key] = value
        self.ss.pop(self.key + "_lookup", None)
        self.ss[self.key + "_epoch"] = uuid4().hex
        self.ss[self.key + "_apply"] = True

    def handle_action(self):
        event = self.ss[self.widget].get("action") or {}
        if self.disabled or event.get("epoch") != self.ss.get(self.key + "_epoch"):
            return
        if event.get("kind") == "clear":
            self.commit(None)
            return
        term = event.get("query")
        if not isinstance(term, str) or not 0 < len(term) <= 100:
            return
        if event["kind"] == "query":
            self.ss[self.key + "_lookup"] = self.lookup(term)
        elif event["kind"] == "select":
            value = event.get("id")
            found, matches, _ = self.ss.get(self.key + "_lookup") or ("", [], "")
            if found != term:
                _, matches, _ = self.lookup(term)
            match = next((row for row in matches if row["id"] == value and
                          type(value) is (str if self.is_club else int)), None)
            self.commit((value, match["name"]) if match else self.ss.get(self.key))


@st.fragment
def filter_picker(source, kind):
    ss = st.session_state
    key = "ice_board_" + kind
    widget = key + "_picker"
    is_club = kind == "club"
    if ss.pop(key + "_apply", False):
        st.rerun()
    epoch = ss.setdefault(key + "_epoch", uuid4().hex)
    chosen = ss.get(key)
    query, options, status = ss.get(key + "_lookup") or ("", [], "")
    disabled = not is_club and source.mode == "offline"

    actions = _FilterActions(ss, source, key, widget, is_club, disabled)

    picker_component()(key=widget, isolate_styles=False, on_action_change=actions.handle_action,
        data={"epoch": epoch, "value": chosen[1] if chosen else "", "query": query,
              "options": options, "status": status, "offline": disabled, "kind": kind})


def search_fields(source):
    filter_picker(source, "club")
    filter_picker(source, "player")
    club = st.session_state.get("ice_board_club")
    player = st.session_state.get("ice_board_player")
    return (club[0] if club else None, player[0] if player and source.mode == "live" else None)
