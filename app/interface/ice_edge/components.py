import csv
import re
from functools import partial
from hashlib import sha256

import streamlit as st

from ice_engine.sources.teams import CLUBS as CLUBS
from ice_engine.sources.teams import HISTORICAL
from ice_engine.sources.teams import UTAH
from ice_engine.sources.teams import _season
from ice_engine.sources.teams import club_code as club_code
from services.players import latin_name

HISTORICAL_NAMES = dict(HISTORICAL.values())


def club_name(code, season=None):
    raw = str(code or "").strip()
    code = club_code(raw, season).upper()
    year = _season(season)
    if code == "UTA" and (year is None or year >= 2024):
        return UTAH[2024 if year == 2024 else 2025][1]
    if code in CLUBS:
        return CLUBS[code][1]
    return HISTORICAL_NAMES.get(code) or latin_name(raw) or "Team TBD"


def player_names(path):
    names = {}
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                key, name = row["playerId"].strip(), row["name"].strip()
                if re.fullmatch(r"[0-9]+", key) and name:
                    names.setdefault(key, set()).add(name)
    return {k: next(iter(vals)) for k, vals in names.items() if len(vals) == 1}


def key_for(*parts):
    return "ice_m_"+sha256("|".join(map(str, parts)).encode()).hexdigest()[:16]+"_"


def _remember_choice(state, widget_key, options, key):
    selected = state[widget_key]
    if selected in options:
        state[key] = selected


def required_choice(label, options, *, key, widget=st.segmented_control, **kwargs):
    state = st.session_state
    widget_key = key + "_widget"
    if state.get(key) not in options:
        state[key] = options[0]

    remember = partial(_remember_choice, state, widget_key, options, key)

    state[widget_key] = state[key]
    return widget(label, options, key=widget_key, on_change=remember, **kwargs)
