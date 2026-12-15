from heapq import nlargest
from math import fsum
from pathlib import Path

import streamlit as st

from .charts import matrix_values

HIDDEN_MASS_NOTICE = .01


def _score_window(values, known_mass, h, a):
    shown = fsum(value for row in values[:h + 1] for value in row[:a + 1])
    return {"home": h, "away": a, "hidden": max(0., known_mass - shown)}


def score_grid_data(matrix, names, actual):
    values = matrix_values(matrix)
    home_max, away_max = len(values) - 1, len(values[0]) - 1
    fact = list(actual) if all(type(value) is int and value >= 0 for value in actual) else None
    omitted = matrix["omitted_known_grid_mass"]
    mode = None
    if not omitted:
        peaks = nlargest(2, ((p, h, a) for h, row in enumerate(values) for a, p in enumerate(row)))
        probability, h, a = peaks[0]
        rival = max(peaks[1][0] if len(peaks) > 1 else 0., matrix.get("full_grid_tail_mass_upper", 0.))
        if probability > rival + 2 * matrix.get("absolute_probability_error", 0.):
            mode = [h, a]
    home = min(home_max, max(5, (fact or (0, 0))[0], (mode or (0, 0))[0]))
    away = min(away_max, max(5, (fact or (0, 0))[1], (mode or (0, 0))[1]))
    known_mass = fsum((matrix["displayed_mass"], matrix["omitted_known_grid_mass"]))

    compact = _score_window(values, known_mass, home, away)
    while compact["hidden"] >= .02 and (home < home_max or away < away_max):
        home, away = min(home_max, home + 1), min(away_max, away + 1)
        compact = _score_window(values, known_mass, home, away)
    expanded = _score_window(values, known_mass, min(home_max, max(9, home + 2)), min(away_max, max(9, away + 2)))
    return {"matrix": values, "names": list(names), "fact": fact, "mode": mode, "compact": compact, "expanded": expanded,
            "hidden_notice": HIDDEN_MASS_NOTICE}


@st.cache_resource(show_spinner=False)
def _component():
    script = Path(__file__).with_suffix(".mjs").read_text("utf-8")
    return st.components.v2.component("ice_edge_score_grid", js=script)


def render_score_grid(matrix, names, actual, *, key, release_id):
    data = score_grid_data(matrix, names, actual)
    _component()(key=key, data=data | {"identity": key, "release": release_id}, isolate_styles=False)
