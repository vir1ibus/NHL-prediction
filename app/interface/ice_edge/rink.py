from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
SVG = (HERE / "rink.svg").read_text("utf-8")
SCRIPTS = ("rink_geometry.mjs", "rink_runtime.mjs")


def mount(screen_key, *, motion=True):
    screen_key = str(screen_key)
    if screen_key.isdigit():
        screen_key = "match:" + screen_key
    with st.container(key="ice_edge_rink_anchor"):
        component = getattr(st.components, "v2", None)
        if component is None:
            st.html(SVG)
            return
        _component()(key="ice_edge_rink_v2", data={"screen": screen_key, "motion": bool(motion)},
                     isolate_styles=False)


@st.cache_resource(show_spinner=False)
def _component():
    js = "\n".join((HERE / file).read_text("utf-8") for file in SCRIPTS)
    return st.components.v2.component("ice_edge_rink", html=SVG, js=js)
