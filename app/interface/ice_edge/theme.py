import tomllib
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
TOKENS = tomllib.loads((HERE.parents[1] / ".streamlit/config.toml").read_text("utf-8"))["theme"]
DETAILS = {
    "light": dict(home_bar="#4C6F97", away_bar="#687482", home_mean="#34312E", away_mean="#303747", muted="#526070", away="#586577", rink="#9AAEC4", light_blue="#DCE6FF"),
    "dark": dict(home_bar="#597FA9", away_bar="#A3ADB9", home_mean="#EEEAE5", away_mean="#E9EDF3", muted="#AAB4C2", away="#B4BFCD", rink="#455B75", light_blue="#243555"),
}


def _colors(name):
    t = TOKENS[name]
    return dict(background=t["backgroundColor"], surface=t["secondaryBackgroundColor"],
                secondary=t["secondaryBackgroundColor"], ink=t["textColor"], accent=t["primaryColor"],
                line=t["borderColor"], **DETAILS[name])


def palette(mode=None):
    name = st.session_state.get("ice_browser_theme") or mode or st.context.theme.type
    return _colors("dark" if name == "dark" else "light")


@st.cache_resource(show_spinner=False)
def _theme_component():
    js = (HERE / "theme_sync.mjs").read_text("utf-8")
    return st.components.v2.component("ice_edge_native_theme", js=js)


def theme_picker(location="main"):
    options = (("system", "Системная"), ("light", "Светлая"), ("dark", "Тёмная"))
    buttons = "".join(f'<button type="button" data-ice-theme-choice="{key}" aria-pressed="false">{label}</button>'
                      for key, label in options)
    menu = f"ice-theme-menu-{location}"
    return ('<div class="ice-theme-picker"><button type="button" data-ice-theme-trigger '
            f'aria-controls="{menu}" aria-expanded="false">Тема</button>'
            f'<div class="ice-theme-menu" id="{menu}" role="group" aria-label="Тема" hidden>{buttons}</div></div>')


def _theme_tokens(name):
    return ";".join(f"--ice-{k.replace('_','-')}:{v}" for k, v in _colors(name).items())


def apply_style():
    initial = "dark" if st.context.theme.type == "dark" else "light"
    if getattr(st.components, "v2", None) is not None:
        with st.container(key="ice_edge_theme_sync"):
            _theme_component()(key="ice_edge_theme")
    selectors = f":root{{{_theme_tokens(initial)}}}" + "".join(
        f"html[data-ice-theme={name}]{{{_theme_tokens(name)}}}" for name in ("light","dark"))
    css = "\n".join((HERE / name).read_text("utf-8") for name in ("theme.css", "match_centre.css", "about.css"))
    st.html(f"<style>{selectors}{css}</style>")
