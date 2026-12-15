import os
import re
from dataclasses import dataclass
from html import escape
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

import streamlit as st
from ice_edge.project import PROJECT
from ice_edge.about import model_overview
from ice_edge.calendar import (
    club_name_for_card,
    local_zone,
    render_match_list,
    side_name,
)
from ice_edge.match import render_centre
from ice_edge.rink import mount
from ice_edge.routes import GAME_KEYS, match_params, parse_route
from ice_edge.source import Source, SourceError
from ice_edge.theme import apply_style, theme_picker

from config.paths import API_URL
from services.ui_build import BUILD, build_sha
from ice_engine.sources.moneypuck import SyncError

st.set_page_config(page_title="ICE / EDGE · НХЛ", page_icon="🏒", layout="wide", initial_sidebar_state="expanded")
apply_style()
ss = st.session_state
mode = "live"
api_url = os.environ.get("ICE_EDGE_API_URL", API_URL)
source_sha = build_sha(PROJECT)


@st.cache_resource(show_spinner=False)
def drawer_component():
    folder = Path(__file__).parent / "ice_edge"
    script = (folder / "navigation.mjs").read_text("utf-8")
    return st.components.v2.component("ice_match_drawer", js=script)


@st.dialog("О модели", width="medium")
def about_dialog(source, updated_at, zone, game, summary):
    model_overview(source, updated_at, zone, game, summary)


def select_game(gid, version, player_id, open_player, about_page):
    params = match_params(gid, (player_id, open_player) if player_id is not None else None)
    if about_page:
        ss.ice_pending_match = params
        return
    if st.query_params.to_dict() != params:
        st.query_params.from_dict(params)


def settings():
    st.html(theme_picker())
    with st.popover("Оформление"):
        st.html("""
        <label class="ice-motion"><input type="checkbox" role="switch" id="ice-motion" checked>
          <span>Анимация шайбы</span></label>
        <div class="ice-transparency">
          <label for="ice-transparency">Прозрачность карточек</label>
          <output for="ice-transparency">50%</output>
          <input id="ice-transparency" type="range" min="0" max="70" step="5" value="50" aria-valuetext="50%">
          <button type="button" data-ice-reset-fill>Сбросить</button>
        </div>""")


@dataclass
class _CentreView:
    source: object
    route: object
    zone: object
    stage: object
    early: object
    ready: object

    def announce(self, game):
        names = [side_name(game, s) if game.get(s + "_identity") else club_name_for_card(game, s) for s in ("home", "away")]
        self.early.html(f'<header class="ice-match-preview" data-game-id="{game["game_id"]}">'
                   f'<h1>{escape(" — ".join(names))}</h1><p role="status">Загружаем прогноз…</p></header>')

    def display(self, entry, summary, pin, error):
        game_id = entry["row"]["game_id"]
        release_id = (summary or {}).get("release_id")
        with self.stage:
            mount(f"match:{game_id}")
            with st.container(key="ice_match_content_" + str(game_id) + "_" + (pin or release_id or mode)):
                requested = self.route.player if game_id == self.route.game else None
                render_centre(self.source, entry, summary, pin, self.zone, forecast_error=error, requested=requested)
        self.early.empty()
        ss.ice_displayed_match = (game_id, pin or release_id)
        with self.ready.container():
            mark_ready(game_id, pin or release_id)

    def show_model(self, updated_at):
        with self.stage:
            mount("model")
            model_overview(self.source, updated_at, self.zone)


def show_centre(about_page=False):
    ss.ice_route = urlsplit(st.context.url).path.rstrip("/").rsplit("/", 1)[-1]
    source = ss.get("ice_source")
    if source is None or source.mode != mode:
        try:
            source = ss.ice_source = Source(mode, api_url=api_url)
        except ValueError as exc:
            raise SourceError("CONNECTION") from exc
    params = {name: st.query_params.get_all(name) for name in st.query_params}
    if about_page:
        if any(name in params for name in GAME_KEYS):
            ss.setdefault("ice_pending_match", params)
        if "ice_pending_match" in ss:
            st.switch_page(match)
    if "ice_pending_match" in ss:
        st.query_params.from_dict(ss.pop("ice_pending_match"))
        params = {name: st.query_params.get_all(name) for name in st.query_params}
    route = parse_route(params)
    game_id, bad_link = route.game, route.error
    version = None
    if game_id and route.player != (0, False):
        canonical = match_params(game_id, route.player)
        if params != {name: [value] for name, value in canonical.items()}:
            st.query_params.from_dict(canonical)
    elif "forecast_version" in params:
        del st.query_params["forecast_version"]
    zone = local_zone()

    with st.container(key="ice_centre_nav", horizontal=True, vertical_alignment="center"):
        st.html('<a class="ice-wordmark" href="/" target="_self" aria-label="ICE / EDGE · Календарь">ICE <i>/</i> EDGE</a>')
        settings()
        st.html('<button class="ice-drawer-button" data-ice-open-drawer aria-expanded="false" '
                'aria-controls="ice-match-sidebar" type="button">Матчи</button>')
    with st.container(key="ice_drawer_controller"):
        st.html('<div class="ice-drawer-backdrop" data-ice-drawer-backdrop hidden></div>')
        drawer_component()(key="ice_edge_drawer", isolate_styles=False)
    st.html('<div class="ice-navigation-status" role="status">Загружаем прогноз…</div>')

    early = st.empty()
    stage = st.container(key="ice_edge_main")
    ready = st.empty()

    view = _CentreView(source, route, zone, stage, early, ready)

    with st.sidebar:
        st.html('<div class="ice-sidebar-top"><span class="ice-wordmark">ICE <i>/</i> EDGE</span>'
                + theme_picker("drawer") +
                '<button type="button" data-ice-close-drawer class="ice-drawer-close" '
                'aria-label="Закрыть список матчей">×</button></div>')
        render_match = not (bad_link or about_page)
        entry, summary, _, updated_at, _, game_id, version = render_match_list(
            source, None if bad_link else game_id, None if bad_link else version,
            lambda picked, pin, pid, opened: select_game(picked, pin, pid, opened, about_page), zone,
            announce=view.announce if render_match else None, display=view.display if render_match else None,
            show_model=view.show_model if about_page else None, allow_default=not bad_link)
        with st.container(key="ice_board_footer"):
            opened = False
            if about_page:
                if st.button("К календарю", width="stretch", icon=":material/arrow_back:", key="ice_board_return"):
                    st.switch_page(calendar)
            else:
                opened = st.button("О модели", width="stretch", icon=":material/info:", key="ice_board_about")
    if opened:
        game = entry["row"] if render_match and entry else None
        about_dialog(source, updated_at, zone, game, summary)
    selected = entry["row"]["game_id"] if entry else None
    displayed_version = (summary or {}).get("release_id")
    ss.ice_displayed_match = (selected, version or displayed_version)
    if entry and render_match:
        return
    if about_page:
        with ready.container():
            mark_ready(game_id or selected, version or displayed_version)
        return
    with stage:
        mount(f"match:{selected}" if selected else "calendar")
        with st.container(key="ice_match_content_" + str(selected) + "_" + (version or displayed_version or mode)):
            if bad_link:
                st.warning(bad_link)
                st.html('<a class="ice-calendar-link" target="_self" href="/">К календарю</a>')
            elif game_id and game_id != selected:
                st.info("Матч отсутствует в загруженном календаре.")
            else:
                st.title("Календарь матчей")
                st.info("Выберите матч в календаре.")
    with ready.container():
        mark_ready(game_id or selected, version or displayed_version)


def mark_ready(gid, version):
    safe_version = version if version and re.fullmatch(r"[a-f0-9]{64}", version) else ""
    st.html(f'<i hidden class="ice-navigation-complete" data-game="{gid or ""}" data-version="{safe_version}" '
            f'data-source="{mode}" data-build="{BUILD}" data-source-sha256="{source_sha}" data-render="{uuid4().hex}" '
            f'data-date-epoch="{ss.get("ice_board_date_epoch", "")}" '
            f'data-date-sequence="{ss.get("ice_board_date_ack", 0)}"></i>')


calendar = st.Page(show_centre, title="Календарь", default=True)
match = st.Page(lambda: show_centre(), title="Матч", url_path="match")
about = st.Page(lambda: show_centre(about_page=True), title="О модели", url_path="model")
try:
    st.navigation([calendar, match, about], position="hidden").run()
except (SourceError, SyncError) as exc:
    st.warning(str(exc) if isinstance(exc, SourceError) else "Не удалось загрузить опубликованные результаты.")
    if st.button("Повторить", icon=":material/refresh:"):
        if source := ss.get("ice_source"):
            source.clear()
        st.rerun()
    raw_id = st.query_params.get("game_id", "")
    mark_ready(int(raw_id) if re.fullmatch(r"[1-9][0-9]{9}", raw_id) else None, None)
