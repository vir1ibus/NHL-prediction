function watchMatchNavigation(events) {
  const root = document.documentElement;
  const state = window[Symbol.for("ice-edge.navigation")] ||= {};
  const marker = () => [...document.querySelectorAll(".ice-navigation-complete")].findLast(
    node => !node.closest('[data-stale="true"]'));
  const main = () => document.querySelector('[data-testid="stMain"]');
  const list = () => document.querySelector(".st-key-ice_board_scroll");
  let frame;
  function begin(id = null, version = null, source = null, date = null) {
    state.pending = {id, version, source, date, previous: marker()?.dataset.render};
    root.dataset.iceLoading = "true";
    document.querySelectorAll(".ice-match-preview").forEach(n => {n.hidden = true;});
  }
  function check() {
    frame = undefined;
    const script = document.querySelector('[data-testid="stApp"]')?.dataset.testScriptState;
    const enabled = script === "notRunning" && Boolean(marker());
    for (const control of document.querySelectorAll('.st-key-ice_match_tabs')) {
      const disabled = !enabled || !!control.closest('[data-stale="true"]');
      if (control.inert !== disabled) control.inert = disabled;
      if (disabled) control.setAttribute("aria-disabled", "true");
      else control.removeAttribute("aria-disabled");
    }
    const pending = state.pending;
    if (!pending) return;
    const preview = document.querySelector(".ice-match-preview");
    if (preview) preview.hidden = !!(pending.id && String(pending.id) !== preview.dataset.gameId);
    const result = marker();
    if (!result || result.closest('[data-stale="true"]')) return;
    const {game, version, source, render} = result.dataset;
    if (pending.date && (pending.date.epoch !== result.dataset.dateEpoch ||
        pending.date.sequence > Number(result.dataset.dateSequence))) return;
    if (render === pending.previous || (pending.id !== null && String(pending.id) !== game) ||
        (pending.version && pending.version !== version) || (pending.source && pending.source !== source)) return;
    delete root.dataset.iceLoading;
    delete state.pending;
    if (source === "live" && state.restore) {
      const {top, sidebar} = state.restore;
      main()?.scrollTo({top}); list()?.scrollTo({top:sidebar});
      delete state.restore;
    }
  }
  const observer = new MutationObserver(() => {
    if (frame === undefined) frame = requestAnimationFrame(check);
  });
  observer.observe(document.body, {subtree:true, childList:true, attributes:true,
    attributeFilter:["data-render","data-game","data-version","data-source","data-test-script-state","data-stale","data-looking-up"]});
  document.addEventListener("ice-request-match", e => begin(e.detail.id, e.detail.version), events);
  document.addEventListener("ice-commit-filter", e => begin(null, null, null, e.detail), events);
  document.addEventListener("click", e => {
    if (e.target.closest(".st-key-ice_board_demo button")) {
      const inDemo = !!document.querySelector(".ice-demo-label");
      if (!inDemo) state.liveScroll = {top:main()?.scrollTop || 0, sidebar:list()?.scrollTop || 0};
      else state.restore = state.liveScroll;
      begin(null, null, inDemo ? "live" : "offline");
    } else if (e.target.closest(".st-key-ice_board_section_widget button,.st-key-ice_board_reset button,.st-key-ice_board_other button,.st-key-ice_board_today button")) {
      begin();
    }
  }, events);
  function showScreen(game, players, player) {
    if (!game || state.pending) return;
    const url = new URL(location.href);
    url.search = "";
    url.searchParams.set("game_id", game);
    if (player) url.searchParams.set("player_id", player);
    else if (players) url.searchParams.set("tab", "players");
    if (url.href === location.href) return;
    const current = {...history.state, iceScreen: true};
    history.replaceState(current, "");
    history.pushState(current, "", url);
  }
  document.addEventListener("click", event => {
    const button = event.target.closest(".st-key-ice_match_tabs button");
    if (!button || button.disabled || button.closest("[inert]")) return;
    const players = button.textContent.trim() === "Игроки";
    if (players && document.querySelector(".ice-player-panel:not([hidden])")) return;
    showScreen(marker()?.dataset.game, players);
  }, {...events, capture:true});
  document.addEventListener("ice-player-screen", event => {
    if (String(event.detail.game) === marker()?.dataset.game)
      showScreen(event.detail.game, true, event.detail.player);
  }, events);
  window.addEventListener("popstate", event => {
    if (event.state?.iceScreen) {
      event.stopImmediatePropagation();
      location.reload();
      return;
    }
    const query = new URLSearchParams(location.search);
    begin(query.get("game_id"));
  }, {...events, capture:true});
  check();
  return () => {observer.disconnect(); cancelAnimationFrame(frame);};
}

const MEDIA = "(max-width: 768px), (max-height: 500px) and (max-width: 900px)";

export default function mountDrawer() {
  const root = document.documentElement;
  const media = matchMedia(MEDIA);
  const controller = new AbortController();
  const events = {signal: controller.signal};
  const stopNavigation = watchMatchNavigation(events);
  const sidebar = () => document.querySelector('[data-testid="stSidebar"]');
  const button = () => document.querySelector("[data-ice-open-drawer]");
  const backdrop = () => document.querySelector("[data-ice-drawer-backdrop]");
  let opened = root.dataset.iceDrawer === "open" && media.matches;

  function apply(focus) {
    root.dataset.iceDrawer = opened ? "open" : "closed";
    button()?.setAttribute("aria-expanded", String(opened));
    const menu = sidebar();
    if (menu) {
      menu.id = "ice-match-sidebar";
      if (opened) {
        menu.setAttribute("role", "dialog");
        menu.setAttribute("aria-modal", "true");
        menu.setAttribute("aria-label", "Матчи");
      } else {
        menu.removeAttribute("role");
        menu.removeAttribute("aria-modal");
      }
    }
    const shade = backdrop();
    if (shade) shade.hidden = !opened;
    if (focus) {
      const target = opened ? menu?.querySelector("[data-ice-close-drawer]") : button();
      target?.focus({preventScroll: true});
    }
  }

  function close(focus = true) {
    if (!opened) return;
    opened = false;
    apply(focus);
  }

  document.addEventListener("click", event => {
    if (event.target.closest?.("[data-ice-open-drawer]")) {
      if (!media.matches) return;
      opened = true;
      apply(true);
      document.dispatchEvent(new Event("ice-drawer-opened"));
    } else if (event.target.closest?.("[data-ice-close-drawer], [data-ice-drawer-backdrop]")) {
      close();
    } else if (event.target.closest?.(".st-key-ice_board_about button, .st-key-ice_board_demo button")) {
      close(false);
    }
  }, events);
  document.addEventListener("ice-close-drawer", () => close(), events);
  document.addEventListener("keydown", event => {
    if (!opened || !media.matches) return;
    if (event.key === "Escape" && !event.target.closest?.('[role="listbox"], [role="combobox"][aria-expanded="true"]')) {
      event.preventDefault();
      close();
    }
    if (event.key === "Tab" && sidebar()?.contains(document.activeElement)) {
      const available = Array.from(sidebar().querySelectorAll('button,a[href],input,[tabindex="0"]'))
        .filter(element => !element.disabled && element.getClientRects().length > 0);
      if (!available.length) return;
      const endpoint = event.shiftKey ? available[0] : available.at(-1);
      if (document.activeElement === endpoint) {
        event.preventDefault();
        (event.shiftKey ? available.at(-1) : available[0]).focus();
      }
    }
  }, events);
  media.addEventListener("change", () => close(false), events);
  apply(false);
  return () => {controller.abort(); stopNavigation();};
}
