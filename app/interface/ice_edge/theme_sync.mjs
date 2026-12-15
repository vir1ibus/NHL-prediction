export default function mountTheme() {
  const root = document.documentElement;
  const media = matchMedia("(prefers-color-scheme: dark)");
  const path = location.pathname.replace(/\/(?:match|model)\/?$/, "/").replace(/\/?$/, "/");
  const key = "ice-edge:theme:v1:" + path;
  const allowed = ["system", "light", "dark"];
  const controller = new AbortController();
  const events = {signal:controller.signal};
  const motionKey = "ice-edge:motion:v1";
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  let motion = root.dataset.iceMotion !== "off";
  try { motion = localStorage.getItem(motionKey) !== "off"; } catch {}
  function syncMotion() {
    const input = document.getElementById("ice-motion");
    if (input) {
      input.checked = motion && !reduced.matches;
      input.disabled = reduced.matches;
      input.title = reduced.matches ? "Анимация отключена в настройках устройства" : "";
    }
  }
  function applyMotion() {
    root.dataset.iceMotion = motion ? "on" : "off";
    syncMotion();
    document.dispatchEvent(new Event("ice-motion-change"));
  }
  document.addEventListener("change", e => {
    if (e.target.id !== "ice-motion") return;
    motion = e.target.checked;
    applyMotion();
    try { localStorage.setItem(motionKey, root.dataset.iceMotion); } catch {}
  },events);
  reduced.addEventListener("change",syncMotion,events);
  applyMotion();
  const fillKey = "ice-edge:card-transparency:v1";
  const valid = value => /^(?:0|5|[1-6][05]|70)$/.test(value ?? "");
  let transparency = root.dataset.iceTransparency ?? "50";
  try {
    const saved = localStorage.getItem(fillKey);
    transparency = valid(saved) ? saved : "50";
  } catch {}
  function syncSlider(){
    const input = document.getElementById("ice-transparency");
    if (!input) return;
    input.value = transparency;
    const percent = transparency + "%";
    input.setAttribute("aria-valuetext",percent);
    const output = input.parentElement.querySelector("output");
    if (output && output.textContent !== percent) output.textContent = percent;
  }
  function applyFill(value, save=false){
    transparency = valid(value) ? value : "50";
    root.dataset.iceTransparency = transparency;
    root.style.setProperty("--ice-card-fill",(100-Number(transparency))+"%");
    syncSlider();
    if(save) try {localStorage.setItem(fillKey,transparency);} catch {}
  }
  applyFill(transparency);
  // При открытии окна Streamlit помещает его содержимое в отдельный контейнер
  const mounted = new MutationObserver(changes=>{
    if(changes.some(c=>Array.from(c.addedNodes).some(n=>n.nodeType===1 &&
       (n.matches("#ice-motion,#ice-transparency") || n.querySelector("#ice-motion,#ice-transparency"))))) {
      syncSlider();
      syncMotion();
    }
  });
  mounted.observe(document.body,{subtree:true,childList:true});
  document.addEventListener("input",e=>{
    if(e.target.id==="ice-transparency")applyFill(e.target.value,true);
  },events);
  document.addEventListener("click",e=>{
    if(e.target.closest("[data-ice-reset-fill]"))applyFill("50",true);
  },events);
  let active = null;
  let choice = root.dataset.iceThemePreference || "system";
  try {
    const saved = localStorage.getItem(key);
    if (allowed.includes(saved)) choice = saved;
  } catch {}
  function apply() {
    root.dataset.iceTheme = choice === "system" ? (media.matches ? "dark" : "light") : choice;
    root.dataset.iceThemePreference = choice;
    for (const b of document.querySelectorAll("[data-ice-theme-choice]"))
      b.setAttribute("aria-pressed", String(b.dataset.iceThemeChoice === choice));
  }
  function close(focus = true) {
    if (!active) return;
    const trigger = active.querySelector("[data-ice-theme-trigger]");
    active.querySelector(".ice-theme-menu").hidden = true;
    trigger.setAttribute("aria-expanded", "false");
    if (focus && trigger.isConnected) trigger.focus({preventScroll:true});
    active = null;
  }
  function position() {
    if (!active) return;
    const menu = active.querySelector(".ice-theme-menu");
    const anchor = active.getBoundingClientRect();
    const area = active.closest('[data-testid="stSidebar"], [data-testid="stMain"]').getBoundingClientRect();
    const left = Math.max(4, area.left + 4, Math.min(anchor.left, area.right - menu.offsetWidth - 4, innerWidth - menu.offsetWidth - 4));
    menu.style.left = (left - anchor.left) + "px";
  }
  function open(picker) {
    close(false);
    active = picker;
    apply();
    picker.querySelector("[data-ice-theme-trigger]").setAttribute("aria-expanded", "true");
    const menu = picker.querySelector(".ice-theme-menu");
    menu.hidden = false;
    position();
    menu.querySelector('[aria-pressed="true"]')?.focus({preventScroll:true});
  }
  document.addEventListener("click", e => {
    const picker = e.target.closest(".ice-theme-picker");
    const item = e.target.closest("[data-ice-theme-choice]");
    if (item && picker === active) {
      choice = item.dataset.iceThemeChoice;
      try { localStorage.setItem(key, choice); } catch {}
      apply();
      close();
    } else if (e.target.closest("[data-ice-theme-trigger]")) {
      if (picker === active) close(); else open(picker);
    } else if (active) close();
  }, events);
  document.addEventListener("keydown", e => {
    if (active && e.key === "Escape") {
      e.preventDefault(); e.stopImmediatePropagation(); close(); return;
    }
    const picker = e.target.closest(".ice-theme-picker");
    if (!picker || !["ArrowDown", "ArrowUp"].includes(e.key)) return;
    e.preventDefault();
    if (active !== picker) { open(picker); return; }
    const items = [...picker.querySelectorAll("[data-ice-theme-choice]")];
    items[(items.indexOf(document.activeElement) + (e.key === "ArrowDown" ? 1 : -1) + items.length) % items.length].focus();
  }, {...events, capture:true});
  document.addEventListener("focusout", e => {
    if (e.relatedTarget && active?.contains(e.target) && !active.contains(e.relatedTarget)
        && e.target.matches(":focus-visible")) close(false);
  }, events);
  window.addEventListener("resize", position, events);
  window.addEventListener("storage", e => {
    if (e.key === motionKey || e.key === null) { motion = e.newValue !== "off"; applyMotion(); }
    if (e.key === key) { choice = allowed.includes(e.newValue) ? e.newValue : "system"; apply(); }
  }, events);
  document.addEventListener("ice-drawer-opened", () => close(false), events);
  media.addEventListener("change", apply, events);
  apply();
  return () => { close(false); mounted.disconnect(); controller.abort(); };
}
