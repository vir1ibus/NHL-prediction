function scrollOwner(node) {
  for (let ancestor = node.parentElement; ancestor; ancestor = ancestor.parentElement) {
    // Меню и карточка игрока могут временно заблокировать прокрутку
    if (ancestor.dataset.testid === "stMain") return ancestor;
    if (/^(auto|scroll|overlay)$/.test(getComputedStyle(ancestor).overflowY)) return ancestor;
  }
  return document.scrollingElement;
}

const RINK_REGISTRY = Symbol.for("ice_edge.decorative_rink.v1");
function registry() {
  if (!window[RINK_REGISTRY]) {
    const bytes = crypto.getRandomValues(new Uint32Array(4));
    window[RINK_REGISTRY] = {loadId:Array.from(bytes, n => n.toString(16)).join("-"),
      screens:new Map(), active:null, mounts:0, cleanups:0};
  }
  return window[RINK_REGISTRY];
}

export default function renderRink({parentElement, data}) {
  const svg = parentElement.querySelector(".ice-edge-rink");
  if (!svg) return;
  const work = svg.closest(".st-key-ice_edge_main");
  const scroll = work && scrollOwner(work);
  if (!work || !scroll || !window.ResizeObserver) {
    svg.dataset.mode = "static-fallback";
    return;
  }

  const book = registry();
  if (book.active) book.active.cleanup();
  const key = data.screen;
  if (!book.screens.has(key)) {
    book.screens.set(key, {route:makeRoute(), progress:0, shot:"NOT_STARTED", shots:0, shotStart:0});
  }
  const state = book.screens.get(key);
  const {route} = state;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const prefs = document.documentElement.dataset;
  if (!prefs.iceMotion) {
    try { prefs.iceMotion = localStorage.getItem("ice-edge:motion:v1") === "off" ? "off" : "on"; } catch {}
  }
  const permitsMotion = () => data.motion && prefs.iceMotion !== "off" && !reduced.matches;
  const geometry = svg.querySelector('[data-ice="geometry"]');
  const markers = svg.querySelector('[data-ice="markers"]');
  markers.replaceChildren(...route.points.map(([x,y]) => {
    const circle = document.createElementNS(svg.namespaceURI, "circle");
    circle.setAttribute("cx", x);
    circle.setAttribute("cy", y);
    circle.setAttribute("r", "5");
    return circle;
  }));
  const goal = svg.querySelector('[data-ice="goal"]');
  const puck = svg.querySelector('[data-ice="puck"]');
  const trace = svg.querySelector('[data-ice="trail"]');
  const events = new AbortController();
  const listen = (node, event, fn, passive=true) =>
    node.addEventListener(event, fn, {signal:events.signal, passive, capture:true});
  const docScroll = scroll === document.scrollingElement;
  const surface = docScroll ? document : scroll;
  const span = () => Math.max(0, scroll.scrollHeight - scroll.clientHeight);
  let lastTop = scroll.scrollTop;
  let frame = null, shotFraction = 0, disposed = false;
  let lastLayout = "";
  function paint() {
    const still = !permitsMotion();
    let path = passPosition(route, state.progress);
    const atGoal = !still && state.progress >= .9999;
    if (atGoal && state.shot === "IN_PROGRESS") {
      path = [route.points.at(-1), shotPosition(route, shotFraction)];
    } else if (atGoal && state.shot === "DONE") {
      path = [route.points.at(-1), route.target];
    }
    goal.dataset.lit = String(atGoal && (state.shot === "DONE" || shotFraction >= .92));
    const point = path.at(-1);
    puck.style.visibility = still ? "hidden" : "";
    trace.style.visibility = still ? "hidden" : "";
    puck.setAttribute("transform", "translate("+point.join(" ")+")");
    trace.setAttribute("d", "M"+shortTrail(path).map(p => p.join(",")).join("L"));
    svg.dataset.mode = still ? "reduced" : "interactive";
    svg.dataset.progress = String(state.progress);
    svg.dataset.shot = state.shot;
    svg.dataset.shotCount = String(state.shots);
    svg.dataset.framePending = String(frame !== null);
  }
  function endFlight() {
    if (frame !== null) cancelAnimationFrame(frame);
    frame = null;
    if (state.shot === "IN_PROGRESS") state.shot = "DONE";
  }
  function tick(now) {
    frame = null;
    if (disposed) return;
    shotFraction = clip((now - state.shotStart) / (route.style === "slap" ? 250 : 380));
    if (!permitsMotion() || shotFraction >= 1) endFlight();
    else frame = requestAnimationFrame(tick);
    paint();
  }
  function startShot() {
    if (state.shot !== "NOT_STARTED" || !permitsMotion()) return;
    state.shot = "IN_PROGRESS";
    state.shots++;
    state.shotStart = performance.now();
    shotFraction = 0;
    frame = requestAnimationFrame(tick);
  }
  function layout() {
    const bounds = work.getBoundingClientRect();
    const width = Math.max(1, bounds.width);
    const mobileNav = document.querySelector(".st-key-ice_centre_nav, .st-key-ice_edge_mobile_nav");
    const navBottom = mobileNav ? Math.max(0, mobileNav.getBoundingClientRect().bottom) : 0;
    const header = document.querySelector('[data-testid="stHeader"]');
    const top = Math.max(header ? header.getBoundingClientRect().height : 0,
                         Math.min(navBottom, innerHeight*.25));
    const height = Math.max(1, (docScroll ? innerHeight : scroll.clientHeight)-top);
    const wide = width >= 720 && width >= height;
    const signature = [bounds.left,width,height,span(),wide].join("/");
    if (signature === lastLayout) return;
    lastLayout = signature;
    const rinkWidth = wide ? width : Math.min(width, 460);
    const rinkHeight = Math.min(innerHeight*(wide ? .80 : innerWidth <= 680 ? .73 : .76),
                                height, rinkWidth*(wide ? 300/474 : 474/300));
    const offset = (height-rinkHeight)/2;
    Object.assign(svg.style, {left:(bounds.left+(width-rinkWidth)/2)+"px", top:(top+offset)+"px",
                               width:rinkWidth+"px", height:rinkHeight+"px"});
    svg.dataset.orientation = wide ? "landscape" : "portrait";
    svg.setAttribute("viewBox", wide ? "0 0 474 300" : "0 0 300 474");
    geometry.setAttribute("transform", wide ? "translate(474 0) rotate(90)" : "");
    paint();
  }
  function onScroll(){
    const length = span(), top = scroll.scrollTop;
    const delta = top-lastTop;
    lastTop = top;
    if (!permitsMotion() || length<=2) return;
    state.progress=clip(top/length);
    if (delta>0 && length-top<=2) {state.progress=1;startShot();}
    paint();
  }
  listen(surface, "scroll", e => {
    if (e.target===scroll || (docScroll && e.target===document)) onScroll();
  });
  function updateMotion() {
    if (!permitsMotion()) endFlight();
    paint();
  }
  listen(reduced, "change", updateMotion);
  listen(document, "ice-motion-change", updateMotion);
  const observer = new ResizeObserver(layout);
  observer.observe(work);
  observer.observe(scroll);
  listen(window, "resize", layout);
  svg.dataset.load = book.loadId;
  svg.dataset.screen = key;
  // По номеру матча также проверяем отображение архивных данных
  svg.dataset.game = key.replace(/^match:(\d+)$/, "$1");
  svg.dataset.route = JSON.stringify([route.points, route.target, route.style]);
  svg.dataset.scrollOwner = scroll.dataset.testid || scroll.tagName;
  book.mounts++;
  function cleanup() {
    if (disposed) return;
    disposed=true;
    if (frame !== null) cancelAnimationFrame(frame);
    frame = null;
    events.abort(); observer.disconnect();
    if (book.active?.cleanup === cleanup) book.active=null;
    book.cleanups++;
  }
  book.active = {key, cleanup};
  layout();
  if (state.shot === "IN_PROGRESS") tick(performance.now());
  else paint();
  return cleanup;
}
