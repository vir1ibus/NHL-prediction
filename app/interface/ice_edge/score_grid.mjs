const mounted = new WeakMap();
const exactNumber = new Intl.NumberFormat("ru-RU", {useGrouping: false, maximumSignificantDigits: 4});
const shortNumber = new Intl.NumberFormat("ru-RU", {useGrouping: false, maximumFractionDigits: 1});

function exactPercent(value) {
  return value > 0 && value < .00001 ? "<0,001%" : `${exactNumber.format(100 * value)}%`;
}

function shortPercent(value) {
  return value > 0 && value < .001 ? "<0,1%" : `${shortNumber.format(100 * value)}%`;
}

function element(tag, name, text) {
  const node = document.createElement(tag);
  if (name) node.className = name;
  if (text) node.textContent = text;
  return node;
}

function createGrid(data) {
  const maximum = [data.matrix.length - 1, data.matrix[0].length - 1];
  const initial = data.mode;
  const root = element("section", "ice-score-grid");
  root.dataset.release = data.release;
  const heading = element("h2", "", "Точный счёт · 60 минут");
  heading.id = `${data.identity}-heading`;
  root.setAttribute("aria-labelledby", heading.id);
  const toggle = element("button", "ice-score-toggle");
  toggle.type = "button";
  const header = element("header", "ice-score-header");
  header.append(heading, toggle);

  const body = element("div", "ice-score-body");
  const axes = element("p", "ice-score-axes");
  axes.append(element("span", "", `Строки · голы хозяев · ${data.names[0]}`),
    element("span", "", `Столбцы · голы гостей · ${data.names[1]}`));
  const scroll = element("div", "ice-score-scroll");
  scroll.id = `${data.identity}-table`;
  toggle.setAttribute("aria-controls", scroll.id);
  const table = element("table", "ice-score-table");
  table.setAttribute("aria-labelledby", heading.id);
  const columnHeads = table.createTHead();
  const scoreRows = table.createTBody();
  scroll.append(table);

  const controls = element("div", "ice-score-controls");
  const inputs = ["Хозяева", "Гости"].map((name, i) => {
    const label = element("label", "", name);
    const input = element("input");
    Object.assign(input, {type: "number", min: "0", max: String(maximum[i]), step: "1", inputMode: "numeric",
      required: true, value: initial ? String(initial[i]) : "", id: `${data.identity}-goals-${i}`});
    label.append(input);
    controls.append(label);
    return input;
  });
  const result = element("output", "ice-score-result");
  result.setAttribute("for", inputs.map(input => input.id).join(" "));
  result.setAttribute("aria-live", "polite");
  result.setAttribute("aria-atomic", "true");
  controls.append(result);
  const notes = element("div", "ice-score-notes");
  const outside = element("span", "ice-score-outside");
  notes.append(outside);
  body.append(axes, scroll, controls, notes);
  root.append(header, body);

  const probabilityScale = data.matrix.reduce((peak, row) => Math.max(peak, ...row), 0);
  let expanded = false;
  let selected = initial;
  let current = null;
  let tabStop = null;
  let cells = [];

  function setTabStop(button) {
    if (tabStop) tabStop.tabIndex = -1;
    tabStop = button;
    if (tabStop) tabStop.tabIndex = 0;
  }

  function showSelection() {
    current?.setAttribute("aria-pressed", "false");
    current = selected ? cells[selected[0]]?.[selected[1]] : null;
    current?.setAttribute("aria-pressed", "true");
    setTabStop(current ?? cells[0]?.[0]);
    const text = selected
      ? `${selected[0]}:${selected[1]} — ${exactPercent(data.matrix[selected[0]][selected[1]])}`
      : "—";
    if (result.textContent !== text) result.textContent = text;
  }

  function updateInputs(home, away) {
    selected = [home, away];
    inputs[0].value = String(home);
    inputs[1].value = String(away);
    showSelection();
  }

  function axisNumber(tag, axis, text) {
    const label = element(tag, "", text);
    label.scope = axis;
    return label;
  }

  function drawWindow() {
    const view = expanded ? data.expanded : data.compact;
    const columns = element("tr");
    columns.append(element("td"));
    for (let away = 0; away <= view.away; away++) columns.append(axisNumber("th", "col", String(away)));
    columnHeads.replaceChildren(columns);
    const rows = document.createDocumentFragment();
    cells = [];
    for (let home = 0; home <= view.home; home++) {
      const row = element("tr");
      row.append(axisNumber("th", "row", String(home)));
      const buttons = [];
      for (let away = 0; away <= view.away; away++) {
        const probability = data.matrix[home][away];
        const fact = data.fact?.[0] === home && data.fact?.[1] === away;
        const button = element("button", "ice-score-cell");
        button.type = "button";
        button.tabIndex = -1;
        button.dataset.home = String(home);
        button.dataset.away = String(away);
        button.setAttribute("aria-pressed", "false");
        button.setAttribute("aria-label", `${home}:${away} — ${exactPercent(probability)}${fact ? ", факт за 60 минут" : ""}`);
        const label = element("span", "ice-score-cell-probability", shortPercent(probability));
        label.setAttribute("aria-hidden", "true");
        button.append(label);
        if (fact) button.dataset.fact = "true";
        const tint = probabilityScale ? 46 * Math.sqrt(probability / probabilityScale) : 0;
        button.style.setProperty("--score-fill", `${tint.toFixed(2)}%`);
        const td = row.insertCell();
        td.append(button);
        buttons.push(button);
      }
      cells.push(buttons);
      rows.append(row);
    }
    scoreRows.replaceChildren(rows);
    table.style.setProperty("--score-columns", String(view.away + 1));
    outside.hidden = !(view.hidden > 0 && view.hidden >= data.hidden_notice);
    notes.hidden = outside.hidden && !data.fact;
    outside.textContent = outside.hidden ? "" : `За пределами сетки · ${shortPercent(view.hidden)}`;
    showSelection();
  }

  function setExpanded(value, focus) {
    expanded = value;
    root.dataset.expanded = String(value);
    toggle.setAttribute("aria-expanded", String(value));
    toggle.textContent = value ? "Свернуть" : "Развернуть сетку";
    if (value && document.documentElement.dataset.iceDrawer === "open") {
      document.dispatchEvent(new Event("ice-close-drawer"));
    }
    drawWindow();
    if (focus) toggle.focus({preventScroll: true});
  }

  toggle.addEventListener("click", () => setExpanded(!expanded, true));
  for (const input of inputs) input.addEventListener("input", () => {
    selected = inputs.every(field => field.validity.valid) ? inputs.map(field => field.valueAsNumber) : null;
    showSelection();
  });
  table.addEventListener("click", event => {
    const button = event.target.closest(".ice-score-cell");
    if (button) updateInputs(Number(button.dataset.home), Number(button.dataset.away));
  });
  table.addEventListener("focusin", event => {
    if (event.target.matches(".ice-score-cell")) setTabStop(event.target);
  });
  const movement = new Map([["ArrowUp", [-1, 0]], ["ArrowDown", [1, 0]], ["ArrowLeft", [0, -1]], ["ArrowRight", [0, 1]]]);
  table.addEventListener("keydown", event => {
    const delta = movement.get(event.key);
    if (!delta || !event.target.matches(".ice-score-cell")) return;
    event.preventDefault();
    const home = Number(event.target.dataset.home) + delta[0];
    const away = Number(event.target.dataset.away) + delta[1];
    cells[home]?.[away]?.focus();
  });
  function syncFact(updated) {
    data.fact = updated.fact;
    data.compact = updated.compact;
    data.expanded = updated.expanded;
    notes.querySelector(".ice-score-fact")?.remove();
    if (data.fact) notes.prepend(element("span", "ice-score-fact", `Факт за 60 минут · ${data.fact.join(":")}`));
    toggle.hidden = data.compact.home === data.expanded.home && data.compact.away === data.expanded.away;
    setExpanded(expanded && !toggle.hidden, false);
  }

  syncFact(data);
  return {root, identity: data.identity, fact: data.fact?.join(":"), syncFact,
    collapse: focus => { if (expanded) setExpanded(false, focus); }, isExpanded: () => expanded};
}

export default function mountScoreGrid({parentElement, data}) {
  let view = mounted.get(parentElement);
  if (!view || view.identity !== data.identity) {
    view = createGrid(data);
    mounted.set(parentElement, view);
    parentElement.replaceChildren(view.root);
  } else {
    const fact = data.fact?.join(":");
    if (fact !== view.fact) { view.syncFact(data); view.fact = fact; }
    if (!parentElement.contains(view.root)) parentElement.replaceChildren(view.root);
  }

  const controller = new AbortController();
  const options = {signal: controller.signal};
  document.addEventListener("ice-drawer-opened", () => view.collapse(false), options);
  view.root.addEventListener("keydown", event => {
    if (event.key === "Escape" && view.isExpanded()) {
      event.preventDefault();
      view.collapse(true);
    }
  }, options);
  return () => controller.abort();
}
