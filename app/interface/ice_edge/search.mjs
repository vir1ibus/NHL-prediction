const playerPickers = new WeakMap();

function createPicker(parent, kind) {
  const team = kind === "club";
  const root = document.createElement("div");
  root.className = "ice-board-player-picker";
  root.innerHTML = `
    <div class="ice-board-player-input">
      <span class="ice-board-player-icon" aria-hidden="true"></span>
      <input type="text" role="combobox" aria-autocomplete="list"
             aria-expanded="false" maxlength="100" autocomplete="off" spellcheck="false">
      <button type="button" hidden>×</button>
    </div>
    <div class="ice-board-player-popup" hidden>
      <ul role="listbox" hidden></ul>
      <p role="status" hidden></p>
    </div>`;
  root.dataset.filter = kind;
  parent.append(root);
  const input = root.querySelector("input");
  const button = root.querySelector("button");
  const popup = root.querySelector(".ice-board-player-popup");
  const list = root.querySelector("ul");
  const status = root.querySelector("p");
  input.setAttribute("aria-label",team ? "Команда" : "Игрок");
  button.setAttribute("aria-label",team ? "Очистить команду" : "Очистить игрока");
  list.setAttribute("aria-label",team ? "Команды" : "Игроки");
  list.id = "ice-" + kind + "-" + Math.random().toString(36).slice(2);
  input.setAttribute("aria-controls", list.id);

  let data, send, timer, clearing=false;
  let choices = [], active = -1, opened = false, pending = "", confirm = "";
  const term = () => input.value.replace(/\s*\d+(?:[.,]\d+)?\s*%\s*$/u, "").trim();

  function showActive(index, scroll = false) {
    active = index;
    for (const [i, option] of Array.from(list.children).entries()) {
      option.setAttribute("aria-selected", String(i === active));
    }
    const option = list.children[active];
    if (option) {
      input.setAttribute("aria-activedescendant", option.id);
      if (scroll) option.scrollIntoView({block:"nearest"});
    } else {
      input.removeAttribute("aria-activedescendant");
    }
  }

  function draw() {
    const query = term();
    const ready = data.query === query;
    popup.hidden = !opened || !query;
    choices = !popup.hidden && ready ? data.options : [];
    list.replaceChildren(...choices.map((choice, index) => {
      const option = document.createElement("li");
      option.id = list.id + "-" + index;
      option.setAttribute("role", "option");
      const name = document.createElement("strong");
      const detail = document.createElement("span");
      option.dataset.id = choice.id;
      name.textContent = choice.name;
      detail.textContent = choice.detail;
      option.append(name, detail);
      option.addEventListener("click", () => choose(choice));
      return option;
    }));
    showActive(choices.length ? Math.min(active, choices.length - 1) : -1);
    list.hidden = choices.length === 0;
    status.hidden = popup.hidden || !list.hidden;
    status.textContent = status.hidden ? ""  : ready ? data.status : "Ищем…";
    input.setAttribute("aria-expanded", String(!list.hidden));
    button.hidden = !input.value || data.offline;
    root.toggleAttribute("data-looking-up", Boolean(pending || opened));
  }

  function choose(choice) {
    const query = term();
    clearTimeout(timer);
    opened = false;
    pending = confirm = "";
    input.value = choice.name;
    draw();
    document.dispatchEvent(new CustomEvent("ice-commit-filter"));
    send({kind:"select", id:choice.id, query, epoch:data.epoch});
  }

  function clear() {
    clearTimeout(timer);
    opened = false;
    pending = confirm = "";
    input.value = "";
    draw();
    input.focus();
    if (data.value) {
      clearing=true;
      document.dispatchEvent(new CustomEvent("ice-commit-filter"));
      send({kind:"clear", epoch:data.epoch});
    }
  }

  function search(query) {
    if (!query || query !== term() || query === pending || query === data.query) return;
    pending = query;
    draw();
    send({kind:"query", query, epoch:data.epoch});
  }

  function edit() {
    clearTimeout(timer);
    confirm = "";
    if (!input.value.trim() && data.value) {clear(); return;}
    opened = Boolean(term());
    active = -1;
    draw();
    timer = setTimeout(() => search(term()), team ? 80 : 180);
  }

  function close() {
    clearTimeout(timer);
    opened = false;
    confirm = "";
    input.value = clearing ? "" : data.value;
    draw();
  }

  input.addEventListener("input", event => {if (!event.isComposing) edit();});
  input.addEventListener("compositionend", edit);
  input.addEventListener("focus", () => {if (input.value && input.value !== data.value) edit();});
  input.addEventListener("keydown", event => {
    if (event.isComposing) return;
    if (event.key === "Escape" && opened) {
      event.preventDefault();
      event.stopPropagation();
      close();
    } else if (event.key === "Enter" && term()) {
      event.preventDefault();
      opened = true;
      if (choices.length) choose(choices[Math.max(0, active)]);
      else {
        clearTimeout(timer);
        confirm = term();
        draw();
        if (choices.length) choose(choices[0]);
        else search(confirm);
      }
    } else if (choices.length && (event.key === "ArrowDown" || event.key === "ArrowUp")) {
      event.preventDefault();
      const step = event.key === "ArrowDown" ? 1 : -1;
      showActive(active < 0 && step < 0 ? choices.length - 1 : Math.max(0, Math.min(active + step, choices.length - 1)), true);
    }
  });
  root.addEventListener("focusout", () => {
    setTimeout(() => {if (!root.matches(":focus-within")) close();}, 0);
  });
  list.addEventListener("mousedown", event => event.preventDefault());
  button.addEventListener("click", clear);

  return {
    root,
    update(next, notify) {
      send = notify;
      const retry=clearing && !next.value && input===document.activeElement && term();
      if (!data || next.epoch !== data.epoch || next.value !== data.value) {
        clearTimeout(timer);
        input.value = retry || next.value;
        clearing=false;
        opened = false;
        pending = confirm = "";
      }
      data = next;
      if(retry)edit();
      input.disabled = data.offline;
      input.placeholder = data.offline ? "Поиск игрока недоступен" : team ? "Команда" : "Игрок";
      if (data.query === pending) pending = "";
      draw();
      if (confirm && confirm === term() && data.query === confirm) {
        confirm = "";
        if (choices.length) choose(choices[0]);
      }
    }
  };
}

export default function calendarPlayerSearch({parentElement, data, setTriggerValue}) {
  let view = playerPickers.get(parentElement);
  if (!view || !parentElement.contains(view.root)) {
    view = createPicker(parentElement, data.kind);
    playerPickers.set(parentElement, view);
  }
  view.update(data, action => setTriggerValue("action", action));
}
