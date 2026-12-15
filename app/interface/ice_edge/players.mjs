const rosterViews = new WeakMap();
const rosterGroups = {G:"Вратари", D:"Защитники", F:"Нападающие", unknown:"Позиция не указана"};
const playerMetrics = {shots:"Броски в створ", goals:"Голы", time:"Время на льду"};
const goalieMetrics = {saves:"Отражённые броски", against:"Пропущенные голы", shots:"Броски по воротам", time:"Время на льду"};
const goalieConditions = {if_start:"При старте", if_relief:"При выходе на замену"};
const metricConditions = {shots:["С учётом пропуска", "При выходе на лёд", "Если был хотя бы один бросок"], goals:["С учётом пропуска","При выходе на лёд"],
  time:["С учётом пропуска", "При выходе на лёд"]};

function node(tag, name, text) {
  const element = document.createElement(tag);
  if (name) element.className = name;
  if (text) element.textContent = text;
  return element;
}

function control(name, text, callback) {
  const button = node("button", name, text);
  button.type = "button";
  button.addEventListener("click", callback);
  return button;
}

function searchKey(value) {
  return value.normalize("NFC").toLowerCase().replace(/ё/g,"е")
    .replace(/\p{Script=Latin}/gu, c => c.normalize("NFD").replace(/\p{M}/gu,""))
    .replace(/[^\p{L}\p{N}]/gu,"");
}

function createRoster(data, send) {
  const players = new Map(data.players.map(player => [player.key, player]));
  const chips = new Map(), sides = new Map();
  let selected = data.selected;
  let visible = players.get(selected)?.side || "HOME";
  const root = node("section", "ice-rink-select");
  root.dataset.identity = data.identity;
  const search = node("div", "ice-rink-search");
  const input = node("input", "ice-player-search");
  Object.assign(input,{type:"search",placeholder:"Поиск игрока обеих команд",autocomplete:"off"});
  input.setAttribute("aria-label","Поиск игрока");
  const clear = control("ice-rink-clear","×",() => {input.value = ""; highlight(); input.focus();});
  clear.setAttribute("aria-label","Очистить поиск игрока");
  search.append(input,clear);
  const tabs = node("div","ice-rink-tabs");
  tabs.setAttribute("role","group"); tabs.setAttribute("aria-label","Команда на площадке");
  const field = node("div","ice-rink-field");
  const matches = node("p","ice-rink-message");
  matches.setAttribute("role","status");
  const launch = control("ice-rink-open-player", "Прогноз игрока", () => open(selected, launch));
  const notice = node("p","ice-rink-notice","Не удалось открыть карточку игрока. Выберите игрока в составе");
  notice.setAttribute("role","status");
  notice.hidden = true;
  root.append(notice, search, tabs, matches, launch, field);

  const panel = node("section","ice-player-panel");
  panel.hidden = true;
  panel.tabIndex = -1;
  const title = node("h2");
  title.id = data.identity + "player-title";
  panel.setAttribute("aria-labelledby",title.id);
  const identification = node("header","ice-player-card");
  const identity = node("div","ice-player-name");
  const playerName = node("span","ice-player-meta");
  const appearance = node("span","ice-player-appearance","Играл");
  appearance.hidden = true;
  identity.append(title,playerName,appearance);
  const chance = node("div","ice-player-chance");
  const probability = node("strong");
  chance.append(node("span","","Шанс выйти на лёд"),probability);
  identification.append(identity,chance,control("ice-rink-back","К площадке",back));
  const settings = node("div","ice-player-settings");
  const metrics = node("div","ice-player-options");
  metrics.setAttribute("role","group"); metrics.setAttribute("aria-label","Показатель игрока");
  const conditions = node("div","ice-player-options");
  conditions.setAttribute("role","group"); conditions.setAttribute("aria-label","Условие прогноза");
  settings.append(metrics,conditions);
  const plot = node("div","ice-player-plot");
  const goalieFacts = node("div","ice-keeper-facts");
  goalieFacts.hidden = true;
  const history=playerFive(data,query=>send(query,"history"));
  panel.append(identification,goalieFacts,settings,plot,history.root);
  root.append(panel);
  let ticket, trigger, priorLink, accepted, returnScroll, bringPlotIntoView;
  let metric = "shots";
  let goalie = false;
  const choices = {skater:{metric:"shots", conditions:{}}, goalie:{metric:"saves", condition:"if_start"}};
  let sequence = 0;
  const instance = Math.random().toString(36).slice(2);

  function setSide(side) {
    visible = side;
    for (const [label, {tab, half}] of sides) {
      tab.setAttribute("aria-pressed", String(label === visible));
      half.dataset.active = String(label === visible);
    }
  }

  function showSelected(key) {
    selected = key;
    for (const [id, chip] of chips) chip.setAttribute("aria-pressed",String(id === key));
    launch.hidden = !players.has(key);
    if (!launch.hidden) {
      const player = players.get(key);
      launch.textContent = (player.candidate ? "Кандидат · " : player.fact_only ? "Факт игрока · " : "Прогноз игрока · ") + player.name;
    }
  }

  for (const [side, club] of Object.entries(data.teams)) {
    const tab = control("ice-rink-tab",club,()=>setSide(side));
    const half = node("section","ice-rink-half");
    half.dataset.side = side; half.setAttribute("aria-label",club);
    half.append(node("h3","ice-rink-club",club));
    const deck = node("div","ice-rink-deck");
    for (const kind of (side === "HOME" ? ["G","D","F","unknown"] : ["G","F","D","unknown"])) {
      const members = data.players.filter(player => player.side === side && player.group === kind);
      if (!members.length) {
        if(kind==="G"){
          const empty=node("div","ice-rink-group");
          empty.dataset.group="G";
          empty.append(node("h4","",rosterGroups.G),node("p","ice-rink-note","Вратари пока не определены"));
          deck.append(empty);
        }
        continue;
      }
      const group = node("div","ice-rink-group");
      group.dataset.group = kind;
      group.append(node("h4","",kind === "G" && members.every(p => p.fact_only) ? "Вратари · факт" : rosterGroups[kind]));
      const grid = node("div","ice-rink-candidates");
      for (const member of members) {
        const chip = control("ice-player-choice", "", () => open(member.key, chip));
        chip.dataset.playerId = member.id;
        chip.dataset.played = String(member.played);
        const keeperChance = member.anonymous_relief ? "Выйдет на замену " + member.relief : "Шанс старта " + member.start;
        const event = member.candidate ? "Кандидат" : member.fact_only ? member.played ? "" : member.display
          : kind === "G" ? keeperChance : "шанс выйти на лёд " + member.display;
        chip.setAttribute("aria-label",[member.name, club, member.role, event, member.played ? "Играл" : ""].filter(Boolean).join(" · "));
        chip.title = [member.name,member.latin !== member.name ? member.latin : "",club,member.role].filter(Boolean).join(" · ");
        const details = node("div","ice-player-choice-info");
        if (!member.candidate && (!member.fact_only || !member.played)) details.append(node("small","",kind === "G" && !member.fact_only ? keeperChance : member.display));
        if (member.played) details.append(node("small","ice-player-appearance","Играл"));
        chip.append(node("span","",member.name), details);
        chips.set(member.key,chip);
        grid.append(chip);
      }
      group.append(grid); deck.append(group);
    }
    half.append(deck); field.append(half); tabs.append(tab);
    sides.set(side,{tab,half,club});
  }

  function highlight() {
    const querying = Boolean(input.value.trim());
    const term = searchKey(input.value);
    const tokens = input.value.trim().split(/\s+/).map(searchKey).filter(Boolean);
    const counts = {HOME:0,AWAY:0};
    for (const player of players.values()) {
      const hit = !!term && (player.search.some(value => value.includes(term))
        || tokens.every(token => player.search.some(value => value.includes(token))));
      chips.get(player.key).dataset.hit = querying ? String(hit) : "";
      counts[player.side] += Number(hit);
    }
    for (const [side, {tab,club}] of sides) tab.textContent = querying ? `${club} · ${counts[side]}` : club;
    // На узком экране найденная команда может быть на другой вкладке
    const opposite = visible === "HOME" ? "AWAY" : "HOME";
    if (!counts[visible] && counts[opposite]) setSide(opposite);
    matches.hidden = !querying || Boolean(counts.HOME + counts.AWAY);
    matches.textContent = matches.hidden ? "" : "Игроки не найдены";
    clear.hidden = !input.value;
  }

  function goalieCondition() {
    return players.get(selected).chance > 0 ? choices.goalie.condition : "if_relief";
  }

  const disabled = new Map();
  function choiceKey(){return selected+":"+metric;}
  function remember(key){
    choices.skater.conditions[choiceKey()]=key;
    try{sessionStorage.setItem("ice-condition:"+data.identity+":"+choiceKey(),key);}catch{}
  }
  function skaterCondition(){
    const member=players.get(selected);
    if(member.fact_only)return "0";
    if(!(choiceKey() in choices.skater.conditions)){
      try{
        const saved=sessionStorage.getItem("ice-condition:"+data.identity+":"+choiceKey());
        if(["0","1"].includes(saved) || metric==="shots" && saved==="2")choices.skater.conditions[choiceKey()]=saved;
      }catch{}
    }
    return choices.skater.conditions[choiceKey()] ?? (member.chance>0 && !member.fact_only &&
      !disabled.get(choiceKey())?.includes("1") ? "1":"0");
  }
  function metricControls() {
    for (const button of metrics.children) button.setAttribute("aria-pressed",String(button.dataset.metric === metric));
    const previous = document.activeElement?.dataset.option;
    conditions.replaceChildren();
    const options = players.get(selected).fact_only ? [] : goalie ? Object.entries(goalieConditions)
      : (metricConditions[metric] || []).map((label, index) => [String(index), label]);
    const active = goalie ? goalieCondition() : skaterCondition();
    conditions.hidden = !options.length;
    const canStart = goalie && players.get(selected).chance > 0;
    options.forEach(([key,label]) => {
      const item = control("",label,()=>{
        if (key === active) return;
        if (goalie) choices.goalie.condition = key;
        else remember(key);
        metricControls();
        request();
      });
      item.dataset.option = key;
      item.setAttribute("aria-pressed",String(key === active));
      item.disabled = goalie ? key === "if_start" && !canStart :
        key!=="0" && (!(players.get(selected).chance>0) || Boolean(disabled.get(choiceKey())?.includes(key)));
      conditions.append(item);
    });
    if (previous !== undefined) [...conditions.children].find(button => button.dataset.option === previous)
      ?.focus({preventScroll:true});
  }

  function request() {
    ticket = `${instance}:${++sequence}`;
    const waiting = node("p","ice-player-loading","Загружаем прогноз игрока…");
    waiting.setAttribute("role","status");
    // Оставляем предыдущий график до загрузки нового
    plot.style.minHeight = plot.offsetHeight + "px";
    plot.replaceChildren(waiting);
    plot.setAttribute("aria-busy","true");
    const action = {player:selected,metric,ticket};
    if (goalie) {
      action.condition = goalieCondition();
      action.conditional = true;
    } else {
      action.condition = players.get(selected).fact_only ? "0" : skaterCondition();
      action.conditional = action.condition !== "0";
    }
    function sendWhenReady() {
      if (!root.isConnected || panel.hidden || ticket !== action.ticket) return;
      const state = document.querySelector('[data-testid="stApp"]')?.dataset.testScriptState;
      if (state === "notRunning") send(action);
      else requestAnimationFrame(sendWhenReady);
    }
    requestAnimationFrame(sendWhenReady);
  }

  function configure(player) {
    goalie = player.group === "G" && !player.fact_only;
    const options = goalie ? choices.goalie : choices.skater;
    const goalieFactOnly = player.group === "G" && player.fact_only;
    metric = goalieFactOnly ? "time" : options.metric;
    metrics.replaceChildren();
    const metricLabels = goalieFactOnly ? {time:goalieMetrics.time} : goalie ? goalieMetrics : playerMetrics;
    for (const [key,label] of Object.entries(metricLabels)) {
      const item = control("",label,()=>{
        if (metric === key) return;
        options.metric = metric = key;
        metricControls(); request();
      });
      item.dataset.metric = key;
      metrics.append(item);
    }
    goalieFacts.hidden = !goalie;
    goalieFacts.replaceChildren();
    if (goalie) {
      const start = player.anonymous_relief ? [] : [["Шанс старта",player.start]];
      for (const [label,value] of [...start,["Выйдет на замену",player.relief],
        ["Среднее время при участии",player.duration],["Не пропустит при участии",player.clean],
        ["Выйдет и не пропустит",player.played_clean],["Доля отражённых при наличии бросков",player.save_rate]]) {
        const cell = node("div");
        cell.append(node("span","",label),node("strong","",value));
        goalieFacts.append(cell);
      }
    }
  }

  function navigate(player=null) {
    document.dispatchEvent(new CustomEvent("ice-player-screen",{detail:{game:data.game_id,player}}));
  }
  function open(key, source, automatic=false) {
    const player = players.get(key);
    if (!player) return;
    notice.hidden = true;
    if (!automatic) navigate(player.id);
    trigger = source;
    returnScroll = root.closest('[data-testid="stMain"]')?.scrollTop;
    showSelected(key);
    setSide(player.side);
    history.open(player);
    settings.hidden=Boolean(player.candidate);
    if (!player.candidate) configure(player);
    title.textContent = player.name;
    appearance.hidden = !player.played;
    panel.dataset.playerId = player.id;
    playerName.textContent = [player.latin !== player.name ? player.latin : "",player.club,player.role,player.keeper].filter(Boolean).join(" · ");
    chance.hidden = Boolean(player.fact_only || player.candidate);
    if(player.candidate){
      goalie=false;
      ticket=null;
      goalieFacts.hidden=true;
      settings.replaceChildren(metrics,conditions);
      metrics.replaceChildren();conditions.replaceChildren();
      plot.replaceChildren(node("p","ice-player-note","Кандидат в состав · старт не подтверждён"));
      plot.setAttribute("aria-busy","false");
      history.load();
      panel.hidden=false;panel.focus({preventScroll:true});revealPanel();
      return;
    }
    chance.firstChild.textContent = goalie ? "Шанс сыграть" : "Выход · 60 минут";
    probability.textContent = goalie ? player.play : player.display;
    metricControls();
    panel.hidden = false;
    panel.focus({preventScroll:true});
    bringPlotIntoView = true;
    revealPanel();
    request();
  }

  function revealPanel() {
    requestAnimationFrame(() => {
      if (panel.isConnected && !panel.hidden) panel.scrollIntoView({block:"start"});
    });
  }

  function back() {
    panel.hidden = true;
    navigate();
    const target = trigger?.getClientRects().length ? trigger : input;
    const scroller = root.closest('[data-testid="stMain"]');
    if (scroller && returnScroll !== undefined) scroller.scrollTop = returnScroll;
    target.focus({preventScroll:true});
    target.scrollIntoView({block:"nearest"});
  }

  function showFact(payload){
    if(!payload.fact_line)return;
    const legend=node("div","ice-centre-legend");
    const marked=Number.isInteger(payload.chart?.facts?.[0]);
    const observed=node("span",marked?"ice-legend-actual":"",payload.fact_line);
    if(marked)observed.prepend(node("i"));
    observed.setAttribute("aria-label",payload.fact_line);
    legend.append(observed);
    plot.append(legend);
  }

  panel.addEventListener("keydown", event => {
    if (event.key === "Escape") {event.preventDefault(); event.stopPropagation(); back();}
  });
  input.addEventListener("input", highlight);
  input.addEventListener("keydown", event => {
    if(event.key==="Enter" && input.value.trim()){
      const hits=[...chips.values()].filter(b=>b.dataset.hit==="true");
      if(hits.length===1){event.preventDefault();hits[0].click();}
    }
    if (event.key === "Escape" && input.value) {event.preventDefault(); input.value = ""; highlight();}
  });
  setSide(visible); showSelected(selected); highlight();

  return {root, identity:data.identity, choices, update(next, notify) {
    send = notify;
    const link = next.link?.join(":") ?? "";
    if (priorLink !== link) {
      priorLink = link;
      notice.hidden = !next.unavailable;
      if (next.auto_open) open(next.auto_open,chips.get(next.auto_open),true);
      else panel.hidden = true;
    }
    if (panel.hidden && selected !== next.selected) {
      showSelected(next.selected);
      if (players.has(next.selected)) setSide(players.get(next.selected).side);
    }
    history.update(next.five);
    const payload = next.payload;
    if (panel.hidden || !payload || payload.ticket !== ticket || accepted === ticket) return;
    if(payload.player && (payload.player!==selected || payload.metric!==metric ||
        payload.condition!==(goalie ? goalieCondition() : skaterCondition()))) return;
    accepted = ticket;
    if(!goalie && payload.disabled){
      choices.skater.conditions[choiceKey()]=skaterCondition();
      const requested=skaterCondition();
      disabled.set(choiceKey(),payload.disabled);
      metricControls();
      if(requested!==skaterCondition()){request();return;}
    }
    plot.setAttribute("aria-busy","false");
    plot.replaceChildren();

    if (payload.role_fact) {
      const observed = node("div","ice-keeper-observed");
      observed.setAttribute("role","status");
      observed.append(node("strong","",payload.role_fact.label),node("span","",payload.role_fact.message));
      plot.append(observed);
    } else if (!payload.chart) showFact(payload);
    if(metric==="time" && !payload.role_fact){
      for(const line of payload.notes||[]){
        if(line.startsWith("Время за 60 минут") || (payload.chart && line.startsWith("Факт за "))){
          plot.append(node("p","ice-clock-note",line));
        }
      }
    }
    if (payload.chart){
      payload.chart.metricLabel=(goalie ? goalieMetrics : playerMetrics)[payload.chart.metric];
      plot.append(createDistribution(payload.chart).root);
    }
    else if (payload.status === "undefined") plot.append(node("p","","Распределение для этого условия недоступно."));
    else if (payload.status === "error") {
      plot.append(node("p","","Не удалось загрузить прогноз игрока."), control("ice-player-retry","Повторить",request));
    } else plot.append(node("p","",players.get(selected).fact_only ? "Нет именного прогноза" : "Распределение для игрока недоступно."));
    history.load();
    plot.style.removeProperty("min-height");
    if (bringPlotIntoView) {bringPlotIntoView = false; revealPanel();}
  }};
}

export default function renderPlayers({parentElement,data,setStateValue}) {
  // Если выбор изменился несколько раз, выполняем последний запрос
  const notify = (action,kind="request") => setStateValue(kind, action);
  let view = rosterViews.get(parentElement);
  const signature = JSON.stringify([data.fact_version,data.research,data.players]);
  let reopen;
  if (!view || view.identity !== data.identity || view.signature !== signature || !parentElement.contains(view.root)) {
    if (view?.identity === data.identity && view.root.querySelector(".ice-player-panel:not([hidden])")) reopen = data.selected;
    const priorChoices = view?.identity === data.identity ? view.choices : null;
    view = createRoster(data, notify);
    if (priorChoices) Object.assign(view.choices, priorChoices);
    view.signature = signature;
    rosterViews.set(parentElement,view);
    parentElement.replaceChildren(view.root);
  }
  view.update(reopen ? {...data,auto_open:reopen} : data,notify);
}
