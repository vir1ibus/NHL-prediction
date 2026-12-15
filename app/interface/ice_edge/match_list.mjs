function node(tag, className, value) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (value) element.textContent = value;
  return element;
}

export default function renderMatches({parentElement, data, setStateValue, setTriggerValue}) {
  const sequenceKey = Symbol.for("ice-edge.match-pick-sequence");
  const list = node("div", "ice-match-list");
  list.dataset.day=data.day;
  const dateState=window[Symbol.for("ice-edge.calendar.date")];
  list.hidden=Boolean(dateState?.day && dateState.day!==data.day);
  list.setAttribute("aria-label", `Матчи · ${data.zone}`);
  for (const match of data.matches) {
    const card = node("button", "ice-match-tile");
    card.type = "button";
    card.dataset.gameId = match.id;
    if (match.release) card.dataset.release = match.release;
    if (match.id === data.selected) card.setAttribute("aria-current", "true");
    const meta = node("span", "ice-tile-meta");
    const start = match.start.replace(/^Фактическое начало · /,"");
    const label = start.startsWith("Дата лиги") ? match.day : match.day+" · "+start;
    const time = node("span", "ice-tile-time", label);
    time.setAttribute("aria-label",label);
    meta.append(time);
    if(match.finished) meta.classList.add("ice-tile-finished");
    if (match.finished) meta.append(node("strong", "ice-final", "Матч завершён"));
    if (match.game_status) meta.append(node("span", "", match.game_status));
    card.append(meta);
    const labels = ["Победа хозяев", "Победа гостей"];
    for (let side = 0; side < 2; side++) {
      const row = node("span", "ice-tile-team");
      row.append(node("span", "ice-tile-name", match.teams[side]));
      const score = node("span", "ice-tile-score", match.score ? String(match.score[side]) : "");
      if (match.score) score.setAttribute("aria-label", `Итоговый счёт ${match.score[side]}`);
      if(match.ending && match.score && (match.score[side]>match.score[1-side] ||
          (match.score[0]===match.score[1] && side===0))){
        const label = {"после ОТ":"ОТ","по буллитам":"Б","за 60 минут":"60′"}[match.ending];
        const tag = node("span","ice-ending",label || match.ending);
        tag.title = "Итог "+match.ending;
        tag.setAttribute("aria-label",tag.title);
        row.append(tag);
      }
      row.append(score);
      card.append(row);
    }

    const foot = node("span", "ice-tile-meta ice-tile-foot");
    if (match.probabilities.length) {
      ["П1","Х","П2"].forEach((label,i)=>{
        const odd=node("span","ice-tile-odds",label+" "+match.probabilities[i]);
        odd.setAttribute("aria-label", [labels[0],"Ничья",labels[1]][i]+" "+match.probabilities[i]);
        foot.append(odd);
      });
    } else foot.append(node("span","",match.forecast_status || "Прогноза нет"));
    card.append(foot);
    if (match.player) card.append(node("span", "ice-tile-player", match.player.note));
    const pick = forecast => {
      document.dispatchEvent(new CustomEvent("ice-request-match", {detail: {
        id:match.id, version:match.release || (match.id === data.selected ? data.pin : null)
      }}));
      document.dispatchEvent(new Event("ice-close-drawer"));
      const sequence = Math.max(window[sequenceKey] || 0, data.sequence) + 1;
      window[sequenceKey] = sequence;
      setStateValue("game", {id:match.id,forecast,sequence});
    };
    card.addEventListener("click", () => pick(false));
    if (match.player && match.release) {
      const wrapper = node("div", "ice-tile-with-player");
      const forecast = node("button", "ice-tile-player-button", "Прогноз игрока");
      forecast.type = "button";
      forecast.addEventListener("click", () => pick(true));
      wrapper.append(card,forecast);
      list.append(wrapper);
    } else list.append(card);
  }
  parentElement.replaceChildren(list);
  const active = list.querySelector('[aria-current="true"]');
  const scroller = list.closest(".st-key-ice_board_scroll");
  function showActive() {
    if (!active || !scroller?.clientHeight) return;
    const tile = active.getBoundingClientRect();
    const view = scroller.getBoundingClientRect();
    if (tile.bottom > view.bottom) scroller.scrollTop += tile.bottom - view.bottom + 5;
    else if (tile.top < view.top) scroller.scrollTop += tile.top - view.top - 5;
  }
  if(scroller && scroller.dataset.day!==data.day){
    scroller.dataset.day=data.day;
    scroller.scrollTop=0;
  }
  let frame;
  if (scroller && scroller.dataset.iceLastActive !== String(data.selected)) {
    scroller.dataset.iceLastActive=String(data.selected);
    frame=requestAnimationFrame(showActive);
  }
  document.addEventListener("ice-drawer-opened", showActive);
  return () => {
    cancelAnimationFrame(frame);
    document.removeEventListener("ice-drawer-opened", showActive);
  };
}
