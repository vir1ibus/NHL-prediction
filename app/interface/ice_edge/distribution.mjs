const createDistribution = (() => {
const fmt = new Intl.NumberFormat("ru-RU", {maximumFractionDigits:2});
const plural = new Intl.PluralRules("ru");
const units = {goals:{one:"гол", few:"гола", other:"голов"}, shots:{one:"бросок", few:"броска", other:"бросков"}};
units.against = units.goals;
units.saves = {one:"сейв",few:"сейва",other:"сейвов"};
function el(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}
function button(className, label) {
  const element = el("button", className, label); element.type = "button"; return element;
}
function probability(p) {
  if (p === null) return "нет данных";
  return p > 0 && p < .0001 ? "<0,01%" : fmt.format(100*p) + "%";
}
function category(bin, metric) {
  if (metric === "time") return bin.label + " мин:с";
  const forms = units[metric];
  return bin.label + " " + (forms[plural.select(bin.start)] || forms.other);
}
function create(data) {
  const root = el("section", "ice-dist");
  root.dataset.metric = data.metric;
  root.dataset.playerId = data.player ?? "";
  const metric = data.metricLabel || {time:"Время на льду", goals:"Голы", shots:"Броски в створ",
    against:"Пропущенные голы", saves:"Отражённые броски"}[data.metric];
  root.setAttribute("aria-label", metric + " · " + data.names.join(" / "));
  const graph = el("div", "ice-dist-graph");
  const scale = el("div", "ice-dist-scale");
  scale.setAttribute("aria-hidden","true");
  const peak = Math.max(...data.bins.map(b => Math.max(0, ...b.p)));
  const top = peak ? Math.min(1, Math.ceil(peak * 100) / 100) : 1;
  scale.append(...[top, top/2, 0].map(v => el("span", "", probability(v))));
  const plot = el("div", "ice-dist-columns");
  plot.setAttribute("role","group");
  plot.setAttribute("aria-label","Вероятность по категориям");
  const ticks = el("div", "ice-dist-ticks");
  ticks.setAttribute("aria-hidden","true");
  const step = Math.max(1, Math.ceil((data.bins.length-1) / (data.metric === "time" ? 4 : 6)));
  const items = data.bins.map((bin, i) => {
    const binElement = button("ice-dist-bin");
    binElement.dataset.category = bin.start;
    const value = category(bin, data.metric);
    const desc = data.names.map((name,seriesIndex) => name + " · " + value + " · " + probability(bin.p[seriesIndex])).join(" / ");
    binElement.setAttribute("aria-label", metric + " · " + desc); binElement.title = desc;
    bin.p.forEach((p,seriesIndex) => {
      if (p === null) return;
      const bar = el("i", "ice-dist-bar");
      bar.dataset.series = seriesIndex;
      bar.style.height = (100*p/top) + "%";
      bar.setAttribute("aria-hidden","true");
      const actual = data.facts[seriesIndex];
      if(Number.isInteger(actual) && actual>=bin.start && actual<=bin.end){
        bar.classList.add("ice-dist-fact");
        bar.title="Факт · "+data.names[seriesIndex];
      }
      binElement.append(bar);
    });
    plot.append(binElement);
    const tick = el("span", "", data.metric === "time" ? Math.ceil(bin.end/60) : bin.label);
    if ((i % step !== 0 && i !== data.bins.length-1) || (i > data.bins.length-1-step/2 && i < data.bins.length-1)) tick.textContent = "";
    if(data.peak){
      const offset=Math.abs(data.peak.mode-bin.start);
      if(!offset){tick.textContent=bin.label; tick.className="ice-peak";}
      else if(offset<step*.65) tick.textContent="";
    }
    ticks.append(tick);
    return binElement;
  });
  graph.append(scale, plot, el("span"), ticks);
  const details = el("div","ice-dist-detail");
  const prev = button("ice-dist-step","‹"), next = button("ice-dist-step","›");
  prev.setAttribute("aria-label","Предыдущая категория"); next.setAttribute("aria-label","Следующая категория");
  const result = el("output","ice-dist-result"); result.setAttribute("aria-live","polite");
  details.append(prev, result, next);
  const legend=el("div","ice-centre-legend ice-chart-key");
  legend.dataset.pair=String(data.names.length>1);
  const clock=x=>Math.floor(Math.round(x)/60)+":"+String(Math.round(x)%60).padStart(2,"0");
  const pair=data.names.length>1;
  root.dataset.pair=String(pair);
  data.names.forEach((name,seriesIndex)=>{
    const row=el("div","ice-key-row");
    row.dataset.series=seriesIndex;
    const series=el("span","ice-key-name",pair?name:"Прогноз");
    const mean=data.means?.[seriesIndex];
    const label=Number.isFinite(mean)?(data.metric==="time"?clock(mean):mean.toFixed(2).replace(".",",")):"—";
    row.append(series,el("span","ice-key-mean","Среднее "+label));
    const observation=data.observations?.[seriesIndex] || {value:data.facts[seriesIndex]};
    if(!observation.separate && (data.finished || Number.isInteger(observation.value))){
      const known=Number.isInteger(observation.value);
      const text=known?"Факт: "+(data.metric==="time"?clock(observation.value):
        category({start:observation.value,label:String(observation.value)},data.metric)):"Факт недоступен";
      const fact=el("span",known?"ice-key-fact":"ice-key-missing",text+(observation.note?" · "+observation.note:""));
      fact.setAttribute("aria-label",fact.textContent);
      row.append(fact);
    }
    legend.append(row);
    if(Number.isFinite(mean)){
      const i=data.bins.findIndex(meanBin=>mean>=meanBin.start-.5 && mean<meanBin.end+.5);
      if(i>=0){
        const meanBin=data.bins[i],line=el("i","ice-guide mean");
        line.dataset.series=seriesIndex;
        line.style.left=100*(mean-meanBin.start+.5)/(meanBin.end-meanBin.start+1)+"%";
        line.setAttribute("aria-hidden","true");items[i].append(line);
      }
    }
  });
  root.append(graph,legend,details);
  let selected;
  function select(index, focus=false) {
    if (index < 0 || index >= items.length) return;
    if (selected !== undefined) {items[selected].setAttribute("aria-pressed","false"); items[selected].tabIndex = -1;}
    selected = index;
    const bin = data.bins[index], binElement = items[index];
    binElement.setAttribute("aria-pressed","true"); binElement.tabIndex = 0;
    root.dataset.selected = bin.start;
    result.replaceChildren(el("strong","",(bin.start===bin.end?"Ровно ":"")+category(bin,data.metric)), ...data.names.map((name,seriesIndex) =>
      el("span","", (data.player ? "" : name + " · ") + probability(bin.p[seriesIndex]))));
    prev.disabled = !index; next.disabled = index === items.length-1;
    if (focus) binElement.focus({preventScroll:true});
  }
  items.forEach((binElement,i) => {
    binElement.tabIndex = -1; binElement.setAttribute("aria-pressed","false"); binElement.onclick = () => {select(i);data.onPick?.(data.bins[i].start);};
    binElement.onkeydown = e => {
      const index = {ArrowLeft:i-1,ArrowRight:i+1,Home:0,End:items.length-1}[e.key];
      if (index !== undefined) {e.preventDefault(); select(index,true);}
    };
  });
  prev.onclick = () => select(selected-1); next.onclick = () => select(selected+1);
  const point=data.peak?.mode ?? data.means?.[0];
  const initial=data.bins.findIndex(b=>point>=b.start-.5 && point<b.end+.5);
  function clearSelection(focus=false){
    select(initial<0?Math.floor(items.length/2):initial,focus);
    items[selected].setAttribute("aria-pressed","false");
    result.textContent="Выберите столбец";
  }
  clearSelection();
  if(data.outside?.some(Boolean)){
    const parts=data.outside.map((text,i)=>text && (data.names.length>1?data.names[i]+" ":"")+text).filter(Boolean);
    root.append(el("div","ice-outside","За пределами графика · "+parts.join(" · ")));
  }
  return {root, select, clearSelection, top};
}
/* Сравнение прогноза с историей */
return data=>data.views||data.activity?.[0]?.cards?cards(data):create(data);
})();
