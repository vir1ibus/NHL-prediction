function cards(data) {
  const root=el("section","ice-comparison");
  const views=data.views || {[data.metric]:data};
  let metric=data.views?(data.previous?.metric || "shots"):data.metric;
  let side=data.previous?.side ?? 0, opponent=false, manual=null;
  if(side===2 && !views[metric+"_total"])side=0;
  const pct=x=>Number.isFinite(x)?(100*x).toFixed(2).replace(".",",")+"%":"—";
  const clock=x=>Math.floor(x/60)+":"+String(x%60).padStart(2,"0");
  const value=x=>metric==="time"?clock(x):String(x);
  const mean=x=>!Number.isFinite(x)?"—":metric==="time"?clock(Math.round(x)):x.toFixed(2).replace(".",",");
  function draw(focus=""){
    root.dataset.side=side;
    root.dataset.metric=metric;
    const base=views[metric], total=side===2, view=total?views[metric+"_total"]:base;
    const seriesIndex = total ? 0 : side;
    const seriesActivity = view.activity?.[seriesIndex];
    const comparisonCard = seriesActivity?.cards;
    const history = seriesActivity?.events;
    const header=el("div","ice-compare-header ice-team-toolbar");
    const usable=(chartView,index)=>chartView?.available?.[index]===true && chartView.metric===metric &&
      chartView.bins?.some(bin=>Number.isFinite(bin.p?.[index]));
    function toggle(box,id,text,pressed,change){
      const optionButton=button("",text);
      optionButton.dataset.option=id;
      optionButton.setAttribute("aria-pressed",String(pressed));
      optionButton.onclick=()=>{
        if(id!=="line"){
          if(pressed)return;
          manual=null;opponent=false;
        }
        change();draw(id);
      };
      box.append(optionButton);return optionButton;
    }
    if(data.views){
      const toolbar=el("div","ice-options"), teams=el("div","ice-options ice-team-switch");
      for(const [metricKey,name] of [["shots","Броски в створ"],["goals","Голы"]]){
        const optionButton=toggle(toolbar,"scope"+metricKey,name,metric===metricKey,()=>{metric=metricKey;if(total&&!views[metricKey+"_total"])side=0});
        if(metricKey==="shots"){
          optionButton.setAttribute("aria-label",name);
          optionButton.replaceChildren("Броски",el("span","ice-shots-unit"," в створ"));
        }
      }
      [...base.names,"Всего за матч"].forEach((name,i)=>{
        const optionButton=toggle(teams,"scope"+i,name,side===i,()=>side=i);
        if(i===2&&!views[metric+"_total"]){optionButton.disabled=true;optionButton.title="Нет проверенной совместной матрицы"}
      });
      header.append(toolbar,teams);
      if(!total && base.names.length===2 && usable(base,seriesIndex) && usable(base,1-seriesIndex)){
        const line=el("div","ice-options ice-opponent");
        const switcher=toggle(line,"line","Соперник",opponent,()=>opponent=!opponent);
        switcher.setAttribute("aria-label","Соперник · показать прогноз второй команды");
        switcher.title=opponent?"Скрыть прогноз соперника":"Показать прогноз соперника";
        header.append(line);
      }else opponent=false;
      if(!total && !usable(base,seriesIndex)){
        root.replaceChildren(header,el("p","","Прогноз команды недоступен"));
        header.querySelector('.ice-team-switch [aria-pressed="true"]')?.focus({preventScroll:true});
        return;
      }
    }
    const indices=opponent&&!total?[0,1]:[seriesIndex];
    const series=values=>indices.map(k=>values?.[k]??null);
    const bins=view.bins.map(b=>({...b,p:series(b.p)}));
    const compare=el("div","ice-compare-grid");
    const forecast=el("section","ice-compare-card");
    const title=indices.length>1?" · "+view.names[seriesIndex]:"";
    forecast.append(el("strong","","Прогноз"+title));
    const average=el("div","ice-compare-header");
    average.append(el("span","","Среднее"),el("b","",mean(view.means[seriesIndex])));
    forecast.append(average);
    const peak=comparisonCard?.forecast?.peak;
    if(peak){
      const modes=[peak.mode,...peak.alternatives];
      const line=el("div","ice-compare-header");
      line.append(el("span","","Пик прогноза"),el("strong","",modes.map(value).join(", ")+" · "+(modes.length>1?"по ":"")+pct(peak.groups[1])));
      forecast.append(line);
    }else if(metric==="time"&&Number.isInteger(comparisonCard?.forecast?.median)){
      forecast.append(el("strong","ice-median","Медиана "+value(comparisonCard.forecast.median)));
    }
    compare.append(forecast);
    const table=el("section","ice-compare-card ice-event-table");
    const rows=el("table"), reset=button("ice-reset","К среднему истории");
    const control=el("div","ice-threshold-control");
    if(history){
      forecast.append(control);
      const source=comparisonCard.kind==="LEAGUE20"?"Лига · "+({HOME:"хозяева",AWAY:"гости"}[comparisonCard.provenance?.side]||"последние"):
        comparisonCard.kind==="SEASON"?"Лига · сезон":comparisonCard.entity==="player"?"История игрока":"История команды";
      const games={one:"игра",few:"игры",many:"игр",other:"игр"}[plural.select(comparisonCard.n)];
      table.append(el("strong","","Сравнение с историей"+title),
        el("small","",source+" · "+comparisonCard.n+" "+games+" · Среднее "+mean(history.mean)));
      const head=rows.createTHead().insertRow();
      for(const text of [{time:"Время",shots:"Броски",goals:"Голы"}[metric],"По модели","В истории"]){
        const th=el("th","",text);th.scope="col";head.append(th);
      }
      rows.createTBody();rows.setAttribute("aria-live","polite");
      table.append(rows);compare.append(table);
    }else{
      compare.classList.add("ice-single-card");
      if(comparisonCard?.source_status==="INSUFFICIENT")forecast.append(el("small","","Недостаточно данных для сравнения"));
    }
    function update(t){
      if(!history || (t!==null && !history.events[t]))return;
      manual=t;
      const threshold=t??history.threshold, values=history.events[threshold];
      const body=rows.tBodies[0];body.replaceChildren();
      const captions=threshold===0?["Ровно 0","Больше 0"]:
        [value(threshold-1)+" и меньше",value(threshold)+" и больше"];
      for(const [i,text] of captions.entries()){
        const row=body.insertRow(), name=el("th","",text);
        name.scope="row";row.append(name);
        row.insertCell().textContent=pct(values[2*i]);
        row.insertCell().textContent=pct(values[2*i+1]);
      }
      table.dataset.threshold=threshold;
      if(t!==null)control.replaceChildren(reset);
      else control.replaceChildren(el("span","","Порог по истории · "+value(threshold)+" и больше"));
      for(const binElement of chart.root.querySelectorAll(".ice-dist-bin"))
        binElement.classList.toggle("ice-manual",t!==null&&Number(binElement.dataset.category)===t);
    }
    const chart=create({...view,bins,peak,names:series(view.names),means:series(view.means),
      facts:series(view.facts),outside:series(view.outside),onPick:update});
    reset.onclick=()=>{
      update(null);
      chart.clearSelection(true);
    };
    if(manual!==null)chart.select(bins.findIndex(b=>b.start===manual));
    update(manual);
    root.replaceChildren(...(data.views?[header]:[]),chart.root,compare);
    if(focus)root.querySelector('[data-option="'+focus+'"]')?.focus({preventScroll:true});
  }
  draw();return {root};
}
