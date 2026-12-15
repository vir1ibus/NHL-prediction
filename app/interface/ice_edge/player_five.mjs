function playerFive(data,send){
  const root=node("section","ice-five");
  root.setAttribute("aria-label","Последние 5 матчей с участием игрока за 60 минут");
  const title=node("h3"), tabs=node("div","ice-player-options"), body=node("div");
  tabs.setAttribute("role","group");
  tabs.setAttribute("aria-label","Выбор матчей");
  body.setAttribute("aria-live","polite");
  root.append(title,tabs,body);
  let current,active,result,ticket;
  const keys=["all","opponent","venue"];
  function draw(){
    const rows=result?.groups?.[active]||[];
    title.textContent="Последние 5 матчей"+(rows.length && rows.length<5?" · "+rows.length:"");
    Array.from(tabs.children).forEach((tabButton,i)=>{
      tabButton.setAttribute("aria-pressed",String(keys[i]===active));
      tabButton.disabled=!tabButton.dataset.known || result?.enabled?.[keys[i]]===false;
    });
    body.replaceChildren();
    if(!result){body.append(node("p","","Загружаем матчи…"));return;}
    if(result.status==="error"){
      body.append(node("p","","Не удалось загрузить матчи игрока"),control("ice-player-retry","Повторить",()=>{
        ticket=null;result=null;draw();load();
      }));
      return;
    }
    if(!rows.length){body.append(node("p","","Нет подтверждённых матчей для этого выбора"));return;}
    const table=node("table"), goalie=current.group==="G";
    table.setAttribute("aria-label","Матчи с подтверждённым участием за 60 минут");
    const tr=table.createTHead().insertRow();
    const heads=goalie?["Сейвы","Пропущено","Время"]:["Броски","Голы","Время"];
    const labels=goalie?["Сейвы","Пропущенные голы","Время на льду"]:["Броски в створ","Голы","Время на льду"];
    ["Матч",...heads].forEach((label,i)=>{
      const th=node("th","",label);th.scope="col";
      if(i)th.setAttribute("aria-label",labels[i-1]);
      tr.append(th);
    });
    const section=table.createTBody();
    for(const row of rows){
      const line=section.insertRow();line.dataset.gameId=row.game_id;
      const game=node("th");game.scope="row";
      const top=node("div"),date=node("time","",row.date_label);
      date.dateTime=row.local_day;
      top.append(date,node("strong","",row.opponent),node("span","",row.side==="HOME"?"Дома":"В гостях"));
      const link=node("a","ice-five-link");
      link.href="/match?game_id="+row.game_id+"&player_id="+row.player_id;
      link.setAttribute("aria-label","Открыть матч игрока · "+date.textContent+" · "+row.opponent);
      link.target="_self";
      link.addEventListener("click",event=>{
        if(event.ctrlKey||event.metaKey||event.shiftKey||event.altKey)return;
        const storage="ice-five:"+data.identity+":"+current.key;
        const url=new URL(location.href);
        url.searchParams.set("game_id",data.game_id);
        url.searchParams.set("player_id",current.id);
        url.searchParams.delete("open_player");
        url.searchParams.delete("tab");
        const calendar=window[Symbol.for("ice-edge.calendar.date")];
        const iceReturn=calendar && {day:calendar.day,filters:calendar.filters};
        window.history.replaceState({...window.history.state,iceReturn},"",url);
        sessionStorage.setItem(storage,active);
        sessionStorage.setItem(storage+":scroll",String(root.closest('[data-testid="stMain"]')?.scrollTop||0));
      });
      link.append(top);game.append(link);line.append(game);
      for(const field of goalie?["saves","against","time"]:["shots","goals","time"]){
        const statCell=line.insertCell(),statValue=row[field];
        if(statValue==null){statCell.textContent="—";statCell.title=field==="time"?"Время за 60 минут не подтверждено":"Нет подтверждённых данных";statCell.setAttribute("aria-label",statCell.title);}
        else statCell.textContent=field==="time"?Math.floor(statValue/60)+":"+String(statValue%60).padStart(2,"0"):String(statValue);
      }
    }
    body.append(table);
    const pos="ice-five:"+data.identity+":"+current.key+":scroll";
    const saved=sessionStorage.getItem(pos);
    if(saved!==null){
      sessionStorage.removeItem(pos);
      requestAnimationFrame(()=>root.closest('[data-testid="stMain"]')?.scrollTo({top:Number(saved)}));
    }
  }
  function load(){
    if(ticket || root.hidden)return;
    const query={identity:data.identity,player:current.key,ticket:crypto.randomUUID()};
    ticket=query.ticket;
    function dispatch(){
      if(ticket!==query.ticket || !root.isConnected || root.closest("[hidden]"))return;
      if(document.querySelector('[data-testid="stApp"]')?.dataset.testScriptState!=="notRunning"){
        requestAnimationFrame(dispatch);return;
      }
      root.dataset.requests=String(Number(root.dataset.requests||0)+1);
      send(query);
    }
    requestAnimationFrame(dispatch);
  }
  return {root,load,open(player){
    body.style.removeProperty("min-height");
    root.hidden=!player.id;
    current=player;ticket=null;result=null;
    const opponent=data.teams[{HOME:"AWAY",AWAY:"HOME"}[player.side]];
    const labels=["Все",opponent,{HOME:"Дома",AWAY:"В гостях"}[player.side]];
    const storage="ice-five:"+data.identity+":"+player.key;
    active="all";
    try{
      if(sessionStorage.getItem("ice-five-context")===storage || sessionStorage.getItem(storage+":scroll")!==null){
        const saved=sessionStorage.getItem(storage);
        if(labels[keys.indexOf(saved)])active=saved;
      }
      sessionStorage.setItem("ice-five-context",storage);
    }catch{}
    tabs.replaceChildren();
    labels.forEach((text,i)=>{
      const tabButton=control("",text||"—",()=>{
        // Оставляем высоту, необходимую для сохранения позиции прокрутки
        const scroller=root.closest('[data-testid="stMain"]');
        if(scroller){
          const spare=scroller.scrollHeight-scroller.clientHeight-scroller.scrollTop;
          body.style.minHeight=Math.max(0,body.offsetHeight-spare)+"px";
        }
        active=keys[i];
        try{sessionStorage.setItem(storage,active);}catch{}
        draw();
      });
      if(text)tabButton.dataset.known="1";
      tabs.append(tabButton);
    });
    draw();
  },update(answer){
    if(!answer || answer.identity!==data.identity || answer.player!==current?.key || answer.ticket!==ticket)return;
    if(result && JSON.stringify(result)===JSON.stringify(answer))return;
    result=answer;
    if(result.enabled?.[active]===false)active="all";
    draw();
  }};
}
