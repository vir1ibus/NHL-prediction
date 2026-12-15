export default function boardDate({parentElement, data, setStateValue}) {
  const root=parentElement.querySelector(".ice-days");
  const key=Symbol.for("ice-edge.calendar.date");
  if(window[key]?.epoch!==data.epoch) window[key]={epoch:data.epoch,sequence:data.ack};
  const state=window[key];
  if(state.sequence<=data.ack){
    state.day=data.value;
    if(state.open) state.month=data.month;
  }
  state.day ||= data.value;
  state.filters=data.filters;
  state.sequence=Math.max(state.sequence,data.ack);
  const iso=d=>d.toISOString().slice(0,10);
  const from=s=>new Date(s+"T12:00:00Z");
  const label=(d,options)=>d.toLocaleDateString("ru-RU",{...options,timeZone:"UTC"});
  const previous=document.querySelector(".ice-match-list");
  if(previous)previous.hidden=previous.dataset.day!==state.day;
  const events=new AbortController();
  root.replaceChildren();
  function button(text,name,action) {
    const dateButton=document.createElement("button");
    dateButton.type="button";dateButton.textContent=text;dateButton.setAttribute("aria-label",name);dateButton.onclick=action;return dateButton;
  }
  const main=button("","Открыть календарь",toggle);
  main.setAttribute("aria-expanded","false");
  const pop=document.createElement("div");
  pop.className="ice-month";pop.popover="manual";pop.setAttribute("role","dialog");
  pop.setAttribute("aria-label","Выбор дня");
  let month;
  function refresh(){
    main.textContent=label(from(state.day),{day:"numeric",month:"long"});
    main.setAttribute("aria-label","Открыть календарь, "+main.textContent);
  }
  function hide(){
    state.open=false;
    if(!pop.matches(":popover-open"))return;
    pop.hidePopover();main.setAttribute("aria-expanded","false");main.focus({preventScroll:true});
  }
  function choose(day){
    hide();
    if(day===state.day || day<"1917-01-01" || day>"2100-12-31")return;
    state.day=day;refresh();
    const list=document.querySelector(".ice-match-list");
    if(list)list.hidden=true;
    setStateValue("selection",{value:day,sequence:++state.sequence,epoch:state.epoch});
  }
  function move(delta){
    const selectedDate=from(state.day);selectedDate.setUTCDate(selectedDate.getUTCDate()+delta);choose(iso(selectedDate));
  }
  function position(){
    const r=root.getBoundingClientRect();
    pop.style.width=Math.min(r.width,innerWidth-16)+"px";
    pop.style.left=Math.max(8,Math.min(r.left,innerWidth-pop.offsetWidth-8))+"px";
    pop.style.top=Math.max(8,Math.min(r.bottom+4,innerHeight-pop.offsetHeight-8))+"px";
  }
  function render(delta=0){
    const next=new Date(month);
    next.setUTCMonth(next.getUTCMonth()+delta);
    if(next.getUTCFullYear()<1917||next.getUTCFullYear()>2100)return;
    month=next;
    const visible=iso(month).slice(0,7);
    state.month=visible;
    if(delta || (visible!==data.month && state.sequence<=data.ack)){
      state.focus=delta;
      setStateValue("selection",{kind:"month",value:iso(month),sequence:++state.sequence,epoch:state.epoch});
    }
    const title=document.createElement("strong");
    title.textContent=label(month,{month:"long",year:"numeric"});
    pop.replaceChildren(button("‹","Предыдущий месяц",()=>render(-1)),title,button("›","Следующий месяц",()=>render(1)));
    for(const text of "Пн Вт Ср Чт Пт Сб Вс".split(" ")){
      const el=document.createElement("small");el.textContent=text;pop.append(el);
    }
    const calendarDate=new Date(month);
    while(calendarDate.getUTCMonth()===month.getUTCMonth()){
      const day=iso(calendarDate);
      const dayButton=button(calendarDate.getUTCDate(),label(calendarDate,{day:"numeric",month:"long",year:"numeric"}),()=>choose(day));
      if(calendarDate.getUTCDate()===1)dayButton.style.gridColumn=((calendarDate.getUTCDay()+6)%7+1).toString();
      const flag=visible===data.month && state.sequence<=data.ack ? data.states[day] : "unknown";
      dayButton.dataset.date=day;
      dayButton.dataset.availability=flag;
      const hint=flag==="empty"?"Нет матчей по выбранным фильтрам":flag==="games"?"Есть матчи":"Нет данных для проверки";
      dayButton.setAttribute("aria-label",dayButton.getAttribute("aria-label")+", "+hint);
      dayButton.title=hint;
      if(day===state.day)dayButton.setAttribute("aria-pressed","true");
      if(day===data.today)dayButton.setAttribute("aria-current","date");
      pop.append(dayButton);calendarDate.setUTCDate(calendarDate.getUTCDate()+1);
    }
    position();
    const dir=delta || state.focus;
    const arrow=pop.querySelectorAll("button")[dir>0?1:0];
    (dir?arrow:(pop.querySelector("[aria-pressed]")||arrow)).focus({preventScroll:true});
    if(state.sequence<=data.ack)state.focus=0;
  }
  function toggle(){
    if(pop.matches(":popover-open"))return hide();
    state.open=true;state.focus=0;
    month=from(state.day);month.setUTCDate(1);pop.showPopover();
    main.setAttribute("aria-expanded","true");render();
  }
  root.append(button("‹","Предыдущий день",()=>move(-1)),main,button("›","Следующий день",()=>move(1)),button("Сегодня","Сегодня",()=>choose(data.today)),pop);
  refresh();
  if(state.open && state.month && pop.isConnected){
    month=from(state.month+"-01");pop.showPopover();main.setAttribute("aria-expanded","true");render();
  }
  const restored = Symbol.for("ice-edge.calendar.restored");
  const navigation = performance.getEntriesByType("navigation")[0]?.type;
  const first = !window[restored];
  window[restored] = true;
  const stored = first && ["reload","back_forward"].includes(navigation) &&
    (history.state?.iceReturn || history.state?.iceBoard);
  function rememberBoard() {
    if (state.sequence > data.ack || window[key] !== state) return;
    const {iceReturn, ...rest} = history.state || {};
    const iceBoard = {day:state.day, filters:state.filters};
    history.replaceState({...rest, iceBoard}, "");
  }
  if (stored && Array.isArray(stored.filters) && stored.filters.length===2 &&
      /^\d{4}-\d{2}-\d{2}$/.test(stored.day) &&
      (stored.day!==data.value || stored.filters.some((v,i)=>v!==data.filters[i]))) {
    const sequence = ++state.sequence;
    const restore = () => {
      if (events.signal.aborted || state.sequence!==sequence) return;
      if (document.querySelector('[data-testid="stApp"]')?.dataset.testScriptState!=="notRunning") {
        requestAnimationFrame(restore);
        return;
      }
      setStateValue("selection",{kind:"restore",value:stored.day,filters:stored.filters,epoch:state.epoch,sequence});
    };
    requestAnimationFrame(restore);
  } else {
    rememberBoard();
  }
  window.addEventListener("pagehide", rememberBoard, {signal:events.signal});
  const opts={capture:true,signal:events.signal};
  document.addEventListener("keydown",e=>{
    if(e.key==="Escape" && pop.matches(":popover-open")){e.preventDefault();e.stopPropagation();hide();}
  },opts);
  document.addEventListener("pointerdown",e=>{if(!e.composedPath().includes(root))hide();},opts);
  window.addEventListener("resize",()=>{if(state.open)position();},opts);
  document.addEventListener("ice-close-drawer",hide,opts);
  return ()=>{events.abort();if(pop.isConnected && pop.matches(":popover-open"))pop.hidePopover();};
}
