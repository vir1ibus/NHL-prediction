const icon = value => '<svg viewBox="0 0 24 24" aria-hidden="true">'+value+'</svg>';
const artwork = `<svg class="about-art" viewBox="0 0 290 191" fill="none" aria-hidden="true">
 <g transform="matrix(.775 -.367 .72 .43 -2 96)">
  <rect x="-4" y="23" width="247" height="149" rx="59" fill="var(--boards)" opacity=".16"/>
  <rect x="-3" y="10" width="246" height="148" rx="58" fill="var(--boards)"/>
  <rect x="-3" width="246" height="148" rx="58" fill="var(--ice-light-blue)" stroke="var(--boards)" stroke-width="2"/>
  <rect x="1" y="1" width="238" height="142" rx="54" fill="var(--ice-sheet)" stroke="var(--boards)" stroke-width="2"/>
  <g stroke="var(--blue-line)">
   <path d="M79 1v142m82 0V1" stroke-width="4.3"/>
   <circle cx="120" cy="72" r="22.5" stroke-width="2"/>
   <circle cx="120" cy="72" r="3" fill="var(--blue-line)"/>
   <path d="M16 62a10 10 0 1 1 0 20zM224 62a10 10 0 1 0 0 20z" fill="var(--ice-light-blue)" stroke-width="1.3"/>
  </g>
  <g stroke="var(--red-line)" stroke-width="1.8">
   <path d="M120 1v142" stroke-width="3"/><path d="M16 18v108M224 18v108"/>
   <circle cx="46" cy="39" r="15"/><circle cx="46" cy="105" r="15"/>
   <circle cx="194" cy="39" r="15"/><circle cx="194" cy="105" r="15"/>
   <path d="M16 66H9v12h7m208-12h7v12h-7" stroke-width="3" stroke-linejoin="round"/>
   <path d="M89 39h3m-3 66h3m56-66h3m-3 66h3M44 39h4m-4 66h4m144 0h4m-4-66h4" stroke-width="3"/>
  </g>
 </g>
 <path d="M35 119C-1 48 52 21 87 30c67 18 29 111 126 86" stroke="var(--ice-accent)" stroke-width="2.5" stroke-dasharray="4.8 7" stroke-linecap="round"/>
 <circle cx="35" cy="119" r="5.6" fill="var(--ice-accent)" stroke="var(--ice-sheet)" stroke-width="2"/>
 <ellipse cx="221" cy="142" rx="38" ry="12.5" fill="var(--boards)" opacity=".28"/>
 <g transform="translate(218 106) rotate(-17)">
  <path d="M-34 0v16a34 14 0 0 0 68 0V0Z" fill="#101e42"/>
  <path d="M-31 6v14m4-12v14m4-12v14m4-13v15m4-13v15m4-14v14m4-14v15m4-15v15m4-15v15m4-15v15m4-15v15m4-15v14m4-15v14m4-16v14m4-15v13m4-15v13" stroke="#324a79" stroke-width="1.45"/>
  <ellipse rx="34" ry="14.5" fill="#24385b" stroke="#101c37" stroke-width="1.5"/>
  <ellipse rx="29" ry="11" stroke="#506690"/>
  <path d="M-9 5 0-5m0 10 9-10" stroke="#a9c8ff" stroke-width="3.5"/>
 </g></svg>`;

const clock = icon('<circle cx="12" cy="13.5" r="8"/><path d="M12 9v5l3 1M9 2h6m-3 0v3m6.4 2.7 1.8-1.8"/>');
const arrow = icon('<path d="m6 9 6 6 6-6"/>');
const target = icon('<circle cx="11" cy="13" r="9"/><circle cx="11" cy="13" r="5"/><path d="M11 13 19 5m0-3v3h3m-6 0v3h3"/>');
const board = icon('<rect x="2" y="5" width="20" height="14" rx="3"/><path d="M7 3v2m10-2v2M12 9v1m0 4v1M6 10l1-1v6m9-6h2v3h-2v3h2"/>');
// Матч 2025020001, игроки 8481624 и 8477409.
// Вероятность трёх и более бросков считаем до округления
const shotExamples = [{"name": "Ilya Mikheyev", "values": [21.0, 15.5, 31.3, 15.0, 8.1, 9.1], "three": 32.2}, {"name": "Carter Verhaeghe", "values": [32.5, 9.3, 14.7, 21.8, 10.9, 10.8], "three": 43.5}];
const format = (v, digits) => v.toFixed(digits).replace(".",",");
const count = n => new Intl.NumberFormat("ru-RU").format(n)+" "+(
  n%100>=11 && n%100<=14 ? "матчей" : n%10===1 ? "матч" : [2,3,4].includes(n%10) ? "матча" : "матчей");
const make = (name,cls,value) => {
  const el=document.createElement(name);
  el.className=cls;
  if(value!==undefined)el.textContent=value;
  if(name==="button")el.type="button";
  return el;
};

export default function modelOverview({parentElement,data}){
  const root=make("article","ice-model");
  root.setAttribute("aria-label","О модели ICE / EDGE");
  const keyPrefix=data.game?"match":"page";
  const goal=icon('<path d="M3 19V8q0-3 3-3h12q3 0 3 3v11H3Zm0-8h18M9 5v14m6-14v14"/><ellipse cx="12" cy="16" rx="3" ry="1.5" fill="currentColor"/>');
  const shield=icon('<path d="m12 2 9 4v5q0 7-9 11-9-4-9-11V6Z"/><path d="m8 12 3 3 5-6"/>');
  const metrics=[
    ["result",board,"Исход за 60 минут","Учитывает победы, ничьи и поражения каждой команды за пять последних матчей.","Команды"],
    ["team_shots",target,"Броски команды в створ","Берёт среднее число попаданий в створ за пять последних матчей команды."],
    ["team_goals",goal,"Голы команды","Берёт среднее число забитых шайб за пять последних матчей команды."],
    ["shots",target,"Броски игрока в створ","Берёт среднее за пять последних игр хоккеиста, включая матчи без бросков.","Игроки"],
    ["player_goals",goal,"Голы игрока","Берёт среднее за пять последних игр хоккеиста, включая матчи без голов."],
    ["time",clock,"Время на льду","Берёт среднее время на льду за пять последних матчей с участием игрока."],
    ["saves",shield,"Сейвы вратаря","Берёт среднее число сейвов за пять последних матчей вратаря. Учитывает и старты, и выходы на замену.","Вратари"]
  ];
  root.innerHTML=`<header class="about-hero">
    <div class="about-brand">ICE<i></i>EDGE</div>
    <h1>О модели</h1>
    <p>Модель оценивает шансы на победу и ничью, прогнозирует голы и броски в створ. Для каждого игрока она рассчитывает вероятность выхода на лёд и игровое время.</p>
    <div class="about-rule">${clock}60 минут без овертайма и буллитов</div>${artwork}
  </header>
  <section class="about-content">
    <div class="about-title"><h2>Как проверили прогноз</h2><span></span></div>
    <p class="about-intro"></p>
    <div class="about-columns"><span>Как прогнозирует базовая модель</span><span>Снижение ошибки</span></div>
    <div class="about-rows"></div>
    <section class="about-spread">
      <h2>Что даёт распределение вероятностей</h2>
      <ul class="about-benefits">
        <li>${target}<span><b>Вероятность событий.</b> Каков шанс, что игрок попадёт в створ хотя бы три раза?</span></li>
        <li>${icon('<path d="M3 16v-3m5 3V9m5 7V4m5 12V8m4 8v-3M2 20h20"/>')}<span><b>Неопределённость прогноза.</b> Насколько вероятны результаты, далёкие от среднего?</span></li>
        <li>${board}<span><b>Предполагаемая динамика матча.</b> По прогнозам бросков и голов можно оценить, ожидается ли активная игра и какая команда может чаще атаковать. Расчёт охватывает три периода в целом.</span></li>
      </ul>
      <div class="about-archive">Пример из архива · Броски в створ</div>
      <p>У обоих игроков в среднем <b>2,1 броска</b>. Сравните, как распределены шансы на разное число бросков.</p>
      <div class="about-bands">
        ${shotExamples.map(({name,values,three})=>`<div class="about-band">
          <b>${name}</b>
          <div class="about-bars" aria-label="Число бросков в створ">
            ${values.map((v,j)=>`<div class="about-prob ${j>=3?"central":""}"><strong>${format(v,1)}%</strong><i style="height:${v*1.65}px"></i><span>${j===5?"5+":j}</span></div>`).join("")}
          </div>
          <div class="about-three">3 броска и больше <b>${format(three,1)} %</b></div>
        </div>`).join("")}
      </div>
      <p>У Михеева самый вероятный результат — два броска. У Верхеги выше и шанс остаться без бросков, и шанс сделать три или больше. Одно среднее скрывает эту разницу.</p>
    </section>
    <div class="about-guide">
      <b>Что такое CRPS?</b> CRPS показывает, насколько близко к результату модель распределила шансы. Чем меньше число, тем лучше. Например, игрок бросил три раза. Если модель ожидала от двух до четырёх бросков, ошибка будет меньше, чем при прогнозе от шести до восьми.
    </div>
  </section>
  <footer>
    <div class="about-dates"></div>
    <div class="about-credits"><span>Исторические данные · <a href="https://moneypuck.com/data.htm" target="_blank" rel="noopener">MoneyPuck</a></span></div>
  </footer>`;
  const q=sel=>root.querySelector(sel);
  const old=parentElement.querySelector(".ice-model");
  const restore=old && old.dataset.gid===String(data.game);
  root.dataset.gid=String(data.game);
  const list=q(".about-rows");
  const toggle=(button,panel,show)=>{
    button.setAttribute("aria-expanded",String(show));
    panel.hidden=!show;
  };
  let groupName;
  const views=[];
  for(const [key,symbol,title,meaning,group] of metrics){
    if(group)groupName=group;
    if(!data.metrics[key])continue;
    if(groupName)list.append(make("h3","about-group",groupName));
    groupName=null;
    const row=make("section","about-row");
    const trigger=make("button","about-toggle");
    trigger.innerHTML=`<span class="about-icon">${symbol}</span><span class="about-item"><b>${title}</b><span>${meaning}</span></span>
      <span class="about-measure"><strong></strong><small></small></span>${arrow}`;
    const panel=make("div","about-detail");
    panel.id="about-"+keyPrefix+"-"+key;
    trigger.setAttribute("aria-controls",panel.id);
    trigger.dataset.metric=key;
    trigger.onclick=()=>{
      const open=panel.hidden;
      for(const v of views)toggle(v.trigger,v.panel,false);
      toggle(trigger,panel,open);
    };
    toggle(trigger,panel,Boolean(restore && old.querySelector('[data-metric="'+key+'"][aria-expanded=true]')));
    row.append(trigger,panel);list.append(row);
    views.push({key,trigger,panel});
  }
  const available=views.length>0;
  q(".about-title span").textContent=available?
    "Результаты проверки исследовательской версии · сезоны 2024/25–2025/26":"";
  q(".about-intro").textContent=!available ? "Данные проверки временно недоступны." :
    (views.length===metrics.length ?
      "Проверили семь показателей для команд, игроков и вратарей. " :
      "Доступна часть результатов проверки. ")+
    "Для каждого показателя сравнили ошибки ICE / EDGE и базовой модели на одних и тех же матчах. Проценты показывают, как изменилась ошибка.";
  q(".about-columns").hidden=!available;
  if(!available){
    for(const selector of [".about-archive",".about-bands",".about-spread > p"]){
      root.querySelectorAll(selector).forEach(el=>el.remove());
    }
  }
  for(const {key,trigger,panel:block} of views){
    const metric=data.metrics[key];
    const value=trigger.querySelector("strong"),sub=trigger.querySelector("small");
    const change=100*(metric.base-metric.value)/metric.base;
    value.textContent=(change>0?"↓ ":change<0?"↑ ":"")+format(Math.abs(change),1)+" %";
    value.dataset.trend=change>0?"lower":change<0?"higher":"equal";
    value.setAttribute("aria-label","Ошибка "+(change>0?"ниже на ":change<0?"выше на ":"без изменений ")+format(Math.abs(change),1)+" процента");
    sub.textContent=count(metric.games);
    const observations=key==="result"?"":(key==="saves"?" · выходов на лёд — ":" · прогнозов — ")+metric.observations.toLocaleString("ru-RU");
    block.append(make("b","","Ошибка "+metric.metric+" · чем меньше, тем лучше"),make("small","",count(metric.games)+observations));
    const max=Math.max(metric.value,metric.base);
    for(const [label,x] of [["ICE / EDGE",metric.value],["Базовая модель",metric.base]]){
      const line=make("div","about-score");
      const bar=make("i","");
      bar.style.width=(100*x/max)+"%";
      line.append(make("span","",label),bar,make("b","",key==="time"?format(x,2)+" с":format(x,4)));
      block.append(line);
    }
    block.append(make("p","",key==="result"?
      "NLL учитывает вероятность фактического исхода. Чем выше модель оценила его шансы, тем меньше ошибка.":
      "CRPS учитывает все вероятности прогноза. У базовой модели прогноз — одно число, поэтому её ошибка равна разнице между прогнозом и результатом по модулю."));
    if(["team_goals","team_shots","player_goals","saves"].includes(key)){
      block.append(make("p","","Если доступно меньше пяти игр, берём среднее по ним. Без истории используем среднее по лиге до дня матча."));
    }
    if(key==="shots")block.append(make("p","","Берём до пяти последних матчей с участием игрока. Выходы без бросков учитываем как ноль."));
    if(key==="result")block.append(make("p","","Для каждой команды считаем победы, ничьи и поражения за три периода. К каждому исходу прибавляем по одному случаю, чтобы у всех трёх оставался шанс. Затем усредняем оценки двух команд."));
    if(key==="time")block.append(make("p","","Учитываем до пяти предыдущих матчей с известным временем игрока. Если их меньше пяти, берём среднее по доступным играм."));
  }
  for(const [label,value] of data.dates){
    const stamp=make("div","");
    stamp.append(make("span","",label),make("strong","",value));
    q(".about-dates").append(stamp);
  }
  parentElement.replaceChildren(root);
}
