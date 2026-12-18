import json
import os
import re
import subprocess
import sys
import time
import traceback
from datetime import date
from functools import partial
from urllib.parse import parse_qs, urlsplit

import browser_acceptance as acceptance
from playwright.sync_api import expect, sync_playwright
from ui_stages import BASE, GAME, OUT, ROOT, browser, check_page, context, find_player

from config.paths import API_URL

acceptance.expect = expect
MATCH = f"/match?game_id={GAME}"
JASON, JAKE = 8480027, 8479979
NOTICE = "Не удалось открыть карточку игрока. Выберите игрока в составе"
ARCHIVE = "/match?game_id=2016021215"
PANEL = ".ice-player-panel:not([hidden])"
LIST = ".ice-match-list"
MARK = ".ice-navigation-complete"
HEAD = ".ice-centre-head"
PLOT = ".ice-comparison .ice-chart-key"
REPORT = []


def settled(page):
    page.locator(MARK).last.wait_for(state="attached")
    page.wait_for_function("""() => document.querySelector('[data-testid="stApp"]')?.dataset.testScriptState==='notRunning'
        && !document.documentElement.dataset.iceLoading""")
    check_page(page)


def visit(page, route):
    r = page.goto(BASE+route, wait_until="domcontentloaded")
    assert r.status == 200, r.status
    settled(page)


def link(page):
    return page.url.removeprefix(BASE)


def query(page):
    return parse_qs(urlsplit(page.url).query, keep_blank_values=True)


def expect_game(page, gid=GAME):
    page.locator(f'{HEAD}[data-game-id="{gid}"]').wait_for()
    assert page.locator(HEAD).count() == 1 and page.locator(MARK).last.get_attribute("data-game")==str(gid)
    assert "forecast_version" not in query(page)


def screen(page, name, player=None, gid=GAME):
    selector = PLOT if name=="overview" else ".ice-player-choice" if not player else f'{PANEL}[data-player-id="{player}"]'
    page.locator(selector).first.wait_for()
    settled(page)
    expect_game(page,gid)
    expected = {"game_id":[str(gid)]}
    if player:
        expected["player_id"] = [str(player)]
        page.locator(PANEL+" .ice-player-plot[aria-busy=false]").wait_for()
    else:
        assert not page.locator(PANEL).count(), link(page)
        if name=="rink":
            expected["tab"]=["players"]
    assert query(page)==expected, (query(page),expected)


def click_tab(page, name):
    page.locator(".st-key-ice_match_tabs").get_by_text(name,exact=True).click()


def screenshot(page, name):
    page.screenshot(path=OUT/(name+".png"),animations="disabled")


def record(page, label, theme, fn, route=None):
    item=dict(case=label,theme=theme,route=route or link(page),**page.viewport_size)
    try:
        extra=fn()
        if isinstance(extra,dict):
            item.update(extra)
        item["status"]="PASS"
    except Exception as exc:
        item.update(status="FAIL",reason=(str(exc) or traceback.format_exc())[:650])
        print(label, link(page),item["reason"],flush=True)
        try:
            screenshot(page,"failure-"+str(len(REPORT))+"-"+sys.argv[1])
        except Exception:
            pass
    item["result"]=link(page)
    REPORT.append(item)
    return item["status"]=="PASS"


def _views_steps(page, width, theme):
    visit(page,MATCH)
    for name,player in [("overview",None),("rink",None),("card",JASON)]:
        if name=="rink":
            click_tab(page,"Игроки")
        if player:
            chip=page.locator(f'.ice-player-choice[data-player-id="{player}"]')
            chip.tap() if width<769 else chip.press("Enter")
        for step in ("before","after"):
            if step=="after":
                page.reload(wait_until="domcontentloaded")
            screen(page,name,player)
            if player:
                page.locator(".ice-five-link").first.wait_for()
            page.wait_for_timeout(180)
            screenshot(page,f"{name}-{width}-{theme}-{step}")
            REPORT.append(dict(case=name+" "+step+" F5",route=link(page),theme=theme,status="PASS",**page.viewport_size))
    saved=page.evaluate("history.length")
    page.locator(PANEL+' [data-metric="goals"]').first.click()
    settled(page)
    assert page.evaluate("history.length")==saved
    page.locator(".ice-rink-back").click()
    screen(page,"rink")
    click_tab(page,"Обзор")
    screen(page,"overview")
    page.go_back(wait_until="commit")
    page.wait_for_timeout(300)
    screen(page,"rink")
    page.go_back(wait_until="commit")
    page.wait_for_timeout(300)
    screen(page,"card",JASON)
    page.go_forward(wait_until="commit")
    page.wait_for_timeout(300)
    screen(page,"rink")


def views(engine,width,theme):
    browser_context=context(engine,width,850,theme,touch=width<769)
    page=browser_context.new_page()
    steps = partial(_views_steps, page, width, theme)
    record(page,"Переходы, F5 и история",theme,steps,MATCH)
    browser_context.close()


def _routes_check(page, url, expected, i, width, theme):
    visit(page,url)
    if expected in ("conflict","malformed","absent"):
        label={"conflict":"В ссылке указаны разные матчи","malformed":"Не удалось открыть матч по этой ссылке.",
               "absent":"Матч отсутствует в загруженном календаре."}[expected]
        page.get_by_text(label,exact=True).first.wait_for()
        assert not page.locator(HEAD).count()
        if expected=="conflict":
            assert page.locator(".ice-calendar-link").get_attribute("href")=="/"
        return
    expect_game(page)
    if expected=="invalid":
        page.locator(".ice-player-choice").first.wait_for(state="attached")
        assert page.get_by_text(NOTICE,exact=True).count()==1 and page.locator(".ice-rink-notice").is_visible()
        assert not page.locator(PANEL).count()
        if i==0:
            screenshot(page,"invalid-player-"+str(width)+"-"+theme)
            page.reload()
            settled(page)
            expect_game(page)
            assert page.get_by_text(NOTICE,exact=True).count()==1
            page.locator(f'.ice-player-choice[data-player-id="{JASON}"]').click()
            screen(page,"card",JASON)
            assert not page.locator(".ice-rink-notice").is_visible()
    elif expected=="selected":
        page.locator('.ice-player-choice[data-player-id="8480027"][aria-pressed=true]').wait_for(state="attached")
        assert not page.locator(PANEL).count()
    else:
        screen(page,expected,expected if isinstance(expected,int) else None)


def routes(engine,paths,theme,width,short=False):
    browser_context=context(engine,width,850,theme)
    page=browser_context.new_page()
    base=f"game_id={GAME}"
    cases=[(base+"&"+s,"invalid") for s in ["player_id=abc&open_player=1","player_id=","player_id=9999999","player_id=8481582",
        "player_id=8480027&player_id=8479979","player_id=8479979&player_id=8480027","player_id=8480027&open_player=2",
        "player_id=8480027&open_player=1&open_player=0","player_id=8480027&open_player=0&open_player=1",
        "player_id=8480027&open_player="]]
    cases.extend([(base+"&player_id=8480027",JASON),(base+"&player_id=8479979&open_player=1",JAKE),
        (base+"&player_id=8480027&open_player=0","selected"),(base+"&tab=players","rink"),
        ("game_id=2026020424&"+base,"conflict"),(base+"&game_id=2026020424","conflict"),
        ("money_game_id=2026020424&nhl_game_id=2026020497","conflict"),(base+"&money_game_id=2026020424","conflict"),
        (base+"&nhl_game_id=2026020497&money_game_id=2026020497","overview"),
        (base+"&"+base,"overview"), ("money_game_id=2026020497","overview"),("nhl_game_id=2026020497","overview"),
        (base+"&player_id=8480027&player_id=8480027&open_player=1&open_player=1",JASON),
        (base+"&forecast_version=bad&unknown=xyz&mode=offline","overview"),
        ("game_id=9999020999","absent")])
    cases.extend([("game_id="+s,"malformed") for s in ["","202602049","2026020497a","2026020497+","202602049x","20260204971"]])
    for path in paths:
        for i,(params,expected) in enumerate(cases):
            if short and i not in (0,1,3,10,11,12,14,18,24,25):
                continue
            url=path+"?"+params
            check = partial(_routes_check, page, url, expected, i, width, theme)
            record(page,"Параметры "+str(expected),theme,check,url)
    browser_context.close()


def drawer(page, show=True):
    trigger=page.locator("[data-ice-open-drawer]")
    if not trigger.count():
        return
    if show and trigger.is_visible() and trigger.get_attribute("aria-expanded")!="true":
        trigger.tap() if page.viewport_size["width"]<769 else trigger.click()
        page.wait_for_timeout(240)
    elif not show and trigger.get_attribute("aria-expanded")=="true":
        page.keyboard.press("Escape")
        page.wait_for_timeout(220)


def choose(page, label, name, ident):
    box=page.get_by_role("combobox",name=label,exact=True)
    box.fill(name)
    page.locator(f'[role=option][data-id="{ident}"]').first.click()
    index=1 if label=="Игрок" else 0
    page.wait_for_function("args=>window[Symbol.for('ice-edge.calendar.date')]?.filters[args[0]]===args[1]",arg=[index,ident])
    settled(page)


def wait_board(page, filters):
    page.wait_for_function("expected=>JSON.stringify(window[Symbol.for('ice-edge.calendar.date')]?.filters)===JSON.stringify(expected)",arg=filters,timeout=5000)
    settled(page)
    return page.locator(LIST).get_attribute("data-day")


def _filters_boston(page, browser_context):
    visit(page,"/match?game_id=2026020567")
    drawer(page)
    choose(page,"Команда","Бостон","BOS")
    page.locator('.ice-match-tile[data-game-id="2026020567"]').click()
    page.wait_for_timeout(460)
    settled(page)
    today=wait_board(page,["BOS",None])
    page.reload()
    day=wait_board(page,["BOS",None])
    drawer(page)
    expect(page.get_by_role("combobox",name="Команда",exact=True)).to_have_value("Бостон Брюинз")
    expect_game(page,2026020567)
    assert today==day and page.locator(".ice-match-tile").count()==1
    other=browser_context.new_page()
    visit(other,link(page))
    expect_game(other,2026020567)
    wait_board(other,[None,None])
    other.close()
    page.locator(".st-key-ice_board_reset button").click()
    wait_board(page,[None,None])
    page.reload()
    wait_board(page,[None,None])


def _filters_combined(page):
    visit(page,MATCH)
    drawer(page)
    choose(page,"Игрок","Jason Robertson",JASON)
    day=wait_board(page,[None,JASON])
    page.reload()
    assert wait_board(page,[None,JASON])==day
    drawer(page)
    choose(page,"Команда","Даллас","DAL")
    page.reload()
    assert wait_board(page,["DAL",JASON])==day
    drawer(page)
    page.locator(".ice-tile-player-button").first.click()
    page.locator(PANEL).wait_for()
    screen(page,"card",JASON)
    page.locator(".ice-rink-back").click()
    screen(page,"rink")
    drawer(page)
    page.get_by_role("button",name="Следующий день").click()
    page.wait_for_function("day=>document.querySelector('.ice-match-list')?.dataset.day!==day",arg=day)
    settled(page)
    new_day=wait_board(page,["DAL",JASON])
    assert day!=new_day
    page.reload()
    assert wait_board(page,["DAL",JASON])==new_day
    assert page.locator(".ice-match-tile").count()==0
    drawer(page)
    page.locator(".st-key-ice_board_about button").click()
    page.locator(".ice-model").first.wait_for()
    page.keyboard.press("Escape")
    wait_board(page,["DAL",JASON])
    return {"day":day,"empty":new_day}


def _filters_back(page):
    visit(page,MATCH+"&player_id="+str(JASON))
    drawer(page)
    choose(page,"Игрок","Robertson",JASON)
    day=wait_board(page,[None,JASON])
    drawer(page,False)
    page.locator(".ice-five").get_by_text("Дома",exact=True).first.click()
    target=page.locator('.ice-five [data-game-id="2026020424"] a')
    target.scroll_into_view_if_needed()
    top=page.locator('[data-testid="stMain"]').evaluate("n=>n.scrollTop")
    target.click()
    page.wait_for_url("**/match?game_id=2026020424*")
    screen(page,"card",JASON,2026020424)
    page.go_back()
    assert wait_board(page,[None,JASON])==day
    screen(page,"card",JASON)
    page.locator('.ice-five button[aria-pressed=true]').get_by_text("Дома",exact=True).or_(
        page.locator('.ice-five button[aria-pressed=true]').filter(has_text="Дома")).first.wait_for()
    page.locator(".ice-five-link").first.wait_for()
    page.wait_for_timeout(360)
    y=page.locator('[data-testid="stMain"]').evaluate("n=>n.scrollTop")
    assert abs(top-y)<50, (top,y)
    return dict(scroll=[top,y])


def filters(engine,width,theme):
    browser_context=context(engine,width,850,theme,touch=width<769)
    page=browser_context.new_page()
    boston = partial(_filters_boston, page, browser_context)
    record(page,"Бостон, чистая вкладка и сброс",theme,boston,"/match?game_id=2026020567")
    combined = partial(_filters_combined, page)
    record(page,"Игрок, оба фильтра, карточка, пустой день и окно модели",theme,combined,MATCH)
    back = partial(_filters_back, page)
    record(page,"История игрока, Дома, возврат к дате и прокрутке",theme,back,MATCH+"&player_id="+str(JASON))
    browser_context.close()


def extra_checks(engine,key):
    if key=="filters":
        for width,theme in [(1440,"light"),(390,"dark")]:
            filters(engine,width,theme)
    elif key=="errors":
        errors(engine)
    elif key=="layout":
        layout(engine)
    elif key=="motion":
        motion(engine)
    elif key=="model":
        model(engine)
    elif key=="interactions":
        interactions(engine)
    elif key=="edges":
        edges(engine)
    else:
        raise ValueError(key)


def _errors_status(page, theme, viewport_width):
    visit(page,MATCH)
    expect_game(page)
    page.evaluate("theme=>localStorage.setItem('ice-edge:theme:v1:/',theme)",theme)
    for path in ["/missing-ice", "/missing-ice/?game_id=2026020497", "/feature/not-found?test=123"]:
        response=page.goto(BASE+path)
        assert response.status==404 and link(page)==path, (response.status,page.url)
        assert page.locator("h1").inner_text()=="Страница не найдена"
        assert not page.locator(".ice-match-tile,.ice-comparison,.ice-centre-head").count()
        assert page.locator("html").get_attribute("data-ice-theme")==theme
        assert not page.evaluate("document.documentElement.scrollWidth>innerWidth")
        if path.startswith("/missing-ice/"):
            screenshot(page,f"404-{viewport_width}-{theme}")
            response=page.reload()
            assert response.status==404 and link(page)==path
            assert page.locator("main a").get_attribute("href")=="/"
            page.locator("main a").click()
            settled(page)
            assert link(page)=="/"
            response=page.go_back()
            assert link(page)==path and (not response or response.status==404)
    for path in ["/", "/match", "/model"]:
        visit(page,path)
        assert page.locator(MARK).count()
    for path in ["/_stcore/health","/_stcore/host-config","/favicon.png"]:
        response=page.request.get(BASE+path,max_redirects=0)
        assert response.status==200, (response.status, path)
    return dict(http=404,checked=["/missing-ice","/missing-ice/?game_id=2026020497","/feature/not-found?test=123","F5","/","Назад","/match","/model","/_stcore/health","/_stcore/host-config","/favicon.png"])


def errors(engine):
    for viewport_width in [390,820,1440]:
        for theme in ["light","dark"]:
            browser_context=context(engine,viewport_width,840,theme,touch=viewport_width==390)
            page=browser_context.new_page()
            status = partial(_errors_status, page, theme, viewport_width)
            record(page,"Статус HTTP, кнопка, история и служебные адреса",theme,status,"/missing-ice/?game_id=2026020497")
            browser_context.close()


BOUNDS="""() => {
 const errors=[], widths=[], tags=new Set(), active=[];
 const box=e=>e.getBoundingClientRect();
 const screen=document.querySelector('[data-testid="stMain"]');
 const board=document.querySelector('.st-key-ice_board_scroll');
 const list=document.querySelector('.ice-match-list');
 for(const el of [document.documentElement,screen,board,list]) {
   if(el.scrollWidth>el.clientWidth+1)errors.push([el.className,el.scrollWidth,el.clientWidth]);
 }
 const all=[...document.querySelectorAll('.ice-match-tile')];
 for(const tile of all){
   const b=box(tile);
   widths.push(Math.round(b.width));
   active.push(tile.getAttribute('aria-current')==='true');
   if(b.left<0 || b.width<150 || b.right>innerWidth || tile.scrollWidth>tile.clientWidth+1)
     errors.push(['card',b.left,b.right,b.width,tile.scrollWidth]);
   const leaves=Array.from(tile.querySelectorAll('span,strong')).filter(e=>e.childElementCount===0&&e.textContent);
   for(const [i,t] of leaves.entries()){
     const r=box(t);
     if(r.left<b.left-1 || r.right>b.right+1 || r.bottom>b.bottom+1 || r.width<1 ||
         (t.clientWidth && t.scrollWidth>t.clientWidth+1))errors.push([t.textContent,r.right,b.right]);
     if(t.matches('.ice-ending'))tags.add(t.textContent);
     for(const other of leaves.slice(0,i)){
       const x=box(other);
       if(Math.min(r.right,x.right)-Math.max(r.left,x.left)>1 && Math.min(r.bottom,x.bottom)-Math.max(r.top,x.top)>1)
          errors.push(['overlap',t.textContent,other.textContent]);
     }
   }
 }
 return {errors,widths,active,labels:[...tags],vertical:board.scrollHeight>board.clientHeight,
   overflowY:getComputedStyle(board).overflowY,day:list.dataset.day};
}"""


def _layout_check(viewport_width, viewport_height, page, filtered, theme, route):
    mobile=viewport_width<=768 or (viewport_height<=500 and viewport_width<=900)
    page.wait_for_timeout(55)
    if mobile and page.locator("[data-ice-open-drawer]").get_attribute("aria-expanded")!="true":
        page.locator("[data-ice-open-drawer]").tap()
        page.wait_for_timeout(150)
    assert page.locator(".ice-match-tile").first.is_visible()
    bounds=page.evaluate(BOUNDS)
    assert bounds["widths"] and not bounds["errors"],bounds["errors"][:2]
    assert True in bounds["active"]
    if bounds["vertical"]:
        assert bounds["overflowY"] in ("auto","scroll")
    if filtered:
        tile=page.locator('.ice-match-tile[data-game-id="2016021215"]')
        assert tile.locator(".ice-tile-time").inner_text()=="8 апреля"
        assert tile.locator(".ice-tile-odds").count()==3
        assert tile.locator(".ice-tile-score").all_text_contents()==["2","1"]
        assert tile.locator(".ice-final").is_visible() and page.locator(".ice-tile-player-button").first.is_visible()
        if viewport_width in (320,390,768,1052,1440) or viewport_height==490:
            screenshot(page,f"archive-{viewport_width}-{viewport_height}-{theme}")
    if route==MATCH:
        assert "МСК" in page.locator('.ice-match-tile[aria-current] .ice-tile-time').inner_text()
    return bounds


def layout(engine):
    sizes=[(i,840) for i in (320,390,439,440,441,599,600,601,679,680,681,759,760,761,767,768,769,770,820,
                              899,900,901,1024,1052,1059,1060,1061,1099,1100,1101,1200,1440)]
    sizes.extend([(899,490),(900,490),(901,490),(820,499),(820,500),(820,501)])
    for theme in ("light","dark"):
        browser_context=context(engine,1440,840,theme,touch=True)
        page=browser_context.new_page()
        for route,filtered in [(ARCHIVE,True),(MATCH,False),("/match?game_id=2026021200",False),(ARCHIVE,False)]:
            page.set_viewport_size(dict(width=1440,height=840))
            visit(page,route)
            if filtered:
                find_player(page).wait_for()
                settled(page)
            else:
                page.locator(".ice-match-tile").first.wait_for()
            for viewport_width,viewport_height in sizes:
                page.set_viewport_size(dict(width=viewport_width,height=viewport_height))
                check = partial(_layout_check, viewport_width, viewport_height, page, filtered, theme, route)
                record(page,"Календарь с PA Parenteau" if filtered else "Календарь без фильтров",theme,check,route)
        browser_context.close()


def _motion_verify(page,on,move=True):
    rink=page.locator(".ice-edge-rink")
    expect(rink).to_have_attribute("data-mode","interactive" if on else "reduced")
    puck=rink.locator('[data-ice="puck"]')
    assert puck.evaluate("el=>getComputedStyle(el).visibility") == ("visible" if on else "hidden")
    if not move:
        return
    # Сначала сверяем вкладки, затем прокручиваем активную страницу
    page.bring_to_front()
    main = page.locator('[data-testid="stMain"]')
    main.evaluate("el => el.scrollTop = 0")
    if on:
        expect(rink).to_have_attribute("data-progress", "0")
    old = puck.get_attribute("transform")
    main.evaluate("el => el.scrollTop = (el.scrollHeight - el.clientHeight) * .6")
    if on:
        expect(puck).not_to_have_attribute("transform", old)
    else:
        # При отключённой анимации позиция должна сохраниться
        # после отрисовки
        page.wait_for_timeout(150)
    assert main.evaluate("el => el.scrollTop") > 3
    new = puck.get_attribute("transform")
    assert (old != new) == on, (old, new, on)
    main.evaluate("el => el.scrollTop = 0")
    if on:
        expect(rink).to_have_attribute("data-progress", "0")


def _motion_settings(page):
    page.locator(".st-key-ice_centre_nav [data-testid=stPopoverButton]").click()
    button=page.locator("#ice-motion")
    button.wait_for()
    return button


def _motion_run(page, viewport_width, theme, browser_context):
    visit(page,MATCH)
    _motion_verify(page,True)
    switch=_motion_settings(page)
    expect(switch).to_be_checked()
    switch.tap() if viewport_width==390 else switch.press("Space")
    expect(switch).not_to_be_checked()
    slider=page.locator("#ice-transparency")
    slider.press("ArrowRight")
    expect(slider).to_have_value("55")
    page.locator("[data-ice-reset-fill]").click()
    expect(slider).to_have_value("50")
    expect(switch).not_to_be_checked()
    page.keyboard.press("Escape")
    _motion_verify(page,False)
    page.reload()
    settled(page)
    _motion_verify(page,False)
    expect(_motion_settings(page)).not_to_be_checked()
    page.keyboard.press("Escape")
    drawer(page)
    drawer(page,False)
    page.locator(".st-key-ice_centre_nav [data-ice-theme-trigger]").click()
    newtheme="dark" if theme=="light" else "light"
    page.locator(f'.st-key-ice_centre_nav [data-ice-theme-choice="{newtheme}"]').click()
    expect(page.locator("html")).to_have_attribute("data-ice-theme",newtheme)
    click_tab(page,"Игроки")
    screen(page,"rink")
    _motion_verify(page,False)
    other=browser_context.new_page()
    visit(other,"/model")
    _motion_verify(other,False)
    visit(other,MATCH+"&player_id="+str(JAKE))
    screen(other,"card",JAKE)
    _motion_verify(other,False)
    switch=_motion_settings(other)
    expect(switch).not_to_be_checked()
    for _ in range(3):
        switch.click()
    expect(switch).to_be_checked()
    other.keyboard.press("Escape")
    _motion_verify(other,True)
    _motion_verify(page,True)
    other.emulate_media(reduced_motion="reduce")
    _motion_verify(other,False)
    expect(_motion_settings(other)).to_be_disabled()
    other.keyboard.press("Escape")
    other.emulate_media(reduced_motion="no-preference")
    _motion_verify(other,True)
    other.close()
    page.reload()
    settled(page)
    _motion_verify(page,True)
    expect(_motion_settings(page)).to_be_checked()
    page.keyboard.press("Escape")
    return dict(movement=["on","off","F5","theme","drawer","/model","new tab","toggle","system","F5"])


def motion(engine):
    for viewport_width,theme in [(1440,"light"),(390,"dark")]:
        browser_context=context(engine,viewport_width,780,theme,touch=viewport_width==390)
        page=browser_context.new_page()
        run = partial(_motion_run, page, viewport_width, theme, browser_context)
        record(page,"Анимация, прозрачность, системная настройка и синхронизация вкладок",theme,run,MATCH)
        browser_context.close()


def historical_variants():
    script = """import sys, json
from pathlib import Path
sys.path[:0]=['app/interface','engine']
from ice_edge.about import comparisons
all_rows=json.loads(Path('models/training/serving/evaluation.json').read_bytes())['published']['paired_differences.csv']
one=[r for r in all_rows if r['comparison_id']=='TEAM_GOALS_MARGINAL']
wrong=[r|dict(evaluation_version='different') for r in all_rows]
print(json.dumps({tag:comparisons(rows) for tag,rows in [('full',all_rows),('one',one),('empty',[]),('wrong',wrong)]}))
"""
    return json.loads(subprocess.check_output([os.environ.get("ICE_TEST_PYTHON","python"),"-B","-c",script],cwd=ROOT))


def _model_render(page, viewport_width, route):
    visit(page,route)
    if route!="/model":
        drawer(page)
        page.locator(".st-key-ice_board_about button").click()
    page.locator(".ice-model").wait_for()
    page.locator(".about-toggle").first.wait_for()
    assert page.locator(".about-toggle").count()==7
    assert "исследовательской версии" in page.locator(".about-title").inner_text()
    assert "2024/25–2025/26" in page.locator(".about-title").inner_text()
    assert page.locator(".about-measure strong").count()==7
    dates=page.locator(".about-dates").inner_text()
    if route=="/model":
        assert "Этот прогноз" not in dates
    if route==ARCHIVE:
        assert "опубликован" not in dates and "Восстановлен по архиву" in dates,dates
    if route=="/match?game_id=2026021200":
        assert "опубликован" in dates,dates
    values=page.locator(".about-measure strong").all_text_contents()
    assert sorted([float(re.search(r"\d+,\d+",v)[0].replace(",",".")) for v in values])==sorted([4.4,36.0,36.1,46.1,51.0,30.9,36.3])
    if route in ("/model",MATCH):
        screenshot(page,f"model-{viewport_width}-"+("page" if route=="/model" else "dialog"))
    page.locator(".about-toggle").first.click()
    assert page.locator(".about-detail:visible").count()==1
    return dict(dates=dates,values=values)


def _model_controlled(browser_context, route, script, variants, tag, count):
    q=browser_context.new_page()
    root="main" if route=="/model" else "dialog"
    q.set_content(f'<{root} open></{root}>')
    q.add_script_tag(content=script)
    q.evaluate("""([el,data])=>modelOverview({parentElement:document.querySelector(el),data})""",
               [root,dict(metrics=variants[tag],dates=[],game=None if root=="main" else GAME)])
    text=q.locator(".ice-model").inner_text()
    assert q.locator(".about-toggle").count()==count
    if count==1:
        assert "Доступна часть" in text and "семь" not in text and "Голы команды" in text
    if count==0:
        assert "%" not in text and "семь" not in text and "недоступны" in text
    q.close()
    return dict(confirmed=count,fixture=tag)


def model(engine):
    variants=historical_variants()
    script=(ROOT/"app/interface/ice_edge/about.mjs").read_text("utf-8").replace("export default function modelOverview","function modelOverview")
    for viewport_width,theme in [(1440,"dark"),(390,"light")]:
        browser_context=context(engine,viewport_width,840,theme,touch=viewport_width==390)
        page=browser_context.new_page()
        for route in ["/model",MATCH,ARCHIVE,"/match?game_id=2026021200","/match?game_id=9999020999"]:
            record(page,"О модели",theme,lambda:_model_render(page, viewport_width, route),route)
        for route in ["/model",MATCH]:
            for tag,count in [("full",7),("one",1),("empty",0),("wrong",0)]:
                controlled = partial(_model_controlled, browser_context, route, script, variants, tag, count)
                record(page,"Изолированная проверка компонента "+tag,theme,controlled,route)
        browser_context.close()


def _interactions_charts(page, viewport_width):
    visit(page,MATCH)
    screen(page,"overview")
    case=dict(name=f"interaction-{viewport_width}",screenshots=[])
    before=page.evaluate("history.length")
    acceptance.check_teams(page,GAME,case,OUT)
    page.locator(".ice-score-toggle").click()
    cell=page.locator('.ice-score-cell[data-home="2"][data-away="1"]')
    cell.click()
    assert "2:1" in page.locator(".ice-score-result").inner_text()
    cell.press("ArrowRight")
    page.keyboard.press("Enter")
    assert "2:2" in page.locator(".ice-score-result").inner_text()
    page.keyboard.press("Escape")
    assert page.evaluate("history.length")==before and link(page)==MATCH
    click_tab(page,"Игроки")
    screen(page,"rink")
    for goalie in [False,True]:
        acceptance.check_player(page,GAME,case,OUT,goalie)
        screen(page,"rink")
    click_tab(page,"Обзор")
    screen(page,"overview")
    return case


def _interactions_tab(page, browser_context, viewport_width):
    target=page.locator(".ice-recent a:visible").first
    to=target.get_attribute("href")
    assert target.get_attribute("target")=="_blank"
    with browser_context.expect_page() as info:
        target.tap() if viewport_width==390 else target.click()
    new=info.value
    settled(new)
    assert link(page)==MATCH and link(new)==to
    expect_game(new,int(query(new)["game_id"][0]))
    expect_game(page)
    new.close()
    return dict(opened=to)


def _interactions_check(page, url, pid, day):
    visit(page,url)
    game_id=int(query(page)["game_id"][0])
    screen(page,"card" if pid else "overview",pid,game_id)
    actual=page.locator(".ice-centre-head time").inner_text()
    assert date.fromisoformat(day).strftime("%d.%m.%Y") in actual,(actual,day)
    return dict(gid=game_id,pid=pid,day=day)


def interactions(engine):
    for viewport_width,theme in [(1440,"dark"),(390,"light")]:
        browser_context=context(engine,viewport_width,840,theme,touch=viewport_width==390)
        page=browser_context.new_page()
        charts = partial(_interactions_charts, page, viewport_width)
        record(page,"Графики, счёт, поиск и карточки обоих амплуа",theme,charts,MATCH)
        visit(page,MATCH)
        page.locator(".ice-recent a").first.wait_for()
        tab = partial(_interactions_tab, page, browser_context, viewport_width)
        record(page,"Очная встреча в отдельной вкладке",theme,tab,MATCH)
        if viewport_width==1440:
            all_links=page.locator(".ice-recent a").evaluate_all("""a=>a.map(e=>[e.getAttribute("href"),e.querySelector('time').dateTime,null])""")
            assert len(all_links)==15
            for player_id in (JASON,JAKE):
                visit(page,MATCH+f"&player_id={player_id}")
                screen(page,"card",player_id)
                page.locator(".ice-five-link").first.wait_for()
                rows=page.locator(".ice-five-link").evaluate_all("""a=>a.map(e=>[e.getAttribute("href"),e.querySelector('time').dateTime])""")
                assert len(rows)==5
                all_links.extend([[url,day,player_id] for url,day in rows])
            for url,day,player_id in all_links:
                check = partial(_interactions_check, page, url, player_id, day)
                record(page,"История игрока" if player_id else "История команд",theme,check,url)
        browser_context.close()


def _edges_fact(page):
    for game_id in [GAME,2026020495,2026020482,2026020549,2026020561,2026020550,2026020552,2026020520,2026020521,2026020513,2016021215,2012020707]:
        route=f"/match?game_id={game_id}&tab=players"
        visit(page,route)
        candidate=page.locator('.ice-rink-group:not([data-group="G"]) .ice-player-choice[data-played=true]:not([aria-label*="шанс выйти на лёд"]):not([aria-label*="Кандидат"])').first
        if candidate.count():
            player_id=int(candidate.get_attribute("data-player-id"))
            visit(page,f"/match?game_id={game_id}&player_id={player_id}")
            screen(page,"card",player_id,game_id)
            assert not page.locator(".ice-rink-notice").is_visible()
            assert page.locator(PANEL+" .ice-player-appearance").is_visible()
            assert not page.locator(PANEL+" .ice-chart-key").count()
            screenshot(page,"fact-only")
            return dict(route=link(page),pid=player_id,gid=game_id)
    raise AssertionError("Нет полевого игрока с фактами без прогноза в выбранных матчах")


def _edges_reopen(page):
    visit(page,MATCH+f"&player_id={JASON}&open_player=1")
    screen(page,"card",JASON)
    page.locator(".ice-rink-back").click()
    click_tab(page,"Обзор")
    screen(page,"overview")
    click_tab(page,"Игроки")
    screen(page,"rink")
    page.locator(f'.ice-player-choice[data-player-id="{JAKE}"]').click()
    screen(page,"card",JAKE)
    page.locator(PANEL).press("Escape")
    screen(page,"rink")
    page.reload()
    screen(page,"rink")
    visit(page,MATCH+f"&player_id={JASON}&open_player=0")
    page.locator(".ice-rink-open-player").click()
    screen(page,"card",JASON)
    page.reload()
    screen(page,"card",JASON)


def _edges_normal(page):
    visit(page,MATCH)
    choose(page,"Игрок","Jason Robertson",JASON)
    page.locator('.ice-match-tile[aria-current="true"]').click()
    page.locator(".ice-player-choice").first.wait_for()
    settled(page)
    assert not page.locator(PANEL).count() and query(page)["open_player"]==["0"]
    page.reload()
    page.locator(".ice-player-choice").first.wait_for()
    assert not page.locator(PANEL).count()
    wait_board(page,[None,JASON])
    page.locator(".ice-tile-player-button").first.click()
    screen(page,"card",JASON)
    page.locator(".ice-rink-back").click()
    click_tab(page,"Обзор")
    screen(page,"overview")
    page.reload()
    screen(page,"overview")
    wait_board(page,[None,JASON])


def _edges_model_return(page):
    visit(page,"/model")
    page.locator(".st-key-ice_board_return button").click()
    page.wait_for_url(BASE+"/")
    settled(page)
    page.locator(".ice-match-tile").first.wait_for()
    assert not page.locator(".ice-model").count()


def _edges_api(page, route):
    response=page.request.get(API_URL+route,max_redirects=0)
    assert response.status==422,response.status
    return dict(http=422,result=route)


def edges(engine):
    browser_context=context(engine,1440,840,"light")
    page=browser_context.new_page()
    fact = partial(_edges_fact, page)
    record(page,"Подтверждённое участие без именного прогноза","light",fact,MATCH)
    reopen = partial(_edges_reopen, page)
    record(page,"Старая ссылка, смена вкладок и повторное открытие","light",reopen,MATCH+f"&player_id={JASON}&open_player=1")
    normal = partial(_edges_normal, page)
    record(page,"Два способа открытия из календаря и F5","light",normal,MATCH)
    model_return = partial(_edges_model_return, page)
    record(page,"Возврат к календарю из модели","light",model_return,"/model")
    for route in ["/api/match-centre/releases/abc","/api/match-centre/releases?ids=bad",
                  f"/api/match-centre/releases/{GAME}/players/bad?side=HOME&version="+"0"*64,
                  "/api/match-centre/selection/notanumber"]:
        api = partial(_edges_api, page, route)
        record(page,"Типы параметров API","light",api,route)
    browser_context.close()


def main():
    key=sys.argv[1]
    OUT.mkdir(exist_ok=True,parents=True)
    with sync_playwright() as pw:
        engine=browser(pw)
        try:
            if key=="smoke":
                views(engine,1440,"dark")
                routes(engine,["/match"],"dark",1440,True)
            elif key=="routes":
                for path,theme,width in [("/","light",820),("/match","dark",1440),("/model","dark",390)]:
                    routes(engine,[path],theme,width)
            elif key=="views":
                for viewport_width in [390,768,769,820,1440]:
                    views(engine,viewport_width,"light" if viewport_width in (390,769,1440) else "dark")
            else:
                extra_checks(engine,key)
        finally:
            engine.close()
            (OUT/f"checks-{key}.json").write_text(json.dumps(REPORT,ensure_ascii=False,indent=2),encoding="utf-8")
    n=sum(item["status"]=="PASS" for item in REPORT)
    print(key,n,len(REPORT),flush=True)
    assert n==len(REPORT) and n


if __name__=="__main__":
    main()
