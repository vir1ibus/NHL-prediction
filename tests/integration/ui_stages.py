import hashlib
import http.client
import json
import sqlite3
import sys
import time
from contextlib import closing
from datetime import datetime
from pathlib import Path
from statistics import median

from browser_acceptance import BASE, CHROME, ROOT, check_page
from playwright.sync_api import sync_playwright

sys.path.insert(0, str(ROOT))
from config.paths import API_PORT
from services.ui_build import build_sha

OUT = ROOT / "runtime/comparison/primary"
REF = OUT / "baseline.json"
DB = ROOT / "data/database/forecasts.sqlite"
GAME = 2026020497


def browser(pw):
    return pw.chromium.launch(headless=True, executable_path=str(CHROME) if CHROME.is_file() else None,
        args=["--disable-background-networking", "--no-proxy-server",
              "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1"])


def context(engine, width=1440, height=900, theme="dark", touch=False):
    context = engine.new_context(viewport=dict(width=width, height=height), timezone_id="Europe/Moscow",
        color_scheme=theme, has_touch=touch, reduced_motion="no-preference", service_workers="block")
    context.set_default_timeout(10000)
    context.route("**/*", lambda route: route.continue_() if route.request.url.startswith(BASE + "/") else route.abort())
    return context


def find_player(page):
    page.get_by_role("combobox", name="Игрок", exact=True).fill("Parenteau")
    page.get_by_text("PA Parenteau", exact=True).click()
    page.locator(".ice-tile-player-button").first.wait_for()
    return page.locator('.ice-match-tile[data-game-id="2016021215"]')


def snapshot(*, check_payload=False):
    state = json.loads((ROOT / "data/forecasts/upcoming/current.json").read_bytes())["games"]
    releases = {}
    for game_id in range(2026020567, 2026021345):
        row = state[str(game_id)]
        releases[game_id] = row["jobs"][row["target"]["detail"]]["receipt"]["release_id"]
    result = {}
    with closing(sqlite3.connect(DB.as_uri()+"?mode=ro", uri=True, timeout=30)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        for game_id, version in releases.items():
            items = list(db.execute("SELECT kind,part,sha256 FROM forecasts WHERE game_id=? AND version=? "
                "AND kind IN ('live','live_r1') ORDER BY kind,part", (game_id,version)))
            if check_payload:
                payloads = db.execute("SELECT kind,part,payload FROM forecasts WHERE game_id=? AND version=? "
                                      "AND kind IN ('live','live_r1')", (game_id,version))
                actual = sorted((k,p,hashlib.sha256(raw).hexdigest()) for k,p,raw in payloads)
                assert actual==items, ("Несовпадение содержимого",game_id)
            keys = {(k,p) for k,p,s in items}
            assert {("live","card"),("live","summary"),("live","roster"),("live","team"),
                    ("live_r1","card"),("live_r1","score")} <= keys, game_id
            assert any(k=="live" and p.startswith("player/") for k,p in keys)
            result[str(game_id)] = [version,len(items),hashlib.sha256(json.dumps(items).encode()).hexdigest()]
    return result


def _get_json(api, path):
    api.request("GET",path)
    r=api.getresponse()
    assert r.status==200, (r.status,path)
    return json.loads(r.read())["data"]


def compare_api(data):
    current = {}
    with closing(http.client.HTTPConnection("127.0.0.1",API_PORT,timeout=30)) as api:
        info=_get_json(api, "/health")
        assert info["interface_source_sha256"]==build_sha(ROOT) and info["historical_serving_ready"]
        for i in range(0,len(data),40):
            ids=list(data)[i:i+40]
            cards=_get_json(api, "/api/match-centre/releases?ids="+",".join(ids))
            for game_id in ids:
                card=cards[game_id]
                assert card and card["release_id"]==data[game_id][0],game_id
                current[game_id]=card["probabilities"]
    return current


def benchmark(engine, stage):
    ctx=context(engine)
    page=ctx.new_page()
    grid=[]
    for i in range(6):
        start=time.perf_counter()
        page.goto(f"{BASE}/match?game_id={GAME}",wait_until="domcontentloaded")
        page.locator('.ice-match-tile[data-game-id="2026020497"]').wait_for()
        a=(time.perf_counter()-start)*1000
        page.locator(".ice-comparison .ice-chart-key").first.wait_for()
        b=(time.perf_counter()-start)*1000
        assert page.locator(".ice-navigation-complete").last.get_attribute("data-source-sha256")==build_sha(ROOT)
        check_page(page)
        if i:
            grid.append([round(a,2),round(b,2)])
    if stage in ("01","02","10"):
        page.goto(BASE+"/match?game_id=2016021215")
        tile=find_player(page)
        tile.scroll_into_view_if_needed()
        page.locator('[data-testid="stSidebar"]').screenshot(path=OUT/f"calendar-{stage}.png")
        check_page(page)
    ctx.close()
    return dict(times_ms=grid,median_ms=[round(median(x),1) for x in zip(*grid)])


def run(stage):
    OUT.mkdir(exist_ok=True,parents=True)
    data=snapshot(check_payload=stage=="10")
    api=compare_api(data)
    reference=dict(data=data,api=api)
    assert len(data)==len(api)==778
    if stage=="01" and not REF.exists():
        with REF.open("x", encoding="utf-8") as file:
            json.dump(reference,file)
    before=json.loads(REF.read_bytes())
    mismatches=[game_id for game_id in data if data[game_id]!=before["data"][game_id] or api[game_id]!=before["api"][game_id]]
    report=dict(stage=stage,at=datetime.now().astimezone().isoformat(),matched=len(data)-len(mismatches),
                changed=mismatches,rows=sum(v[1] for v in data.values()),build=build_sha(ROOT))
    report["payload_verified"]=stage=="10"
    print("Forecasts",report["matched"],report["rows"],flush=True)
    with sync_playwright() as pw:
        engine=browser(pw)
        report.update(benchmark(engine,stage))
        engine.close()
    (OUT/f"stage-{stage}.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(stage,report["median_ms"],"changes",mismatches[:5],flush=True)
    assert not mismatches


if __name__=="__main__":
    run(sys.argv[1])
