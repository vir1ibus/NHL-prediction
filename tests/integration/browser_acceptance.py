import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "engine")]

from config.paths import SITE_URL as BASE
from ice_engine.sources.teams import CLUBS
from services.releases import load_index
from services.releases import published
from services.fixtures import eligible
from services.fixtures import load_calendar
from services.fixtures import now_utc
from services.ui_build import BUILD, build_sha

try:
    from playwright.sync_api import expect, sync_playwright
except ImportError:
    expect = sync_playwright = None

CHROME = Path("C:/Program Files/Google/Chrome/Application/chrome.exe")
FINISHED = 2026020497
TEAMS = {FINISHED: ["Dallas Stars", "Toronto Maple Leafs"]}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def shot(target, output, case, name):
    path = output / f"{case['name']}-{name}.png"
    target.screenshot(path=path, animations="disabled")
    case["screenshots"].append(path.name)


def check_page(page):
    failures = page.locator('[data-testid="stException"], [data-testid="stAlertContentError"], .ice-player-retry')
    require(not failures.count(), failures.all_text_contents())


def open_match(page, gid, case, version=None):
    query = f"&forecast_version={version}" if version else ""
    page.goto(f"{BASE}/match?game_id={gid}{query}", wait_until="domcontentloaded")
    ready = page.locator(f'.ice-navigation-complete[data-game="{gid}"]')
    ready.wait_for(state="attached")
    case["url"] = page.url
    for field in ("build", "source", "source-sha256", "version"):
        case[field] = ready.get_attribute(f"data-{field}")
    require(case["source"] == "live", "Ожидаем рабочий источник данных")
    require(case["build"] == BUILD and case["source-sha256"] == build_sha(ROOT),
            "Запущенная сборка отличается от проверяемой")
    check_page(page)


def overview(page, gid, case, expected):
    header = page.locator(f'.ice-centre-head[data-game-id="{gid}"]')
    expect(header).to_have_attribute("aria-label", " — ".join(TEAMS[gid]))
    outcome = page.locator(".ice-centre-outcome")
    expect(outcome).to_be_visible()
    release = outcome.get_attribute("data-release") or ""
    case["release"] = release
    require(re.fullmatch("[0-9a-f]{64}", release) and release.startswith(expected),
            f"Ожидали выпуск {expected}, получили {release}")
    require(release == case["version"], "Выпуск в заголовке навигации и прогнозе различается")
    case["header"] = header.inner_text()
    probabilities = outcome.locator("[data-outcome] strong").all_text_contents()
    case["probabilities"] = probabilities
    require(len(probabilities) == 3 and all(p.endswith("%") for p in probabilities), probabilities)
    values = [float(p[:-1].replace(",", ".")) for p in probabilities]
    require(all(0 <= p <= 100 for p in values) and abs(sum(values) - 100) < 0.2, probabilities)
    shots = page.locator(".ice-regulation-shots span")
    observed = outcome.locator(".ice-result-observed")
    if gid == FINISHED:
        expect(header).to_contain_text("Завершён")
        expect(header.locator(".ice-centre-score strong")).to_have_text("3:0")
        expect(shots).to_have_text(["Dallas Stars 21", "Toronto Maple Leafs 30"])
        expect(observed).to_have_attribute("data-outcome", "home_win")
    else:
        expect(header).to_contain_text("Начало матча")
        expect(shots).to_have_count(0)
        expect(observed).to_have_count(0)
    case["shots"] = shots.all_text_contents()
    case["observed"] = observed.all_text_contents()
    return release


def check_teams(page, gid, case, output):
    chart = page.locator(".ice-comparison").first
    expect(chart.locator(".ice-chart-key")).to_be_visible()
    shot(page, output, case, "overview")
    chart.locator('.ice-team-toolbar [data-option="line"]').click()
    names = chart.locator(".ice-key-name")
    expect(names).to_have_text(TEAMS[gid])
    case["teams"] = names.all_text_contents()
    chart.locator('[data-category="25"]').click()
    result = chart.locator(".ice-dist-result")
    expect(result.locator("span")).to_have_count(2)
    expect(result.locator("strong")).to_contain_text("25")
    case["distribution"] = result.inner_text()
    shot(chart, output, case, "teams")


def check_player(page, gid, case, output, goalie):
    role = "goalie" if goalie else "skater"
    group = "G" if goalie else "F"
    search = page.locator(".ice-player-search")
    search.fill("")
    if gid == FINISHED:
        player_id = "8479979" if goalie else "8480027"
        if not goalie:
            search.fill("Jason Robertson")
            expect(page.locator('.ice-player-choice[data-hit="true"]')).to_have_attribute("data-player-id", player_id)
        chip = page.locator(f'.ice-rink-group[data-group="{group}"] .ice-player-choice[data-player-id="{player_id}"]')
    else:
        # Берём игрока с именным прогнозом.
        # Место неизвестного запасного пропускаем
        label = "Шанс старта" if goalie else "шанс выйти на лёд"
        chip = page.locator(f'.ice-rink-group[data-group="{group}"] .ice-player-choice[aria-label*="{label}"]:visible').first
        player_id = chip.get_attribute("data-player-id") or ""
        require(re.fullmatch("[1-9][0-9]{5,9}", player_id), f"Неверный номер игрока {player_id}")
    chip.click()
    panel = page.locator(f'.ice-player-panel[data-player-id="{player_id}"]')
    expect(panel).to_be_visible()
    metric = "saves" if goalie else "shots"
    panel.locator(f'.ice-player-settings [data-metric="{metric}"]').click()
    if goalie:
        panel.locator('.ice-player-settings [data-option="if_start"]').click()
    plot = panel.locator('.ice-player-plot[aria-busy="false"]')
    expect(plot.locator(".ice-chart-key")).to_be_visible()
    fact = plot.locator(".ice-key-fact")
    expect(panel.locator(".ice-five tbody tr")).to_have_count(5)
    if gid == FINISHED:
        expect(fact).to_contain_text("30 сейвов" if goalie else "Факт: 2 броска")
    else:
        expect(fact).to_have_count(0)
        expect(plot.locator(".ice-keeper-observed")).to_have_count(0)
    case[role] = {"id": player_id, "name": panel.locator("h2").inner_text(), "metric": metric,
                  "legend": plot.locator(".ice-chart-key").inner_text(), "facts": fact.all_text_contents()}
    shot(panel, output, case, role)
    if gid == FINISHED and goalie:
        panel.locator('.ice-player-settings [data-option="if_relief"]').click()
        observed = plot.locator(".ice-keeper-observed")
        expect(observed).to_contain_text("Сейвы 30")
        expect(observed).to_contain_text("прогноз на замену неприменим")
        expect(fact).to_have_count(0)
        case[role]["relief"] = observed.inner_text()
        shot(plot, output, case, "relief")
    check_page(page)
    panel.locator(".ice-rink-back").click()
    expect(panel).to_be_hidden()
    expect(search).to_be_visible()


def check_match(page, gid, expected, case, output):
    # Открываем страницу без указания версии и проверяем,
    # не появился ли старый прогноз по умолчанию
    open_match(page, gid, case)
    release = overview(page, gid, case, expected)
    check_teams(page, gid, case, output)
    page.get_by_text("Игроки", exact=True).first.click()
    for goalie in (False, True):
        check_player(page, gid, case, output, goalie)
    page.get_by_text("Обзор", exact=True).first.click()
    returned = {"version": case["version"]}
    overview(page, gid, returned, release)
    for field in ("shots", "probabilities", "observed"):
        require(case[field] == returned[field], f"После возврата изменились данные {field}")
    case["returned"] = returned["release"]
    shot(page, output, case, "return")


def check_legacy_url(page, case, output):
    # Прежняя ссылка ведёт к актуальному прогнозу матча
    open_match(page, FINISHED, case, "0" * 64)
    overview(page, FINISHED, case, "bf3969cf")
    require("forecast_version" not in page.url, "В адресе осталась версия")
    shot(page, output, case, "current")


def _record_response(probes, case, passed, r):
    path = r.url.removeprefix(BASE).split("?", 1)[0]
    if not r.url.startswith(BASE + "/"):
        return
    if r.status == 404 and path in ("/match/_stcore/health", "/match/_stcore/host-config"):
        probes.add(path.removeprefix("/match"))
    elif r.status >= 400:
        case["errors"].append(f"HTTP {r.status} {r.url}")
    elif r.status == 200:
        passed.add(path)


def run_case(context, report, output, name, gid, version):
    case = {"name": name, "game_id": gid, "expected": version, "screenshots": [], "errors": []}
    report["cases"].append(case)
    page = context.new_page()
    page.on("pageerror", lambda exc: case["errors"].append(str(exc)))
    # По прямой ссылке Streamlit проверяет два префикса адреса.
    # Ошибка по пути страницы допустима, если корневой путь
    # вернул успешный ответ
    probes, passed = set(), set()

    response = partial(_record_response, probes, case, passed)

    page.on("response", response)
    try:
        if version:
            check_match(page, gid, version, case, output)
        else:
            check_legacy_url(page, case, output)
        check_page(page)
    except Exception as exc:
        case["errors"].append(f"{type(exc).__name__} {exc}")
        if not page.is_closed():
            shot(page, output, case, "error")
    finally:
        page.close()
        case["streamlit_probes"] = sorted(probes)
        case["errors"].extend(f"Нет ответа Streamlit {path}" for path in probes - passed)
        case["ok"] = not case["errors"]


def main():
    parser = argparse.ArgumentParser(description="Проверяем ICE / EDGE в Chromium")
    parser.add_argument("--version", help="Идентификатор будущего выпуска или первые 8–64 знака")
    parser.add_argument("--output", "--out", required=True, type=Path, help="Каталог снимков и browser.json")
    parser.add_argument("--chrome", default=os.environ.get("ICE_EDGE_CHROME") or (str(CHROME) if CHROME.is_file() else None))
    args = parser.parse_args()
    if args.version and not re.fullmatch("[0-9a-f]{8,64}", args.version):
        parser.error("Укажите 8–64 знака идентификатора выпуска в нижнем регистре")
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"ok": False, "started": datetime.now(timezone.utc).isoformat(), "base": BASE, "cases": []}
    try:
        # Выбираем ещё не начавшийся матч по действующему реестру
        index = load_index(ROOT)
        choices = []
        for game_id, game in eligible(load_calendar(ROOT), now_utc(), []).items():
            record = published(index, game_id, game)
            if record and record["release_id"].startswith(args.version or ""):
                choices.append((game, record["release_id"]))
        require(choices and (not args.version or len(choices) == 1), "Не удалось выбрать будущий выпуск")
        game, version = choices[0]
        future = game["game_id"]
        TEAMS[future] = [CLUBS[game[side]][1] for side in ("home", "away")]

        if sync_playwright is None:
            raise RuntimeError("Для проверки браузера установите Playwright")
        expect.set_options(timeout=60000)
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True, executable_path=args.chrome, args=[
                "--disable-background-networking", "--no-proxy-server",
                "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1"])
            report["chromium"] = browser.version
            context = browser.new_context(viewport={"width": 1440, "height": 940}, timezone_id="Europe/Moscow",
                                          color_scheme="light", reduced_motion="reduce", service_workers="block")
            context.set_default_timeout(60000)
            context.route("**/*", lambda route: route.continue_() if route.request.url.startswith(BASE + "/") else route.abort())
            run_case(context, report, args.output, "future", future, version)
            run_case(context, report, args.output, "finished", FINISHED, "bf3969cf")
            run_case(context, report, args.output, "legacy", FINISHED, None)
            browser.close()
        report["ok"] = all(case["ok"] for case in report["cases"])
    except Exception as exc:
        report["error"] = f"{type(exc).__name__} {exc}"
    report["finished"] = datetime.now(timezone.utc).isoformat()
    path = args.output / "browser.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"ok": report["ok"], "report": str(path)}, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
