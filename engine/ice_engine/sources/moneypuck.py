import argparse
import csv
import json
import math
import os
import re
import sys
from collections import defaultdict
from contextlib import ExitStack
from datetime import datetime, timezone
from html.parser import HTMLParser
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.parse import urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from zipfile import BadZipFile, ZipFile

from ice_engine.core.files import atomic_write, file_hash, json_bytes, read_json, state_lock
from ice_engine.recovery.raw import ALIASES

CATALOG = "https://moneypuck.com/data.htm"
HOSTS = {"moneypuck.com", "www.moneypuck.com", "peter-tanner.com", "www.peter-tanner.com"}
USER_AGENT = "ICE-EDGE NHL research data updater"
LIMIT = 1536 * 1024**2
SEASON_FILE = re.compile(
    r"/moneypuck/playerData/seasonSummary/(\d{4})/regular/(skaters|goalies|lines|teams)\.csv$"
)
GAME_FILE = re.compile(
    r"/moneypuck/downloads/seasonPlayersSummary/(skaters|goalies|lines)/(\d{4})\.zip$"
)
SHOT_FILE = re.compile(r"/moneypuck/downloads/shots_(\d{4})\.zip$")
TEAMS = "by_game/all_teams.csv"
LOOKUP = "allPlayersLookup.csv"


class SyncError(Exception):
    pass


def allowed(url):
    p = urlsplit(url)
    return (
        p.scheme == "https"
        and p.hostname in HOSTS
        and not p.username
        and not p.password
        and p.port in (None, 443)
    )


class PublisherRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not allowed(newurl):
            raise SyncError("Скачивание перенаправлено за пределы сайтов издателя MoneyPuck.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class CatalogLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.links.append(urljoin(CATALOG, href))


def datasets(html, season=None):
    parser = CatalogLinks()
    parser.feed(html)
    parser.close()
    advertised, common = {}, {}
    for url in parser.links:
        if not allowed(url):
            continue
        path = urlsplit(url).path
        if match := SEASON_FILE.fullmatch(path):
            year, group = match.groups()
            name = f"by_season/{group}_{year}_{int(year)+1}.csv"
        elif match := GAME_FILE.fullmatch(path):
            group, year = match.groups()
            name = f"by_game/{group.title()}_{year}.csv"
        elif match := SHOT_FILE.fullmatch(path):
            year = match[1]
            name = f"shots/shots_{year}.csv"
        else:
            if path == "/moneypuck/playerData/careers/gameByGame/all_teams.csv":
                common[TEAMS] = url
            elif path == "/moneypuck/playerData/playerBios/allPlayersLookup.csv":
                common[LOOKUP] = url
            continue
        advertised.setdefault(int(year), {})[name] = url
    if not advertised:
        raise SyncError("В каталоге MoneyPuck отсутствуют сезонные выгрузки.")
    year = season if season is not None else max(advertised)
    files = advertised.get(year, {})
    if len(files) != 8 or len(common) != 2:
        raise SyncError(f"MoneyPuck не опубликовал полный набор файлов сезона {year}/{year+1}.")
    return year, common | files


def _manifest(root):
    try:
        result = json.loads((root / "current.json").read_bytes())
    except FileNotFoundError:
        return {"schema": 1, "seasons": {}}
    if result.get("schema") != 1 or not isinstance(result.get("seasons"), dict):
        raise SyncError("Не удалось прочитать каталог опубликованных CSV.")
    return result


def available_seasons(project):
    return sorted(map(int, _manifest(Path(project) / "data/moneypuck")["seasons"]))


def _paths(root, snapshot):
    return {key: root / row["file"] for key, row in snapshot.get("files", {}).items()}


def current_files(project, season=None):
    """Читаем одну версию манифеста. До первой успешной
    синхронизации возвращаем пустой словарь."""
    root = Path(project) / "data/moneypuck"
    manifest = _manifest(root)
    year = season if season is not None else manifest.get("latest_season")
    return _paths(root, manifest["seasons"].get(str(year), {}))


def _copy(reader, output, limit):
    size = 0
    while block := reader.read(512 * 1024):
        size += len(block)
        if size > limit:
            raise SyncError("Файл MoneyPuck превышает допустимый размер.")
        output.write(block)
    return size


def _validate(path, key, year):
    if key == LOOKUP:
        needed = {"playerId", "name", "position"}
    elif key == TEAMS:
        needed = {
            "team",
            "season",
            "gameId",
            "gameDate",
            "opposingTeam",
            "home_or_away",
            "situation",
            "iceTime",
            "goalsFor",
            "goalsAgainst",
            "shotsOnGoalFor",
            "shotsOnGoalAgainst",
        }
    elif key.startswith("shots/"):
        needed = {"game_id", "season", "period", "event", "team", "homeTeamCode", "awayTeamCode"}
    else:
        family = Path(key).stem.split("_")[0].lower()
        identity = {"skaters": "playerId", "goalies": "playerId", "lines": "lineId", "teams": "team"}[
            family
        ]
        needed = {"season", "name", "situation", identity}
        needed.update(
            {"gameId", "gameDate", "home_or_away", "playerTeam", "opposingTeam"}
            if key.startswith("by_game/")
            else {"team", "games_played"}
        )
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f, strict=True)
        header = next(reader, [])
        if not needed.issubset(header):
            raise SyncError(
                f"{key}: отсутствуют ожидаемые столбцы {', '.join(sorted(needed-set(header)))}."
            )
        count = 0
        year_at = header.index("season") if key not in (TEAMS, LOOKUP) else None
        expected_year = str(year)
        for row in reader:
            if not row:
                continue
            count += 1
            if len(row) != len(header) or (year_at is not None and row[year_at] != expected_year):
                raise SyncError(f"{key}: неверная структура или сезон строки {reader.line_num}.")
        if not count:
            raise SyncError(f"{key}: в файле нет данных.")
    return count


def _get(client, url, validators=None):
    if not allowed(url):
        raise SyncError("Адрес выгрузки не принадлежит издателю MoneyPuck")
    return client.open(
        Request(url, headers={"User-Agent": USER_AGENT, **(validators or {})}), timeout=45
    )


def _valid_object(root, info, *, verify_hash=True):
    if not info:
        return False
    path = root / info["file"]
    return (
        path.is_file()
        and path.stat().st_size == info["bytes"]
        and (not verify_hash or file_hash(path) == info["sha256"])
    )


def _stage(client, url, key, year, stage, root, old):
    usable = old and old.get("url") == url and _valid_object(root, old)
    if usable:
        path = root / old["file"]
    headers = {}
    if usable:
        for h, field in (("If-None-Match", "etag"), ("If-Modified-Since", "last_modified")):
            if old.get(field):
                headers[h] = old[field]
    try:
        response = _get(client, url, headers)
    except HTTPError as exc:
        if exc.code == 304 and usable:
            exc.close()
            return old, path
        raise
    zipped = urlsplit(url).path.endswith(".zip")
    dest = stage / Path(key).name
    wire = dest.with_suffix(".zip") if zipped else dest
    with response as r, wire.open("wb") as output:
        if r.status != 200:
            raise SyncError(f"{key}: неполный HTTP-ответ ({r.status}).")
        size = _copy(r, output, LIMIT)
        length = r.headers.get("Content-Length")
        if length and size != int(length):
            raise SyncError(f"{key}: передана только часть файла.")
        etag, modified = r.headers.get("ETag"), r.headers.get("Last-Modified")
    if zipped:
        with ZipFile(wire) as archive:
            items = [
                i
                for i in archive.infolist()
                if not i.is_dir()
                and i.filename.lower().endswith(".csv")
                and not i.filename.startswith("__MACOSX/")
            ]
            if len(items) != 1 or items[0].file_size > LIMIT:
                raise SyncError(f"{key}: неожиданный состав ZIP-архива.")
            with archive.open(items[0]) as source, dest.open("wb") as output:
                _copy(source, output, LIMIT)
        wire.unlink()
    rows = _validate(dest, key, year)
    digest = file_hash(dest)
    return {
        "url": url,
        "etag": etag,
        "last_modified": modified,
        "sha256": digest,
        "file": f"objects/{digest}.csv",
        "bytes": dest.stat().st_size,
        "rows": rows,
    }, dest


def _stage_remote(root, stage, manifest, season):
    client = build_opener(PublisherRedirect())
    with _get(client, CATALOG) as response:
        page = response.read(4 * 1024 * 1024 + 1)
        if len(page) > 4 * 1024 * 1024:
            raise SyncError("Страница каталога MoneyPuck слишком велика.")
    year, urls = datasets(page.decode("utf-8-sig"), season)
    old = manifest["seasons"].get(str(year), {}).get("files", {})
    # Для всех сезонов используем общие адреса истории команд и списка игроков
    shared = manifest["seasons"].get(str(manifest.get("latest_season")), {}).get("files", {})
    files, paths = {}, {}
    for key, url in urls.items():
        try:
            files[key], paths[key] = _stage(
                client, url, key, year, stage, root, old.get(key) or shared.get(key)
            )
        except (OSError, HTTPException, BadZipFile, EOFError, csv.Error, UnicodeError) as exc:
            raise SyncError(f"{key}: {exc}") from exc
    return year, files, paths


def _stage_games(paths, year, stage, previous_games=None):
    games = build_season_games(paths, year)
    game_count = len(games["games"])
    if not game_count:
        raise SyncError("Из загруженных данных не удалось собрать ни одного матча.")
    if previous_games:
        previous = json.loads(previous_games.read_bytes())["games"]
        missing = {g["game_id"] for g in previous} - {g["game_id"] for g in games["games"]}
        if missing:
            raise SyncError(
                f"В выгрузке отсутствуют ранее подтверждённые матчи сезона {year}: "
                f"{len(missing)} (например {min(missing)}). Сохранена предыдущая версия."
            )
    summary = stage / "games.json"
    summary.write_bytes(json_bytes(games))
    digest = file_hash(summary)
    info = {
        "file": f"objects/{digest}.json",
        "sha256": digest,
        "bytes": summary.stat().st_size,
        "rows": game_count,
    }
    return info, summary


def sync(project, season=None, *, min_age_hours=0):
    """Публикуем только после проверки всех CSV и полученного списка матчей."""
    if (
        not math.isfinite(min_age_hours)
        or min_age_hours < 0
        or (season is not None and not 2007 <= season <= 2100)
    ):
        raise SyncError("Проверьте сезон и интервал обновления.")
    root = Path(project) / "data/moneypuck"
    with ExitStack() as stack:
        try:
            stack.enter_context(state_lock(root, wait=False))
        except (BlockingIOError, PermissionError) as exc:
            raise SyncError(
                "Другое обновление MoneyPuck уже выполняется или каталог недоступен."
            ) from exc
        manifest = _manifest(root)
        snapshots = manifest["seasons"]
        old = snapshots.get(str(season or manifest.get("latest_season")), {})
        last = old.get("checked_at") if season is not None else manifest.get("catalog_checked_at")
        now = datetime.now(timezone.utc)
        parser_hash = file_hash(Path(__file__))
        files = {k: v for k, v in old.get("files", {}).items() if k != "games.json"}
        fresh = bool(
            files
            and last
            and (now - datetime.fromisoformat(last)).total_seconds() < min_age_hours * 3600
            and all(_valid_object(root, r, verify_hash=False) for r in files.values())
        )
        if fresh:
            if old.get("parser_sha256") == parser_hash and _valid_object(
                root, old["files"].get("games.json")
            ):
                return old | {"status": "fresh"}
            # Если обработчик изменился или результат отсутствует,
            # заново разбираем локальные файлы
            fresh = all(_valid_object(root, r) for r in files.values())
        retention = Path(project) / "config/moneypuck_retained_objects.txt"
        retained = set(retention.read_text(encoding="utf-8").splitlines()) if retention.is_file() else set()
        stage = Path(stack.enter_context(TemporaryDirectory(prefix=".sync-", dir=root)))
        if fresh:
            year = old["season"]
            paths = {k: root / r["file"] for k, r in files.items()}
        else:
            year, files, paths = _stage_remote(root, stage, manifest, season)
            old = snapshots.get(str(year), {})
        previous = old.get("files", {})
        unchanged_inputs = all(
            row["sha256"] == previous.get(k, {}).get("sha256") for k, row in files.items()
        )
        previous_games = None
        if old.get("parser_sha256") == parser_hash and _valid_object(root, previous.get("games.json")):
            previous_games = root / previous["games.json"]["file"]
        if unchanged_inputs and previous_games:
            files["games.json"] = previous["games.json"]
            paths["games.json"] = previous_games
        else:
            files["games.json"], paths["games.json"] = _stage_games(paths, year, stage, previous_games)
        objects = root / "objects"
        objects.mkdir(exist_ok=True)
        changed = []
        for key, info in files.items():
            src, dest = paths[key], root / info["file"]
            if src != dest:
                if not dest.exists() or file_hash(dest) != info["sha256"]:
                    os.replace(src, dest)
            if info["sha256"] != old.get("files", {}).get(key, {}).get("sha256"):
                changed.append(key)
        checked = old["checked_at"] if fresh else now.isoformat()
        snapshot = {"season": year, "checked_at": checked, "files": files, "parser_sha256": parser_hash}
        if old and changed:
            snapshot["previous_objects"] = [r["file"] for r in old["files"].values()]
        elif old.get("previous_objects"):
            snapshot["previous_objects"] = old["previous_objects"]
        snapshots[str(year)] = snapshot
        manifest["latest_season"] = max(map(int, snapshots))
        if season is None and not fresh:
            manifest["catalog_checked_at"] = checked
        atomic_write(root / "current.json", json_bytes(manifest, pretty=True))
        # Даём читателям завершить работу с прежней версией файла в Windows
        protected = {r["file"] for s in snapshots.values() for r in s["files"].values()}
        protected.update(p for s in snapshots.values() for p in s.get("previous_objects", []))
        protected.update(retained)
        for obj in objects.iterdir():
            if (
                re.fullmatch(r"[0-9a-f]{64}\.(csv|json)", obj.name)
                and f"objects/{obj.name}" not in protected
                and obj.stat().st_mtime < now.timestamp() - 7 * 86400
            ):
                try:
                    target = Path(project).resolve().parent / "to_trash" / "moneypuck" / obj.name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not target.exists():
                        obj.rename(target)
                except OSError:
                    # Открытый файл оставляем до следующей синхронизации
                    pass
        return snapshot | {"status": "updated" if changed else "unchanged", "changed": changed}


def cli(argv, project):
    parser = argparse.ArgumentParser(description="Обновить сезонные CSV MoneyPuck")
    parser.add_argument(
        "--season", type=int, help="начальный год сезона (по умолчанию последний опубликованный)"
    )
    parser.add_argument(
        "--min-age-hours",
        type=float,
        default=0,
        help="использовать проверенную копию не старше этого интервала",
    )
    args = parser.parse_args(argv)
    try:
        snap = sync(project, args.season, min_age_hours=args.min_age_hours)
    except (SyncError, OSError, HTTPException, ValueError, csv.Error, BadZipFile, EOFError) as exc:
        print(f"Обновление MoneyPuck не выполнено: {exc}", file=sys.stderr)
        return 1
    print(
        f"MoneyPuck · сезон {snap['season']}/{snap['season']+1} · CSV: {len(snap['files'])-1} · "
        f"матчей: {snap['files']['games.json']['rows']} · {snap['status']}"
    )
    return 0


def club(value):
    code = value.strip().upper()
    return ALIASES.get(code, code)


def regular_id(value, season):
    n = int(value)
    if n < 1_000_000:
        n += season * 1_000_000
    return n if n // 10_000 == season * 100 + 2 else None


def count(value):
    x = float(value)
    if not x.is_integer() or x < 0:
        raise ValueError("MoneyPuck: недопустимое число событий")
    return int(x)


def _in_regulation(periods, gid, ended_in_regulation, reg, extra, final, mirrored):
    if not mirrored:
        return None
    if periods[gid] >= {1, 2, 3} and tuple(r + e for r, e in zip(reg, extra)) == final:
        return reg
    if ended_in_regulation:
        return list(final)
    return None


def build_season_games(files, season):
    teams = defaultdict(dict)
    with files["by_game/all_teams.csv"].open(encoding="utf-8-sig", newline="") as teams_file:
        reader = csv.reader(teams_file)
        columns = next(reader)
        index = {name: columns.index(name) for name in (
            "gameId", "team", "season", "opposingTeam", "home_or_away", "situation", "gameDate",
            "goalsFor", "goalsAgainst", "shotsOnGoalFor", "shotsOnGoalAgainst", "iceTime")}
        for row in reader:
            if row[index["season"]] != str(season) or row[index["situation"]] != "all":
                continue
            game_id = regular_id(row[index["gameId"]], season)
            side = row[index["home_or_away"]]
            if game_id is None or side not in ("HOME", "AWAY"):
                continue
            team = club(row[index["team"]])
            opponent = club(row[index["opposingTeam"]])
            stamp = datetime.strptime(row[index["gameDate"]], "%Y%m%d").date().isoformat()
            totals = tuple(count(row[index[k]]) for k in ("goalsFor", "goalsAgainst", "shotsOnGoalFor", "shotsOnGoalAgainst"))
            record = (team, opponent, stamp, totals, float(row[index["iceTime"]]))
            if side in teams[game_id] and record != teams[game_id][side]:
                raise ValueError(f"MoneyPuck: противоречивые итоги команды, матч {game_id}")
            teams[game_id][side] = record

    events = defaultdict(lambda: [[0, 0] for _ in range(4)])
    periods = defaultdict(set)
    with files[f"shots/shots_{season}.csv"].open(encoding="utf-8-sig", newline="") as teams_file:
        for row in csv.DictReader(teams_file):
            if row["season"] != str(season):
                continue
            game_id = regular_id(row["game_id"], season)
            side, period = row["team"], int(row["period"])
            if game_id not in teams or side not in teams[game_id] or not 1 <= period <= 4:
                continue
            team, opponent = teams[game_id][side][:2]
            pair = (team, opponent) if side == "HOME" else (opponent, team)
            if pair != (club(row["homeTeamCode"]), club(row["awayTeamCode"])):
                raise ValueError(f"MoneyPuck: разные команды в событиях и итогах, матч {game_id}")
            periods[game_id].add(period)
            if row["event"] in ("GOAL", "SHOT"):
                index_side = int(side == "AWAY")
                offset = 2 * int(period == 4)
                events[game_id][offset][index_side] += int(row["event"] == "GOAL")
                events[game_id][offset + 1][index_side] += 1

    games = []
    for game_id, sides in teams.items():
        if set(sides) != {"HOME", "AWAY"}:
            continue
        home, home_opponent, day, home_stats, home_seconds = sides["HOME"]
        away, away_opponent, away_day, away_stats, away_seconds = sides["AWAY"]
        if (away, home, day) != (home_opponent, away_opponent, away_day) or home == away:
            continue
        # Исход за 60 минут определяем по полным данным обеих команд
        if home_seconds != away_seconds or not 3600 <= home_seconds <= 3900:
            continue
        goals, shots, ot_goals, ot_shots = events[game_id]
        mirrored_score = home_stats[:2] == (away_stats[1], away_stats[0])
        ended_in_regulation = mirrored_score and home_seconds == 3600 and home_stats[0] != home_stats[1] and 4 not in periods[game_id]
        score = _in_regulation(periods, game_id, ended_in_regulation, goals, ot_goals, home_stats[:2], mirrored_score)
        if mirrored_score and home_seconds > 3600 and abs(home_stats[0] - home_stats[1]) <= 1:
            # После ничьей за три периода и гол в овертайме, и победный буллит
            # добавляют к счёту не больше одной шайбы
            score = [min(home_stats[:2])] * 2
        sog = _in_regulation(periods, game_id, ended_in_regulation, shots, ot_shots, home_stats[2:], home_stats[2:] == (away_stats[3], away_stats[2]))
        games.append(dict(game_id=game_id, season=season, date=day, home=home, away=away,
                          goals=score, shots=sog))
    return {"season": season, "source": "MoneyPuck.com", "games": sorted(games, key=lambda g: (g["date"], g["game_id"]))}


STORE = "data/forecasts/upcoming/detail_data"
MONEY = Path("data/moneypuck")


def _reference(project, files, name):
    root = project / MONEY
    entry = files[name]
    path = (root / entry["file"]).resolve()
    if not path.is_relative_to(root.resolve()) or file_hash(path) != entry["sha256"]:
        raise ValueError(f"Hash mismatch for {name}")
    return path


def lookup_files(project):
    index = project / MONEY / "current.json"
    season_files = read_json(index)["seasons"] if index.is_file() else {}
    aliases = project / "data/raw/allPlayersLookup.csv"
    facts = {}
    for group in ("Skaters", "Goalies"):
        for path in sorted((project / "data/raw/by_game").glob(group + "_*.csv")):
            active = season_files.get(path.stem.removeprefix(group + "_"), {}).get("files", {}).get("by_game/" + path.name)
            selected = project / MONEY / active["file"] if active else path
            facts[path.stem] = selected, active["sha256"] if active else None
    for season in sorted(season_files):
        for group in ("Goalies", "Skaters"):
            stem = f"{group}_{season}"
            reference = season_files[season]["files"].get(f"by_game/{stem}.csv")
            if any(name.startswith(group + "_") and "_to_" in name
                   and int(name.split("_")[1]) <= int(season) <= int(name.split("_")[-1])
                   for name in facts):
                continue
            if reference:
                facts[stem] = project / MONEY / reference["file"], reference["sha256"]
    return aliases, dict(sorted(facts.items()))
