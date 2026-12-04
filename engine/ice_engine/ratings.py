import csv
import gzip
import json
import logging
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timezone
from functools import lru_cache
from itertools import groupby
from math import isclose, isfinite, log, sqrt
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy.stats import skellam

from app.backend import database
from ice_engine.core.files import atomic_write, digest, file_hash, json_bytes, read_json, state_lock
from ice_engine.forecast.runtime import contract as c
from ice_engine.forecast.runtime.registry import available
from ice_engine.recovery.raw import ALIASES
from ice_engine.sources.moneypuck import SyncError, available_seasons, current_files
from ice_engine.sources.teams import GameMatcher
from ice_engine.sources.teams import find_game
from ice_engine.sources.teams import game_key
from ice_engine.sources.teams import read_week

ROOT = Path(__file__).resolve().parents[2]
SEED = Path("models/ratings/elo_history.csv.gz")
INITIAL = 1500.0
SCALE = 400.0

# При проверке outcome_rating тот же результат даёт шаг 0,12
# по логарифму шансов
K = 0.12 * SCALE / log(10)
SEASON_CARRY = 0.5
OUTCOMES = ("home_win", "draw", "away_win")
ELO_WEIGHT = 0.5
NEUTRAL_SITES = Path("models/ratings/elo_neutral_sites.json")


@lru_cache(maxsize=4)
def _neutral_fixtures(path, mtime):
    return GameMatcher(json.loads(path.read_bytes())["games"], source="nhl")


def neutral_site_for(game, project=ROOT):
    if game.get("neutral_site") is not None:
        return game["neutral_site"] is True
    path = project / NEUTRAL_SITES
    if not path.is_file():
        return False
    return _neutral_fixtures(path, path.stat().st_mtime_ns).match(game).row is not None


@dataclass(frozen=True)
class Game:
    game_id: int
    season: int
    date: str
    home: str
    away: str
    # За 60 минут хозяева получают 1 за победу, 0,5 за ничью и 0 за поражение
    score: float | None

    @property
    def identity(self):
        return self.season, self.date, self.home, self.away


def regulation_score(goals):
    if goals is None:
        return None
    if len(goals) != 2 or any(type(v) is not int or v < 0 for v in goals):
        raise ValueError("Ожидается полная пара голов за три периода")
    home, away = goals
    return 1.0 if home > away else 0.0 if home < away else 0.5


@dataclass(frozen=True)
class PregameRating:
    home_rating: float
    away_rating: float
    home_expected_score: float
    home_history: int
    away_history: int
    prior_outcomes: tuple[int, int, int] = (0, 0, 0)


def _replay(games, table=None):
    ratings = defaultdict(lambda: INITIAL)
    history = Counter()
    totals = Counter()
    previous_season = None
    for _, day_games in groupby(sorted(games, key=lambda g: (g.date, g.game_id)), key=lambda g: g.date):
        day = list(day_games)
        season = day[0].season
        if any(game.season != season for game in day) or (previous_season is not None and season < previous_season):
            raise ValueError("Несогласованные даты и сезоны")
        if previous_season is not None and season != previous_season:
            carry = SEASON_CARRY ** (season - previous_season)
            for club in ratings:
                ratings[club] = INITIAL + carry * (ratings[club] - INITIAL)
        previous_season = season
        changes = Counter()
        played = Counter()
        prior_outcomes = totals[1], totals[.5], totals[0]
        for game in day:
            home, away = game.home, game.away
            if (table is not None and game.game_id in table) or home == away or game.score not in (None, 0, .5, 1):
                raise ValueError("Некорректный матч для Elo")
            expected = 1 / (1 + 10 ** ((ratings[away] - ratings[home]) / SCALE))
            if table is not None:
                table[game.game_id] = PregameRating(ratings[home], ratings[away], expected, history[home],
                                                    history[away], prior_outcomes)
            if game.score is not None:
                change = K * (game.score - expected)
                changes[home] += change
                changes[away] -= change
                played.update((home, away))
        # При неполном расписании берём состояние на начало дня
        # для всех его матчей
        for club, change in changes.items():
            ratings[club] += change
        history.update(played)
        totals.update(g.score for g in day if g.score is not None)
    return ratings, history, (totals[1], totals[.5], totals[0]), previous_season


def pregame_table(games):
    table = {}
    _replay(games, table)
    return table


def forecast_from_rating(rating, personal=None, *, neutral_site=False):
    """Оцениваем три исхода по модели Дэвидсона с учётом
    частот по лиге за предыдущие дни."""
    home, draws, away = (n + 1 for n in rating.prior_outcomes)
    if neutral_site:
        home = away = (home + away) / 2
    relative_strength = 10 ** ((rating.home_rating - rating.away_rating) / SCALE)
    masses = (home * relative_strength, draws * sqrt(relative_strength), away)
    total = sum(masses)
    elo = {key: mass / total for key, mass in zip(OUTCOMES, masses)}
    probabilities = dict(elo)
    if personal is not None:
        if (not isinstance(personal, dict) or set(personal) != set(OUTCOMES)
                or any(isinstance(p, bool) or not isinstance(p, (int, float)) or not isfinite(p) or not 0 <= p <= 1
                       for p in personal.values())
                or not isclose(sum(personal.values()), 1.0, rel_tol=0, abs_tol=1e-8)):
            raise ValueError("PERSONAL должен содержать три вероятности за 60 минут с суммой один")
        personal_total = sum(personal.values())
        probabilities = {k: ELO_WEIGHT * elo[k] + (1 - ELO_WEIGHT) * personal[k] / personal_total for k in OUTCOMES}
    return {"method": "ELO" if personal is None else "PERSONAL_ELO", "scope": "REGULATION_P1_P3",
            "probabilities": probabilities, "elo_probabilities": elo,
            "elo_weight": 1.0 if personal is None else ELO_WEIGHT,
            "history_games": sum(rating.prior_outcomes), "home_history": rating.home_history,
            "away_history": rating.away_history, "home_rating": rating.home_rating, "away_rating": rating.away_rating,
            "neutral_site": neutral_site}


def combine_games(archive, published):
    combined = {g.game_id: g for g in archive}
    coordinates = defaultdict(list)
    for g in combined.values():
        coordinates[g.identity].append(g.game_id)
    published = list(published)
    published_ids = Counter(g.game_id for g in published)
    published_keys = Counter(g.identity for g in published)
    for game in published:
        original = combined.get(game.game_id)
        if published_ids[game.game_id] != 1 or (original is None and published_keys[game.identity] != 1):
            continue
        if original is None and (ids := coordinates.get(game.identity)):
            if len(ids) != 1:
                continue
            original = combined[ids[0]]
        if original is not None:
            if original.identity != game.identity:
                # При расхождении сохраняем дату и порядок команд из архива
                continue
            if original.score is not None or game.score is None:
                continue
            combined[original.game_id] = Game(original.game_id, *original.identity, game.score)
        else:
            combined[game.game_id] = game
            coordinates[game.identity].append(game.game_id)
    return combined


def read_seed(path):
    with gzip.open(path, "rt", newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            score = row["home_score"]
            yield Game(int(row["game_id"]), int(row["season"]), row["date"], row["home"], row["away"],
                       float(score) if score else None)


def read_published(paths):
    for path in paths:
        for row in json.loads(path.read_bytes())["games"]:
            season = int(row["season"])
            game_id = int(row["game_id"])
            if divmod(game_id // 10000, 100) != (season, 2):
                raise ValueError("Публикация содержит матч вне регулярного сезона")
            yield Game(game_id, season, date.fromisoformat(row["date"]).isoformat(), row["home"], row["away"],
                       regulation_score(row["goals"]))


@lru_cache(maxsize=4)
def _timeline(seed, seed_version, published_paths):
    # При изменении хеша исходных данных повторяем весь расчёт
    games = combine_games(read_seed(seed), read_published(published_paths))
    return games, pregame_table(games.values())


@lru_cache(maxsize=32)
def _before_day(seed, seed_version, published_paths, day):
    games, _ = _timeline(seed, seed_version, published_paths)
    return _replay(g for g in games.values() if g.date < day)


def _cutoff(game_day, as_of_date):
    if as_of_date is None:
        return game_day
    return min(game_day, date.fromisoformat(str(as_of_date)).isoformat())


def pregame_elo(game, *, live=False, project=ROOT, as_of_date=None):
    seed = project / SEED
    paths = ()
    if live and (project / "data/moneypuck/current.json").is_file():
        try:
            paths = tuple(current_files(project, year)["games.json"] for year in available_seasons(project)
                          if year <= int(game["season"]))
        except SyncError as error:
            raise ValueError("Не читается опубликованная история MoneyPuck") from error
    version = seed.stat().st_mtime_ns
    games, table = _timeline(seed, version, paths)
    game_id = int(game["game_id"])
    record = games.get(game_id)
    identity = int(game["season"]), game["date"], game["home"], game["away"]
    if "game_type" in game or "team_resolution" in game:
        if game.get("game_type") != 2 or not (identity := game_key(game)):
            return None
    if record is not None and record.identity != identity:
        return None
    if record is None:
        if not live:
            return None
        # В расписании и статистике у матча могут быть разные номера
        same = [g for g in games.values() if g.identity == identity]
        if same:
            if len(same) != 1 or game.get("fallback_ambiguous"):
                return None
            record = same[0]
        elif game.get("game_type") != 2:
            return None
    season, day, home, away = identity
    cutoff = _cutoff(day, as_of_date)
    if record is not None and cutoff == day:
        return table[record.game_id]
    ratings, history, totals, previous = _before_day(seed, version, paths, cutoff)
    if previous is not None and previous > season:
        return None
    carry = SEASON_CARRY ** (season - previous) if previous is not None else 1.0
    h, a = (INITIAL + carry * (ratings.get(team, INITIAL) - INITIAL) for team in (home, away))
    expected = 1 / (1 + 10 ** ((a - h) / SCALE))
    return PregameRating(h, a, expected, history[home], history[away], totals)


def match_forecast(game, personal=None, *, live=False, project=ROOT, as_of_date=None):
    """Восстанавливаем прогноз по данным до матча.
    Исключаем итоговый счёт и способ завершения игры."""
    if (game.get("game_type", 2) != 2 or game.get("schedule_state") in {"PPD", "CNCL", "SUSP", "TBD"}
            or game.get("team_resolution") in {"unknown", "conflict"}):
        return None
    rating = pregame_elo(game, live=live, project=project, as_of_date=as_of_date)
    if rating is None:
        return None
    return forecast_from_rating(rating, personal, neutral_site=neutral_site_for(game, project)) | {
        "cutoff_date_exclusive": _cutoff(game["date"], as_of_date)}


# Расчёт рейтинга по качеству бросков
VERSION = "elo-chance-5v5-v1"
ZONE = ZoneInfo("America/New_York")


def paired_xg(path, games):
    """Учитываем отрезок игры 5 на 5 положительной длительности,
    если у соперника совпадают оба встречных значения xG."""
    lookup = {g.game_id: g for g in games if g.score is not None}
    sides = defaultdict(dict)
    bad = set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        ix = {k: header.index(k) for k in ("situation", "gameId", "gameDate", "season", "team", "opposingTeam",
              "home_or_away", "iceTime", "scoreVenueAdjustedxGoalsFor", "scoreVenueAdjustedxGoalsAgainst")}
        for row in reader:
            if row[ix["situation"]] != "5on5":
                continue
            game_id = int(row[ix["gameId"]])
            g = lookup.get(game_id)
            if g is None or game_id in bad:
                continue
            side = row[ix["home_or_away"]]
            team, opp = (ALIASES.get(row[ix[k]], row[ix[k]]) for k in ("team", "opposingTeam"))
            clubs = (team, opp) if side == "HOME" else (opp, team)
            seconds = float(row[ix["iceTime"]])
            xg = tuple(float(row[ix[k]]) for k in ("scoreVenueAdjustedxGoalsFor", "scoreVenueAdjustedxGoalsAgainst"))
            if (side not in {"HOME", "AWAY"} or side in sides[game_id] or clubs != (g.home, g.away)
                    or row[ix["gameDate"]] != g.date.replace("-", "") or int(row[ix["season"]]) != g.season
                    or not isfinite(seconds) or seconds <= 0 or any(not isfinite(x) or x < 0 for x in xg)):
                bad.add(game_id)
                continue
            sides[game_id][side] = xg if side == "HOME" else xg[::-1]
    return {game_id: pair["HOME"] for game_id, pair in sides.items()
            if game_id not in bad and "HOME" in pair and pair["HOME"] == pair.get("AWAY")}


def chance_score(xg):
    """К вероятности победы хозяев прибавляем половину вероятности ничьей.
    Голы команд считаем независимыми пуассоновскими величинами."""
    if not len(xg):
        return np.empty(0)
    home, away = np.asarray(xg, dtype=float).T
    both = (home > 0) & (away > 0)
    scores = np.empty(len(home))
    scores[both] = skellam.sf(0, home[both], away[both]) + .5 * skellam.pmf(0, home[both], away[both])
    scores[away == 0] = 1 - .5 * np.exp(-home[away == 0])
    scores[home == 0] = .5 * np.exp(-away[home == 0])
    if not np.all(np.isfinite(scores)) or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Invalid expected result from xG")
    return scores


def _object(root, record, extension):
    sha = record["sha256"]
    if not re.fullmatch("[0-9a-f]{64}", sha) or record["file"] != f"objects/{sha}.{extension}":
        raise ValueError("Unexpected MoneyPuck object identity")
    path = root / record["file"]
    stat = path.stat()
    if stat.st_size != record["bytes"]:
        raise ValueError("Incomplete MoneyPuck object")
    return path, stat.st_mtime_ns


def _inputs(project, season, as_of):
    root = project / "data/moneypuck"
    manifest = json.loads((root / "current.json").read_bytes())
    seasons = manifest["seasons"]
    current = seasons.get(str(season))
    if current is None:
        return None
    checked = datetime.fromisoformat(current["checked_at"])
    if checked.tzinfo is None or not 0 <= (as_of - checked.astimezone(ZONE).date()).days <= 1:
        return None
    xg = _object(root, current["files"]["by_game/all_teams.csv"], "csv")
    results = tuple((year, *_object(root, seasons[year]["files"]["games.json"], "json"))
                    for year in sorted(seasons) if int(year) <= season)
    seed = project / SEED
    return (seed, seed.stat().st_mtime_ns, xg, results), current["checked_at"]


@lru_cache(maxsize=3)
def _history(inputs):
    seed, _, (xg_file, _), results = inputs
    paths = [p for _, p, _ in results]
    if any(file_hash(p) != p.stem for p in [xg_file, *paths]):
        raise ValueError("MoneyPuck publication checksum mismatch")
    games = combine_games(read_seed(seed), read_published(paths))
    ordered = sorted(games.values(), key=lambda g: (g.date, g.game_id))
    xg = paired_xg(xg_file, ordered)
    scores = dict(zip(xg, chance_score(list(xg.values())), strict=True))
    return games, ordered, scores, file_hash(seed)


def replay_before(ordered, scores, cutoff):
    """Частоты по лиге считаем по фактическим результатам.
    Смешанную оценку используем только для обновления рейтинга."""
    ratings = defaultdict(lambda: INITIAL)
    played, outcomes = Counter(), Counter()
    matched, last_matched = 0, {}
    previous = None
    for day, group in groupby(ordered, key=lambda g: g.date):
        if day >= cutoff:
            break
        games = list(group)
        season = games[0].season
        if previous is not None and season != previous:
            for team in ratings:
                ratings[team] = INITIAL + SEASON_CARRY ** (season - previous) * (ratings[team] - INITIAL)
        previous = season
        changes = Counter()
        for g in games:
            if g.score is None:
                continue
            use_xg = g.game_id in scores
            target = .5 * (g.score + float(scores[g.game_id])) if use_xg else g.score
            expected = 1 / (1 + 10 ** ((ratings[g.away] - ratings[g.home]) / SCALE))
            change = K * (target - expected)
            changes[g.home] += change
            changes[g.away] -= change
            played.update((g.home, g.away))
            last_matched[g.home] = last_matched[g.away] = use_xg
            outcomes[g.score] += 1
            matched += int(use_xg)
        for team, change in changes.items():
            ratings[team] += change
    return ratings, played, outcomes, matched, last_matched, previous


@lru_cache(maxsize=16)
def _state(inputs, cutoff):
    _, ordered, scores, _ = _history(inputs)
    return replay_before(ordered, scores, cutoff)


def forecast_state(state, fixture):
    ratings, played, outcomes, matched, last_matched, previous = state
    season, _, home, away = game_key(fixture)
    known = sum(outcomes.values())
    # Если xG опубликованы не полностью, проверяем данные
    # последнего подтверждённого матча каждой команды
    if not all(last_matched.get(t) for t in (home, away)) or matched < .95 * known or previous > season:
        return None
    carry = SEASON_CARRY ** (season - previous)
    h, a = (INITIAL + carry * (ratings[t] - INITIAL) for t in (home, away))
    rating = PregameRating(h, a, 1 / (1 + 10 ** ((a-h) / SCALE)), played[home], played[away],
                           (outcomes[1.], outcomes[.5], outcomes[0.]))
    model = forecast_from_rating(rating, neutral_site=fixture.get("neutral_site") is True)
    return {"probabilities": model["probabilities"], "matched_xg_games": matched, "history_games": known}


def candidate_forecast(game, *, project, as_of_date):
    """Дополнительный прогноз на матч регулярного чемпионата NHL
    из расписания."""
    if (game.get("source") != "NHL" or game.get("game_type") != 2 or game.get("team_resolution") != "known"
            or game.get("schedule_state") != "OK" or game.get("state") not in {"FUT", "PRE"}):
        return None
    try:
        key = game_key(game)
        if key is None or divmod(int(game["game_id"]) // 10_000, 100) != (key[0], 2):
            return None
        today = date.fromisoformat(str(as_of_date))
        cutoff = min(key[1], today.isoformat())
        bundle = _inputs(Path(project), key[0], today)
        if not bundle:
            return None
        inputs, checked = bundle
        games, _, _, seed_hash = _history(inputs)
        exact = games.get(int(game["game_id"]))
        if exact is not None and (exact.identity != key or exact.score is not None):
            return None
        if exact is None and any(g.identity == key for g in games.values()):
            return None
        result = forecast_state(_state(inputs, cutoff), game)
        if result is None:
            return None
        return result | {"method": "CHANCE_ELO", "model_version": VERSION, "source": "MoneyPuck",
                         "cutoff_date_exclusive": cutoff, "publication_checked_at": checked, "history_sha256": seed_hash,
                         "xg_sha256": inputs[2][0].stem,
                         "result_snapshot_sha256": {y: p.stem for y, p, _ in inputs[3]}}
    except (OSError, ValueError, KeyError, TypeError, IndexError, csv.Error, StopIteration) as exc:
        logging.getLogger(__name__).warning("Chance Elo source unavailable: %s", exc)
        return None


# Сохранение и загрузка предматчевых оценок
METHOD_VERSION = "elo-davidson-pool-v1"
ISSUED = "data/forecasts/elo"
IDENTITY = ("game_id", "date", "season", "home", "away")


@lru_cache(maxsize=8)
def _published(path):
    # Имена файлов MoneyPuck соответствуют хешам содержимого
    return {r["game_id"]: r for r in read_json(path)["games"]}


def _archive_match(store, game, source):
    exact = store.calendar.get(str(game["game_id"]))
    candidates = [exact] if exact else store.days.get(game["date"], ())
    return GameMatcher(candidates, source="archive").match(game, source=source).row


def _fixture(store, gid, source):
    if source == "archive":
        archived = store.game(gid, c.HISTORY)
        return store.summary(archived), archived
    if source == "nhl":
        game = find_game(store.project, gid)
    else:
        try:
            path = current_files(store.project, gid // 1_000_000).get("games.json")
        except SyncError as exc:
            raise c.ServingError("CORRUPT_ARTIFACT", 503) from exc
        game = _published(path).get(gid) if path else None
    if game is None:
        raise c.ServingError("GAME_NOT_FOUND", 404)
    if (game.get("game_type", 2) != 2 or game.get("schedule_state") in {"PPD", "CNCL", "SUSP", "TBD"}
            or game.get("team_resolution", "known") not in {"known", "unregistered"}):
        raise c.ServingError("NOT_AVAILABLE", 404, reason="NO_RESOLVED_REGULATION_FIXTURE")
    # Для будущих матчей исключаем восстановленные распределения PERSONAL
    archived = None if source == "nhl" and game["state"] not in {"FINAL", "OFF"} else _archive_match(store, game, source)
    return game, archived


def _scheduled_identity(project, game, source):
    if source == "nhl":
        return game
    if not (project / "data/moneypuck/schedule/current.json").is_file():
        return None
    exact = find_game(project, game["game_id"])
    if exact is not None:
        candidates = [exact]
    else:
        week = read_week(project, game["date"])
        candidates = week["games"] if week else []
    match = GameMatcher(candidates, source="nhl").match(game, source=source)
    return match.row if match.row and match.row["game_type"] == 2 else None


def _receipt_path(project, fixture):
    if not fixture or not fixture.get("start_time_utc"):
        return None
    key = [game_key(fixture, "nhl"), fixture["start_time_utc"], fixture.get("neutral_site") is True]
    return project / ISSUED / f"{fixture['game_id']}-{digest(key)}.json"


def _receipt_key(path):
    part = "card"
    if path.parent.suffix == ".versions":
        part = path.stem
        path = path.parent.with_suffix(".json")
    if path.parent.parts[-3:] != Path(ISSUED).parts:
        raise ValueError("Недопустимый адрес прогноза Elo")
    game_id = int(path.stem.split("-", 1)[0])
    return path.parents[3], game_id, path.stem, part


def _receipt_paths(path):
    root, game_id, version, _ = _receipt_key(path)
    parts = database.signatures(root, "elo", version, gid=game_id)
    folder = path.with_suffix(".versions")
    numbers = {p.stem for p in folder.glob("*.json") if p.stem.isdecimal()}
    numbers.update(p for p in parts if p.isdecimal())
    return [path, *(folder / (p + ".json") for p in sorted(numbers, key=int))]


def _latest_receipt(path):
    return _receipt_paths(path)[-1] if path is not None else None


def _read_receipt(path, fixture):
    if path is None:
        return None
    root, game_id, version, part = _receipt_key(path)
    raw = database.fetch(root, "elo", version, gid=game_id, part=part)
    if raw is None and not path.is_file():
        return None
    record = json.loads(raw) if raw is not None else read_json(path)
    if (any(record[k] != fixture[k] for k in IDENTITY) or record["start_time_utc"] != fixture["start_time_utc"]
            or datetime.fromisoformat(record["issued_at"]) >= datetime.fromisoformat(fixture["start_time_utc"])):
        raise ValueError("Недействительная запись предматчевого прогноза")
    return record


def _remember(path, fixture, result, started_at, now):
    root, game_id, version, _ = _receipt_key(path)
    with state_lock(root / "runtime/locks/elo"):
        latest = _latest_receipt(path)
        issued = _read_receipt(latest, fixture)
        if issued and all(issued.get(k) == v for k, v in result.items()):
            return issued
        if issued and datetime.fromisoformat(issued.get("calculated_at", issued["issued_at"])) > started_at:
            return issued
        start = datetime.fromisoformat(fixture["start_time_utc"])
        stamp = now()
        if stamp >= start or stamp < started_at or (issued and stamp < datetime.fromisoformat(issued["issued_at"])):
            return issued
        record = result | {"issued_at": stamp.isoformat(), "calculated_at": started_at.isoformat(),
                           "start_time_utc": fixture["start_time_utc"]}
        destination = path
        if issued:
            folder = path.with_suffix(".versions")
            number = 1 if latest == path else int(latest.stem) + 1
            destination = folder / f"{number:08d}.json"
        part = _receipt_key(destination)[3]
        database.save(root, [("elo", game_id, version, part, json_bytes(record))])
        return record


def _calculate(project, game, personal=None, *, personal_id=None, version=None, cutoff=None, mode=c.HISTORY):
    prediction = match_forecast(game, personal, live=True, project=project, as_of_date=cutoff)
    if prediction is None:
        return None
    return prediction | {k: game[k] for k in IDENTITY} | {
        "model_version": METHOD_VERSION, "personal_game_id": personal_id,
        "personal_forecast_version": version, "personal_probabilities": personal, "information_mode": mode}


def _challenger(game, project, cutoff, primary):
    if game.get("stale"):
        return None
    try:
        candidate = candidate_forecast(game, project=project, as_of_date=cutoff)
        if candidate is None:
            return None
        p = candidate["probabilities"]
        if (candidate["cutoff_date_exclusive"] != primary["cutoff_date_exclusive"] or not candidate["model_version"]
                or set(p) != set(primary["probabilities"])
                or not all(type(v) in (float, int) and 0 <= v <= 1 for v in p.values())
                or not isclose(sum(p.values()), 1.0, abs_tol=1e-8)
                or any(k in candidate and candidate[k] != game[k] for k in IDENTITY)):
            raise ValueError("Несогласованный экспериментальный прогноз матча")
        return candidate
    except (ImportError, OSError, ValueError, KeyError, TypeError, SyncError) as exc:
        logging.getLogger(__name__).warning("Optional chance Elo unavailable for %s: %s", game["game_id"], exc)
        return None


def _publication(project):
    # Если между расчётами изменилась версия исходных данных, исключаем пару
    try:
        return (project / "data/moneypuck/current.json").read_bytes()
    except OSError:
        return None


def _issue_pregame(project, game, at, now):
    if (game.get("game_type") != 2 or game.get("state") not in {"FUT", "PRE"}
            or game.get("schedule_state") != "OK" or game.get("team_resolution") not in {"known", "unregistered"}
            or game.get("source", "NHL") != "NHL" or type(game.get("game_id")) is not int
            or divmod(game["game_id"] // 10000, 100) != (game.get("season"), 2)
            or game_key(game, "nhl") is None):
        return None
    try:
        start = datetime.fromisoformat(game["start_time_utc"])
    except (KeyError, TypeError, ValueError):
        return None
    if start.tzinfo is None or at >= start:
        return None
    cutoff = at.astimezone(ZoneInfo("America/New_York")).date()
    publication = _publication(project)
    result = _calculate(project, game, cutoff=cutoff, mode=c.FUTURE)
    if result is None:
        return None
    candidate = _challenger(game, project, cutoff, result)
    if candidate is not None and publication == _publication(project):
        result["evaluation_challenger"] = candidate
    return _remember(_receipt_path(project, game), game, result, at, now)


def outcome_forecast(store, gid, source, job_id=None, *, now=lambda: datetime.now(timezone.utc)):
    if job_id and source != "archive":
        raise c.ServingError("INVALID_ARGUMENT", 422, argument="job_id requires archive source")
    game, archived = _fixture(store, gid, source)
    fixture = _scheduled_identity(store.project, game, source)
    path = _receipt_path(store.project, fixture)
    at = now()
    if source == "nhl":
        receipt = _issue_pregame(store.project, game, at, now)
        if receipt is not None:
            return receipt
    if not job_id:
        receipt = _read_receipt(_latest_receipt(path), fixture)
        if receipt is not None:
            return receipt | {k: game[k] for k in IDENTITY}

    personal, version = None, None
    if archived is not None and (job_id or "PERSONAL" in available(archived)):
        options = dict(method="PERSONAL", information_mode=c.HISTORY, stat_scope=c.SCOPE,
                       law_version=None, forecast_version=None, job_id=job_id)
        meta, law = store.projection(archived["game_id"], options, "forecast", (None, (2, 1), None))
        personal = law["regulation_outcomes"]["probabilities"]
        version = meta["forecast_version"]
    cutoff = at.astimezone(ZoneInfo("America/New_York")).date() if source == "nhl" else None
    model_inputs = game | {"neutral_site": fixture["neutral_site"]} if fixture is not None else game
    result = _calculate(store.project, model_inputs, personal, cutoff=cutoff, version=version,
                        personal_id=archived["game_id"] if personal is not None else None)
    if result is None:
        raise c.ServingError("NOT_AVAILABLE", 404, reason="PREGAME_RATING_UNAVAILABLE")
    return result
