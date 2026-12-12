from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from functools import lru_cache
from pathlib import Path

from ice_engine.core.files import atomic_write, digest, file_hash, json_bytes, read_json
from ice_engine.forecast.runtime import contract
from ice_engine.ratings import (
    INITIAL,
    METHOD_VERSION,
    METHOD_VERSION as ELO_VERSION,
    SCALE,
    SEASON_CARRY,
    SEED,
    Game,
    PregameRating,
    _replay,
    combine_games,
    forecast_from_rating,
    read_published,
    read_seed,
)
from ice_engine.sources.teams import game_key

from . import ABSENT
from .fixtures import LEAGUE_ZONE
from .fixtures import instant
from .fixtures import now_utc
from .fixtures import regulation_final
from .score_tilt import RULE, conditional_elo

OUTCOME_VERSION = METHOD_VERSION + "/published-slice-v1"
DETAIL_VERSION = "joint-serving-prospective-v2"
DETAIL_MISSING = "SEASON_PARAMETERS_UNAVAILABLE"
DETAIL_RESOURCE = (
    "Утверждённый совместный предматчевый пакет для сезона и типа игры "
    "(параметры, история команд, датированные профили и списки кандидатов обеих сторон)"
)


@lru_cache(maxsize=4)
def _seed(path, version):
    return list(read_seed(path)), file_hash(path)


@dataclass(frozen=True)
class Slice:
    cutoff: str
    key: str
    available_at: str
    sources: dict
    games: tuple
    ratings: tuple

    def prediction(self, fixture):
        identity = game_key(fixture, "nhl")
        if fixture.get("game_type") != 2 or not identity:
            raise ValueError("OUTCOME_GAME_TYPE_OR_IDENTITY_UNSUPPORTED")
        game_id = fixture["game_id"]
        season, _, home, away = identity
        if divmod(game_id // 10000, 100) != (season, 2):
            raise ValueError("OUTCOME_GAME_TYPE_OR_IDENTITY_UNSUPPORTED")
        if any(g.game_id == game_id for g in self.games):
            raise ValueError("TARGET_ALREADY_IN_HISTORY")
        ratings, counts, totals, previous = self.ratings
        carry = SEASON_CARRY ** (season - previous) if previous is not None else 1.0
        h, a = (INITIAL + carry * (ratings.get(team, INITIAL) - INITIAL) for team in (home, away))
        if not counts[home] or not counts[away]:
            raise ValueError("TEAM_HISTORY_UNAVAILABLE")
        rating = PregameRating(h, a, 1 / (1 + 10 ** ((a-h) / SCALE)), counts[home], counts[away], totals)
        return forecast_from_rating(rating, neutral_site=fixture.get("neutral_site") is True) | {
            "cutoff_date_exclusive": self.cutoff, "model_version": METHOD_VERSION,
            "personal_probabilities": None, "personal_game_id": None, "personal_forecast_version": None,
            "information_mode": "prospective",
        }


def _admitted_game(season, cutoff, game):
    return game.season <= season and game.date < cutoff


class History:
    def __init__(self, project, calendar, at=None):
        self.at = at or now_utc()
        self.cache = {}
        self.paths = {}
        self.path_known_at = {}
        self.errors = {}
        seed = project / SEED
        archive, seed_sha = _seed(seed, seed.stat().st_mtime_ns)
        self.seed_sha = seed_sha
        self.archive = archive
        self.money = []
        self.official = []
        money_root = project / "data/moneypuck"
        pointer = money_root / "current.json"
        try:
            entries = read_json(pointer)["seasons"]
        except FileNotFoundError:
            entries = {}
        except ABSENT as error:
            entries = {}
            self.errors["MoneyPuck"] = str(error)
        for season, row in entries.items():
            try:
                obj = row["files"]["games.json"]
                path = (money_root / obj["file"]).resolve()
                if not path.is_relative_to(money_root.resolve()) or file_hash(path) != obj["sha256"]:
                    raise ValueError("Нарушена целостность опубликованной истории")
                known = instant(row.get("checked_at"))
                if not known or known > self.at:
                    continue
                self.money.extend((g, known) for g in read_published((path,)) if g.score is not None)
                self.paths[int(season)] = obj["sha256"]
                self.path_known_at[int(season)] = known
            except ABSENT as error:
                self.errors[f"MoneyPuck:{season}"] = str(error)

        conflicts = calendar.get("coverage", {}).get("conflicts", {})
        for game_id, row in calendar["games"].items():
            game = row["game"]
            known = instant(row.get("fact_seen", row["at"]))
            if (game_id in conflicts or not known or known > self.at or game["game_type"] != 2
                    or not (identity := game_key(game, "nhl"))):
                continue
            score = regulation_final(game)
            if score is not None:
                self.official.append((Game(int(game_id), *identity, score), known, row.get("page")))
        self.availability = sorted({*(known for _, known in self.money), *(known for _, known, _ in self.official),
                                    *self.path_known_at.values()})

    def for_game(self, fixture):
        cutoff = min(fixture["date"], self.at.astimezone(LEAGUE_ZONE).date().isoformat())
        key = fixture["season"], cutoff
        if key not in self.cache:
            self.cache[key] = self._before(*key)
        return self.cache[key]

    def for_release(self, fixture, package):
        """Для PERSONAL берём рейтинг, доступный на дату расчёта."""
        as_of = instant(package.get("as_of"))
        cutoff = package.get("information_cutoff")
        if (not as_of or as_of > self.at or not cutoff or cutoff > min(fixture["date"],
                as_of.astimezone(LEAGUE_ZONE).date().isoformat())):
            return None
        membership = bisect_right(self.availability, as_of)
        key = fixture["season"], cutoff, membership
        if key not in self.cache:
            # Временем фиксации доступных данных считаем первую дату набора
            first = self.availability[membership-1] if membership else as_of
            self.cache[key] = self._before(fixture["season"], cutoff, known_by=first)
        frozen = self.cache[key]
        if instant(frozen.available_at) > as_of:
            # В начальном наборе нет новых результатов матчей с известной датой
            return self._before(fixture["season"], cutoff, known_by=as_of)
        return frozen

    def _before(self, season, cutoff, *, known_by=None):
        limit = self.at if known_by is None else known_by

        archive = [game for game in self.archive if _admitted_game(season, cutoff, game)]
        money = [(game, known) for game, known in self.money if _admitted_game(season, cutoff, game) and known <= limit]
        official = [(game, known, page) for game, known, page in self.official if _admitted_game(season, cutoff, game) and known <= limit]
        # Сначала берём MoneyPuck и проверенные исходные данные.
        # Официальным итогом заполняем только пропуски
        combined = combine_games(archive, (game for game, _ in money))
        used = combine_games(combined.values(), (game for game, _, _ in official))
        known = [stamp for game, stamp in money if used.get(game.game_id) == game]
        pages = {}
        for game, stamp, page in official:
            if used.get(game.game_id) == game and combined.get(game.game_id) != game:
                known.append(stamp)
                if page:
                    pages[str(game.game_id)] = page
        games = tuple(sorted((game for game in used.values() if game.score is not None),
                             key=lambda game: game.game_id))
        recent = [g for g in games if g.season >= season-1]
        # Хеш зависит от входных данных модели. Повторный импорт и обновление
        # самого матча не должны менять версию предматчевого прогноза
        fingerprint = digest([(g.game_id, *g.identity, g.score) for g in games])
        latest = max(known, default=None)
        if latest:
            # Результаты игрового дня учитываем в рейтинге со следующего дня
            if recent:
                last_date = max(datetime.fromisoformat(g.date).date() for g in recent)
                latest = max(latest, datetime.combine(last_date + timedelta(days=1), time(), LEAGUE_ZONE))
            latest = min(latest, self.at)
        paths = {year: self.paths[year] for year, known in self.path_known_at.items() if known <= limit}
        return Slice(cutoff, fingerprint, (latest or limit).isoformat(),
                     {"seed_sha256": self.seed_sha, "moneypuck_games_sha256": paths,
                      "nhl_result_pages": pages, "sources_with_errors": self.errors}, games, _replay(games))


# Проверяем утверждённые параметры и выбираем сохранённый выпуск
METHOD = "joint-serving-prospective-unified-elo-v1"
PROTOCOL = "UNITED_ELO1"
DECISION = Path("services/outcome_policy.json")
POINTER = Path("data/forecasts/upcoming/full_release_policy.json")


@dataclass(frozen=True)
class Policy:
    alpha: float
    quality_sha256: str | None
    active: str

    @property
    def version(self):
        return digest({"rule": RULE, "publication": METHOD, "alpha": self.alpha,
                       "draw_version": contract.LAWS["DRAW"], "personal_version": contract.LAWS["PERSONAL"],
                       "elo_version": ELO_VERSION, "quality_sha256": self.quality_sha256})


def load_policy(project):
    try:
        active = read_json(project / POINTER)["active"]
        if active not in {"baseline", "unified"}:
            raise ValueError("Invalid full release policy")
    except ABSENT:
        active = "unified"
    try:
        record = read_json(project / DECISION)
        decision = record["decision"]
        signed = record["sha256"]
        alpha = decision["operational_alpha"]
        if (signed != digest(decision) or decision["rule"] != RULE or type(alpha) not in (int, float)
                or alpha != 0 or decision["outcome"] != "keep_alpha_zero"):
            raise ValueError("Unverified Elo quality decision")
        return Policy(float(alpha), signed, active)
    except ABSENT:
        return Policy(0., None, active)


def set_active(project, active):
    if active not in {"baseline", "unified"}:
        raise ValueError("Invalid full release policy")
    pointer = project / POINTER
    pointer.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(pointer, json_bytes({"active": active}))
    return load_policy(project)


def pregame_input(fixture, package, history):
    """Для Elo используем данные из того же набора, доступного до матча."""
    base = {"q_elo": None, "elo_version": ELO_VERSION, "draw_version": contract.LAWS["DRAW"],
            "baseline_law_version": contract.LAWS["PERSONAL"], "information_cutoff": package["information_cutoff"],
            "information_mode": "prospective", "inputs_as_of": package["as_of"]}
    if history is None:
        return base | {"reason": "ELO_UNAVAILABLE"}
    day, known_at = history.cutoff, instant(history.available_at)
    as_of, start = instant(package["as_of"]), instant(fixture["start_time_utc"])
    base |= {"elo_cutoff": day, "elo_known_at": history.available_at, "elo_input_id": history.key,
             "elo_source_versions": history.sources}
    if day != package["information_cutoff"] or not (known_at and as_of and start and known_at <= as_of < start):
        return base | {"reason": "ELO_PREGAME_CUTOFF_MISMATCH"}
    try:
        p = history.prediction(fixture)
        q = conditional_elo(p["elo_probabilities"])
        if (p["method"], p["scope"], p["cutoff_date_exclusive"], p["information_mode"]) != (
                "ELO", contract.SCOPE, day, "prospective") or q is None:
            raise ValueError("ELO_NOT_ADMISSIBLE")
        return base | {"q_elo": q, "reason": None}
    except ABSENT:
        return base | {"reason": "ELO_INVALID"}


def request(policy, fixture, package, history):
    source = pregame_input(fixture, package, history)
    return source | {"alpha": policy.alpha if policy.active == "unified" else 0.,
                     "policy_version": policy.version, "quality_sha256": policy.quality_sha256}
