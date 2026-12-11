from collections import OrderedDict
from datetime import timedelta
from functools import lru_cache
from threading import Lock

from app.backend import database
from app.backend.frozen import archive, section
from ice_engine.forecast.runtime import contract
from ice_engine.forecast.runtime.projection import wdl

from .releases import reconstructed_receipt
from .fixtures import classify
from .fixtures import instant
from .fixtures import load_calendar
from .releases import STORE, Reader, load_index
from .releases import HIST
from .releases import context
from .summary import (
    MODEL as MODEL,
    OVERVIEW_FIELDS as OVERVIEW_FIELDS,
    TEAM_FIELDS as TEAM_FIELDS,
    player_metric as player_metric,
    player_summary as player_summary,
    published_summary,
)

SCHEMA = "ice-edge.match-centre.v1"
def archive_summary(card, bank_sha=None, *, policy=contract.PROTOCOL):
    meta = card.meta
    return {"context": context(card.g,meta["forecast_version"],HIST,policy,0.,None,reason="SEALED_BANK",obj=bank_sha), "game_id": card.g, "release_id": meta["forecast_version"],
            "forecast_version": meta["forecast_version"], "issued_at": None,
            "identity": {**{k: meta[k] for k in ("game_id", "date", "season")},
                         **dict(zip(("home", "away"), meta["teams"], strict=True))},
            **{key: meta[key] for key in ("information_mode", "stat_scope", "model")},
            "versions": {key: meta[key] for key in ("law_version", "parameter_version",
                                                    "implementation_version", "numerical_execution_version")},
            "probabilities": wdl(card.team[1])}


def signature(path):
    try:
        stat = path.stat()
        return stat.st_mtime_ns, stat.st_size
    except FileNotFoundError:
        return None


class MatchCentre:
    def __init__(self, service):
        self.service = service
        self.project = service.project
        self.store = getattr(service, "release_store", self.project / STORE)
        self._summaries = OrderedDict()
        self._summary_lock = Lock()
        self._snapshots = lru_cache(maxsize=1)(self._load_snapshots)
        self._snapshot_lock = Lock()

    def _load_snapshots(self, calendar_signature, index_signature):
        return load_calendar(self.project), load_index(self.project, self.store)

    def _reader(self):
        paths = (self.project / "data/moneypuck/schedule/current.json", self.store / "current.json")
        with self._snapshot_lock:
            for _ in range(3):
                keys = tuple(map(signature,paths))
                calendar,index = self._snapshots(*keys)
                if keys == tuple(map(signature,paths)):
                    break
            else:
                raise contract.ServingError("SNAPSHOT_CHANGED",503)
        return Reader(self.project, calendar=calendar, index=index, store=self.store)

    def _summary(self, reader, gid):
        choice=reader.full(gid, read_detail=False)
        if "projection" in choice:
            if not choice["detail_current"]:
                return None
            return choice["projection"]
        if choice.get("reason") in {"FULL_RELEASE_UNREADABLE","PPD","SUSP","CNCL","CANCELLED","TBD"}:
            return None
        if choice.get("bank"):
            return self._archive(gid,choice["bank"]["release_id"])
        receipt = choice.get("detail")
        if receipt and not receipt.get("file"):
            file_signature = self._file_signature(receipt["release_id"])
        else:
            receipt = receipt or reconstructed_receipt(self.project, gid)
            file_signature = None
            if receipt:
                file_signature = database.signature(self.project, "history", receipt["release_id"], gid=gid, part="receipt")
                if not file_signature:
                    file_signature = signature(self.project / receipt["file"])
        if not file_signature or instant(receipt["issued_at"]) > reader.at:
            return self._published(reader, gid, None)[1]
        key = (gid, receipt["release_id"], reader.policy.active, receipt["issued_at"],
               receipt.get("calculated_at"), file_signature, reader.calendar.get("coverage", {}).get("snapshot_sha256"))
        with self._summary_lock:
            if key in self._summaries:
                self._summaries.move_to_end(key)
                return self._summaries[key]

        detail, summary = self._published(reader, gid, None)
        if not summary or detail["release_id"] != receipt["release_id"]:
            return summary
        with self._summary_lock:
            self._summaries[key] = summary
            self._summaries.move_to_end(key)
            if len(self._summaries) > 256:
                self._summaries.popitem(last=False)
        return summary

    def _file_signature(self, release_id):
        if found := database.signature(self.project, "live", release_id):
            return found
        path = self.store / "objects" / (release_id + ".json")
        return signature(path) or signature(path.with_suffix(".json.gz"))

    def _archive(self, gid, version=None, *, view="summary", player_id=None, side=None, metric=None):
        return archive(self.project, gid, version, view, player_id, side, metric)

    def _published(self, reader, gid, version):
        result = reader.full(gid, version=version)
        detail = result.get("detail")
        if not detail and result.get("reason") in {"FULL_RELEASE_UNREADABLE", "HISTORICAL_RELEASE_UNREADABLE"}:
            raise contract.ServingError("CORRUPT_ARTIFACT", 503, reason=result["reason"])
        if result.get("bank"):
            return None,None
        if not detail or (version is not None and version not in (detail["release_id"], detail["forecast_version"])):
            return None, None
        if detail.get("context",{}).get("mode")!="MAIN":
            return None,None
        return detail, published_summary(detail)

    def summaries(self, ids, *, reader=None):
        with database.read_session(self.project):
            reader = reader if reader is not None else self._reader()
            result = {}
            for game_id in dict.fromkeys(ids):
                try:
                    summary = self._summary(reader, game_id)
                    if summary is None and str(game_id) in self.service.calendar:
                        summary = self._archive(game_id)
                    result[str(game_id)] = summary
                except contract.ServingError as exc:
                    if exc.code not in (404, 409):
                        raise
                    result[str(game_id)] = None
            return result

    def coverage(self, hours):
        reader = self._reader()
        limit = reader.at + timedelta(hours=hours)
        ids = [row["game"]["game_id"] for row in reader.calendar["games"].values() if row["game"]["game_type"] == 2
               and classify(row["game"], reader.at) == "ELIGIBLE" and instant(row["game"]["start_time_utc"]) <= limit]
        summaries = self.summaries(ids, reader=reader)
        available = [game_id for game_id in ids if (summaries[str(game_id)] or {}).get("context",{}).get("players")]
        return {"as_of": reader.at.isoformat(), "hours": hours, "scheduled": len(ids), "complete": len(available),
                "full_fraction": len(available) / len(ids) if ids else None,
                "game_ids_without_full_release": [game_id for game_id in ids if game_id not in available],
                "snapshot": reader.calendar.get("coverage", {}).get("snapshot_sha256")}

    def release(self, gid, version=None, *, view="full", player_id=None, side=None, metric=None):
        with database.read_session(self.project):
            reader = self._reader()

            choice = reader.full(gid, version=version, read_detail=False)
            if choice.get("bank"):
                return self._archive(gid, choice["bank"]["release_id"], view=view, player_id=player_id,
                                     side=side, metric=metric)
            if choice.get("reason") in {"FULL_RELEASE_UNREADABLE", "HISTORICAL_RELEASE_UNREADABLE"}:
                raise contract.ServingError("CORRUPT_ARTIFACT", 503, reason=choice["reason"])
            receipt = choice.get("detail")
            if not receipt or not choice.get("detail_current"):
                return None
            release_context = receipt.get("context", {})
            if release_context.get("mode") != "MAIN" or release_context.get("game_id") != int(gid):
                return None
            # Используем ключ, выбранный для календаря, во всех частях страницы
            kind = "history" if release_context["origin"] == HIST else "live"
            return section(self.project, kind, gid, receipt["release_id"], view, player_id, side, metric, receipt)
