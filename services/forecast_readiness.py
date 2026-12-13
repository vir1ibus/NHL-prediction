from collections import Counter
from datetime import timedelta

from .fixtures import BLOCKED, classify, instant, now_utc, revision
from .releases import Reader
from .worker import MAX_SOURCE_AGE, deadline


def future_readiness(project, *, store=None, compact_only=False):
    reader = Reader(project, store=store)
    reader.compact_only = compact_only
    eligible, admitted = 0, 0
    ready = []
    reasons = Counter()
    missing = Counter()
    for game_id, fixture in reader.calendar["games"].items():
        if fixture["game"]["game_type"] != 2 or classify(fixture["game"], reader.at) != "ELIGIBLE":
            continue
        eligible += 1
        entry = reader.index["games"].get(game_id, {})
        target = entry.get("target", {}).get("detail")
        status = entry.get("jobs", {}).get(target, {})
        admitted += status.get("input_status") == "READY"
        if error := status.get("error"):
            reasons[error] += 1
        if resource := status.get("missing_resource"):
            missing[resource] += 1
        details = reader.full(game_id, read_detail=False)
        if "INDEX_PENDING" in details.get("excluded", {}).values():
            missing["INDEX_PENDING"] += 1
            continue
        if details.get("detail_current") and details.get("context",{}).get("origin")=="LIVE_PREMATCH" and details["context"]["players"]:
            result = details["detail"]
            ready.append({"game_id": int(game_id), "detail_release_id": result["release_id"], "issued_at": result["issued_at"],
                          "start_time_utc": fixture["game"]["start_time_utc"]})
    return {"checking": bool(missing["INDEX_PENDING"]), "locally_verified_fixtures": eligible, "compatible_recipes": admitted, "ready_forecasts": len(ready),
            "live_ready": bool(eligible and len(ready) == eligible),
            "first_real_release_exists": bool(ready), "reasons": sorted(reasons), "missing_by_reason": dict(reasons),
            "missing": sorted(missing), "missing_by_resource": dict(missing),
            "verified_release": min(ready, key=lambda row: row["issued_at"], default=None)}


def report(project, *, reader=None, at=None, regular_only=False, verified_details=None):
    reader = reader or Reader(project, at=at or now_utc())
    at = reader.at
    calendar, index = reader.calendar, reader.index
    evidence = calendar.get("coverage", {})
    time_counts = {kind: Counter() for kind in ("outcome", "detail")}
    ended = {kind: Counter() for kind in time_counts}
    for game_id, entry in index["games"].items():
        fixture = calendar["games"].get(game_id, {}).get("game", {})
        current_start = instant(fixture.get("actual_start_time_utc")) or instant(fixture.get("start_time_utc"))
        for job in entry["jobs"].values():
            if job.get("pair_only") or job.get("continued_by"):
                continue
            due, start = instant(job["due_at"]), instant(job["start_time_utc"])
            if job["revision"] == entry.get("active_revision") and current_start:
                start = min(start, current_start)
            counts = time_counts[job["kind"]]
            receipt = job.get("receipt", {})
            issued = instant(receipt.get("issued_at"))
            inherited = instant(job.get("covered_at"))
            first = min((stamp for stamp in (inherited, issued) if stamp and stamp < start), default=None)
            obligations = [(due, first, job["late_discovery"], job["trigger"])]
            # Старый прогноз остаётся доступным в поиске,
            # даже если новые данные требуют обновить его в срок
            if inherited and issued and inherited < issued and job["trigger"] == "schedule":
                try:
                    inputs_at = instant(reader.object(receipt).get("inputs_known_at"))
                except (OSError, KeyError, TypeError, ValueError):
                    inputs_at = None
                if inputs_at and inherited < inputs_at < start:
                    obligations.append((deadline(inputs_at, start, job["kind"]), issued,
                                        inputs_at >= start-timedelta(hours=1), "inputs"))
            stopped = instant(job.get("superseded_at") or job.get("stopped_at")) or at
            for due_at, release, late_discovery, trigger in obligations:
                prefix = "first_" if trigger == "schedule" else "update_"
                if release and release < start:
                    counts["published"] += 1
                    if release > start - timedelta(hours=1):
                        counts["under_hour_buffer"] += 1
                if late_discovery:
                    counts["late_discovery"] += 1
                if job["status"] in {"superseded", "withdrawn"} and not release and stopped < due_at:
                    counts["ended_before_due"] += 1
                    continue
                if at < due_at:
                    counts["not_yet_due"] += 1
                    counts[prefix + "not_yet_due"] += 1
                    continue
                on_time = release is not None and release < start and release <= due_at
                counts["due"] += 1
                counts["on_time" if on_time else "missed"] += 1
                counts[prefix + ("on_time" if on_time else "missed")] += 1
                if at >= start:
                    ended[job["kind"]]["due"] += 1
                    ended[job["kind"]]["on_time" if on_time else "missed"] += 1

    fixture_rows, exclusions = [], []
    counts = Counter()
    errors = Counter()
    for game_id, row in calendar["games"].items():
        fixture = row["game"]
        status = classify(fixture, at)
        if regular_only and status == "ELIGIBLE" and fixture["game_type"] != 2:
            exclusions.append({"game_id": int(game_id), "home": fixture["home"], "away": fixture["away"],
                               "state": "OUTSIDE_REGULAR_CHAMPIONSHIP", "start_time_utc": fixture["start_time_utc"]})
            continue
        if status != "ELIGIBLE":
            start = instant(fixture.get("start_time_utc"))
            if status in BLOCKED | {"START_EXPIRED"} or (status not in {"FINISHED", "STARTED"} and (not start or start >= at)):
                exclusions.append({"game_id": int(game_id), "home": fixture["home"], "away": fixture["away"],
                                   "state": status, "start_time_utc": fixture.get("start_time_utc")})
            continue
        read = reader.get(game_id) if verified_details is None else reader.get(game_id, read_detail=False)
        entry = index["games"].get(game_id, {})
        disputed = game_id in evidence.get("conflicts", {})
        detail = read["detail"]
        outcome = read["outcome"]
        verified = None if verified_details is None else verified_details.get(int(game_id))
        if detail and verified_details is not None and (not verified or verified["release_id"] != detail["release_id"]):
            detail, read["detail_current"], read["reason"] = None, False, "LOCAL_PERSONAL_VERIFICATION_FAILED"
        current = read.get("outcome_current") and not disputed
        category = "detailed" if current and read["detail_current"] else "only_outcome" if current else "no_outcome"
        counts[category] += 1
        record = {"game_id": int(game_id), "home": fixture["home"], "away": fixture["away"],
                  "start_time_utc": fixture["start_time_utc"], "schedule_revision": revision(fixture),
                  "schedule_page_sha256": row.get("page"), "first_seen": row.get("first_seen", row["at"]),
                  "category": category, "disputed_schedule": disputed,
                  "expected_home_players": None, "expected_away_players": None,
                  "available_home_players": 0, "available_away_players": 0}
        if detail and verified:
            for side, coordinate_count in verified["coordinate_counts"].items():
                record[f"expected_{side.lower()}_players"] = coordinate_count
                record[f"available_{side.lower()}_players"] = coordinate_count
        elif detail:
            for side in ("HOME", "AWAY"):
                record[f"expected_{side.lower()}_players"] = len(detail["expected_roster"]["players"][side])
                record[f"available_{side.lower()}_players"] = sum(
                    player["side"] == side and player["player_id"] is not None for player in detail["players"])
        for kind, release in (("outcome", outcome), ("detail", detail)):
            job = entry.get("jobs", {}).get(entry.get("target", {}).get(kind), {})
            prefix = kind + "_"
            for key in ("first_seen", "due_at", "attempts", "next_attempt_at", "retry_on", "input_id", "method_version", "status"):
                record[prefix + key] = job.get(key)
            record[prefix + "issued_at"] = release.get("issued_at") if release else None
            record[prefix + "release_id"] = release.get("release_id") if release else None
            record[prefix + "error"] = job.get("error")
            if kind == "detail":
                record["detail_input_status"] = job.get("input_status")
                record["detail_resource"] = job.get("missing_resource")
                for side in ("HOME", "AWAY"):
                    known = job.get("input_context", {}).get(side, {})
                    record[f"input_{side.lower()}_history_matches"] = known.get("team_history_count", len(known.get("team_games") or []))
                    record[f"input_{side.lower()}_candidate_ids"] = known.get("candidate_count", len(known.get("candidates") or []))
                    if not detail:
                        record[f"expected_{side.lower()}_players"] = job.get("expected_players", {}).get(side)
            record[prefix + "age_to_publish_seconds"] = None
            if release and job.get("first_seen"):
                record[prefix + "age_to_publish_seconds"] = (
                    instant(release["issued_at"]) - instant(job["first_seen"])).total_seconds()
        if not current:
            errors[record["outcome_error"] or ("SCHEDULE_CONFLICT" if disputed else "OUTCOME_NOT_CURRENT")] += 1
        if category != "detailed":
            errors[read.get("reason") or record["detail_error"] or "DETAIL_NOT_CURRENT"] += 1
        record["suitable_for_pregame_evaluation"] = bool(outcome and instant(outcome["issued_at"]) < instant(fixture["start_time_utc"]))
        fixture_rows.append(record)
    fixture_rows.sort(key=lambda row: (row["start_time_utc"], row["game_id"]))
    exclusions.sort(key=lambda row: (row.get("start_time_utc") or "", row["game_id"]))
    coordinate_count = len(fixture_rows)
    outcomes = counts["detailed"] + counts["only_outcome"]
    imported = instant(evidence.get("imported_at"))
    fresh = bool(imported and timedelta(0) <= at - imported <= MAX_SOURCE_AGE)
    summary = {"as_of_utc": at.isoformat(), "schedule_snapshot": evidence.get("snapshot_sha256"),
               "schedule_imported_at": evidence.get("imported_at"), "last_successful_at": evidence.get("last_successful_at"),
               "coverage_start": evidence.get("first_date"), "coverage_end": evidence.get("last_date"),
               "schedule_complete": bool(evidence.get("complete")), "schedule_fresh": fresh,
               "expected_weeks": len(evidence.get("expected_weeks", ())),
               "imported_weeks": sum(key in evidence.get("pages", {}) for key in evidence.get("expected_weeks", ())),
               "source_errors": evidence.get("errors", {}), "disputed_count": len(evidence.get("conflicts", {})),
               "n": coordinate_count, "outcome": outcomes, "detailed": counts["detailed"], "only_outcome": counts["only_outcome"],
               "no_outcome": counts["no_outcome"], "categories_reconcile": sum(counts.values()) == coordinate_count,
               "outcome_fraction": outcomes / coordinate_count if coordinate_count and evidence.get("complete") and fresh else None,
               "detailed_fraction": counts["detailed"] / coordinate_count if coordinate_count and evidence.get("complete") and fresh else None,
               "missing_reasons": dict(errors), "obligations": {k: dict(v) for k, v in time_counts.items()},
               "started_game_obligations": {k: dict(v) for k, v in ended.items()},
               "full_coverage": bool(coordinate_count and evidence.get("complete") and fresh and counts["detailed"] == coordinate_count
                                     and all(not row["missed"] for row in time_counts.values()))}
    if not coordinate_count and summary["schedule_complete"]:
        summary["message"] = "В расписании нет подходящих будущих матчей"
    return {"summary": summary, "games": fixture_rows, "excluded": exclusions,
            "conflicts": evidence.get("conflicts", {})}
