from pathlib import Path
from ice_engine.core.files import digest, read_json
from ice_engine.forecast.runtime import contract as c
EVAL = c.r11.r10.R9_MAIN["evaluation_version_R9"]


class Evaluation:
    def __init__(self, path):
        self.path = Path(path)
        self.db = None

    def data(self):
        if self.db is None:
            if not self.path.is_file():
                raise c.ServingError("NOT_AVAILABLE", 503, reason="EVALUATION_SOURCE_OFFLINE")
            self.db = read_json(self.path)
        return self.db

    def view(self, selection):
        doc = self.data()
        if selection in (None, "CURRENT", doc["view"]["evaluation_view_version"]):
            return doc["view"], doc["published"], "OK"
        if selection == "R11_ORIGINAL":
            return dict(evaluation_view_version=digest([c.a1.PARENT_MANIFEST, "R11_ORIGINAL"]), parent_run=c.a1.PARENT,
                        evaluation_version=EVAL, independent_evaluation="NOT_EVALUATED",
                        reason="EVIDENCE_CORRECTION_REQUIRED"), doc["historical"], "SUPERSEDED_EVALUATION"
        if selection == "R4_INITIAL":
            return dict(evaluation_view_version=digest([c.r11.r5.R4_MANIFEST, "R4_INITIAL"]),
                        evaluation_version=c.r11.r5.R4_EVALUATION, independent_evaluation="NOT_EVALUATED",
                        reason="EVENT_OBSERVATION_REPAIR_SUPERSEDED"), {
                        "early_event_summary": dict(historically_reported_added=8, corrected=False)}, "SUPERSEDED_EVALUATION"
        raise c.ServingError("VERSION_MISMATCH", 409)

    def query(self, view, filters, offset, limit):
        ident, data, status = self.view(view)
        comparisons = data.get("paired_differences.csv", [])
        selected = [p for p in comparisons if all(
            (p.get(k) == v or k == "years" and v in (p.get(k) or [])) for k, v in filters.items())]
        counts = dict(total=len(selected), offset=offset, limit=limit)
        extras = {"coverage": data.get("observation_coverage.csv"),
            "calendar_coverage": data.get("calendar_coverage.csv"), "factors": data.get("factorial_attribution.csv"),
            "factor_definitions": data.get("factor_definitions.json"), "shots_attribution": data.get("shot_attribution.csv"),
            "event_scores": data.get("event_scores.csv"), "dependence": data.get("dependence_comparisons.csv"),
            "capabilities": data.get("capability_matrix.csv"), "limitations": data.get("limitations_register.csv"),
            "coverage_sources": data.get("roster_recovery_conclusions.json"),
            "event_observation_replay": data.get("r4_reproduction.json"), "historical_counts": data.get("early_event_summary")}
        return ident, status, dict(comparisons=selected[offset:offset+limit], pagination=counts, **extras)

    def scores(self, view, filters, offset, limit, category):
        ident, data, status = self.view(view)
        name = {"final": "final_scores.csv", "point": "point_forecast_scores.csv",
                "intervals": "confidence_intervals.csv"}[category]
        values = data.get(name) or []
        selected = [r for r in values if all(r.get(k) == v for k, v in filters.items())]
        if category == "intervals":
            selected = [r | dict(value=r["absolute"] if r["status"] == "OK" else None,
                interval_status="OK" if r["status"] == "OK" else "NOT_ESTIMABLE",
                reason=None if r["status"] == "OK" else "LESS_THAN_10_NONEMPTY_TIME_BLOCKS") for r in selected]
        return ident, status, dict(total=len(selected), offset=offset, limit=limit, rows=selected[offset:offset+limit])

    def hypotheses(self, view):
        ident, data, status = self.view(view)
        return ident, status, dict(H1=data.get("h1_reproduction.json"), H1_independent="NOT_EVALUATED",
            adaptation=data.get("adaptation_reconciliation.json"), DRAW=data.get("draw_reproduction.json"),
            PERSONAL=data.get("personal_reproduction.json"), R8_R9=data.get("roster_recovery_conclusions.json"),
            R10=data.get("performance_reproduction.json"), independent_evaluation="NOT_EVALUATED")

    def claims(self, view, claim_id, target, panel, offset, limit):
        ident, _, status = self.view(view)
        doc = self.data()
        claims = list(doc["claims"].values()) if status == "OK" else doc["historical"].get("thesis_evidence_map.csv", [])
        if claim_id is not None:
            matches = [r for r in claims if r["claim_id"] == claim_id]
            if len(matches) != 1:
                raise c.ServingError("NOT_AVAILABLE" if not matches else "CORRUPT_ARTIFACT", 404 if not matches else 503)
            return ident, status, dict(claim=matches[0])
        selected = [r for r in claims if (not target or r.get("target") == target) and (not panel or r.get("numerical_panel") == panel)]
        return ident, status, dict(total=len(selected), offset=offset, limit=limit, claims=selected[offset:offset+limit])
