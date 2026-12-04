from ice_engine.core.state import BlockedInput


def check(condition, reason):
    if not condition:
        raise BlockedInput(reason)


def receipt_map(rows):
    return {r["descriptor"]["calculation_key"]: [r["sha256"], r["tables"]] for r in rows}
