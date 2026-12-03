from ice_engine.core.state import BlockedInput


def check(test, detail):
    if not test:
        raise BlockedInput(detail)
