import numpy as np
from ice_engine.forecast.score import draw as release
from ice_engine.forecast.score.draw import ConditionalDraw
from ice_engine.forecast.versions import PlayerGoals as contract
from ice_engine.forecast.personal.forecast import roster_inputs
from ice_engine.forecast.personal.law import allocate_retaining_residual

NAMED_SEED = 20261202
NAMED_NAMESPACE = 137
FIELDS = ("shots", "goals", "time", "anonymous", "budget", "state")


def sample_personal(forecast, rate, size, stream, *, draw_law=None):
    law = draw_law if draw_law is not None else ConditionalDraw(forecast)
    original, goals, allocations, _ = release.shared_draw(law, contract.B, contract.DRAW_VERSION, size, stream)
    options, _, _ = roster_inputs(forecast, rate)
    index = contract.METHODS.index(contract.PERSONAL)
    fresh = np.random.default_rng(np.random.SeedSequence([NAMED_SEED, forecast.id, stream, NAMED_NAMESPACE]))
    sides = []
    for i, (side, (current, _)) in enumerate(zip(original.sides, allocations, strict=True)):
        values = {k: getattr(side, k) for k in FIELDS}
        values["goals"] = allocate_retaining_residual(
            side.shots, original.conversion[i], current, options[i][index], fresh.random(side.shots.shape))
        sides.append(values)
    return original.volume, goals, sides
