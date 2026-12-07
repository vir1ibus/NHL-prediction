import numpy as np
from ice_engine.team.parent import check


def categorical(weights, rng):
    cdf = weights.cumsum(axis=1)
    check(np.all(cdf[:, -1] > 0.), "T10R1_SAMPLER_EMPTY_CONDITION")
    points = rng.random(len(weights)) * cdf[:, -1]
    return np.sum(cdf <= points[:, None], axis=1)
