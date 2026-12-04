from ice_engine.individual import lineup as flex_mixture
from ice_engine.individual.lineup import Support
from ice_engine.individual.lineup import old_fixed


def individual(base, component, clock, reserve, flex):
    old, _ = old_fixed(component, clock, base)
    return flex_mixture.Mixture(old, Support(reserve), Support(flex), .10, .05)
