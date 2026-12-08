from ice_engine.forecast.score.inputs import Recipes
from ice_engine.forecast.allocation.geometry import FORBIDDEN, build


def from_support(project,part,support,stack):
    rec=Recipes(project,part,stack)
    return rec,rec.open(support)


def first_names(forecast):
    return [next((j for j,code in enumerate(build(side,keys).codes[:-4]) if code!=FORBIDDEN),None)
            for keys,side in zip(forecast.keys,forecast.law.flex["sides"],strict=True)]
