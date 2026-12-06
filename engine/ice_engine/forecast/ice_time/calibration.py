from contextlib import closing
from functools import lru_cache

import numpy as np
from ice_engine.baselines.storage import unpacked
from ice_engine.recovery.store import reader


def fit_at(db,month):
    sha,body=db.execute("SELECT sha256,body FROM fitted WHERE day=?",(month+"-01",)).fetchone()
    d=unpacked(body,sha)
    d["errors"]["pooled"]=np.asarray(d["errors"]["pooled"])
    d["errors"]["roles"]={k:np.asarray(v) for k,v in d["errors"]["roles"].items()}
    return d


@lru_cache(maxsize=2)
def sealed_fit(file,month):
    with closing(reader(file)) as db:
        return fit_at(db,month)
