from contextlib import closing
from ice_engine.baselines.storage import unpacked
from ice_engine.recovery.store import reader
from . import factor


def read_game(db,table,gid):
    x=db.execute(f"SELECT sha256,body FROM {table} WHERE gid=?",(gid,)).fetchone()
    return unpacked(x[1],x[0]) if x else None


def factor_previous(path):
    if path is None:
        return factor.Past()
    with closing(reader(path)) as db:
        _,h,data=db.execute("SELECT * FROM state WHERE id=1").fetchone()
    return factor.Past(unpacked(data,h))
