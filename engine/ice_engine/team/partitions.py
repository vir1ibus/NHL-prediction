from contextlib import closing
from ice_engine.core.files import digest
from ice_engine.core.state import inside
from ice_engine.recovery.store import reader
from ice_engine.roster.inputs import row_stream
from . import contract as c
from .law import quadrature

PACK = "day TEXT,gid INTEGER,sha256 TEXT,body BLOB", "day,gid"


def path_of(run, item):
    return inside(run.project, item.path)


def receipt(item):
    return dict(file=item.path, sha256=item.sha256, bytes=item.size_bytes,
                descriptor=item.metadata["descriptor"], tables=item.metadata["tables"],
                audit=item.metadata["summary"], producer_run_id=item.producer_run_id)


def documents(path, table):
    with closing(reader(path)) as db:
        yield from (row[-1] for row in row_stream(db, table))


def unit(run, spec, builder):
    run.s["expected_units"] += 1
    return run.publisher.unit(spec, builder)


def new_law(reg, factor, degree, spec):
    sigma = (0., 0.) if reg["status"] == c.BASE else factor["sigma"]
    kernel = kernel_document(tuple(sigma), degree)
    doc = reg | dict(format=c.FORMAT, scope=c.SCOPE, channel=c.CHANNEL, scope_side=["HOME", "AWAY"],
                     versions=spec["versions"], degree=degree, sigma=sigma, kernel_sha256=kernel["sha256"],
                     components=len(kernel["weights"]), factor_id=digest(factor))
    return (doc | dict(forecast_sha256=digest(doc))), kernel
from functools import lru_cache


@lru_cache(maxsize=32)
def kernel_document(sigma, degree):
    w, f = quadrature(*sigma, degree)
    doc = dict(degree=degree, sigma=sigma, weights=w.tolist(), factors=f.tolist())
    return doc | dict(sha256=digest(doc))
