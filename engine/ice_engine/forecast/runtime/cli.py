import os
import sys
from ice_engine.core.files import file_hash, read_json
from ice_engine.core.state import inside
from ice_engine.forecast.runtime import contract as c


def setup(project):
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
                "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    local_http = project/"app/vendor"/"serving"
    if local_http.is_dir():
        sys.path.insert(0, str(local_http))


def installed_runtime(project):
    release = read_json(inside(project, c.INSTALL))
    policy = {k: v for k, v in release.items() if k != "release"}
    c.require(policy == c.policy(True), "NO_ACCEPTED_SERVING_POLICY")
    pointer = release["release"]
    path = inside(project, pointer["runtime_dir"])
    c.require(file_hash(path / "runtime_manifest.json") == pointer["runtime_manifest_sha256"],
              "CURRENT_SERVING_STORE_CHANGED")
    return pointer, path
