from hashlib import sha256
from io import BytesIO

import numpy as np

from app.backend import database
from config.paths import relocated


def score_bytes(sample, version):
    with np.load(BytesIO(sample), allow_pickle=False) as data:
        if str(data["version"]) != version:
            raise ValueError("CHANGED_SCORE_VERSION")
        score = data["score"]
    target = BytesIO()
    np.savez_compressed(target, score=score, version=version, sample_sha256=sha256(sample).hexdigest())
    return target.getvalue()


def sample_bytes(root, card, kind):
    raw = database.fetch(root, kind, card["version"], gid=card["gid"], part="sample")
    if raw is None:
        path = (root / relocated(card["path"])).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("SAMPLE_PATH")
        raw = path.read_bytes()
    if sha256(raw).hexdigest() != card["sample_sha256"]:
        raise ValueError("R1_SAMPLE_HASH")
    return raw


def score(root, card, kind):
    game_id, version = card["gid"], card["version"]
    packed = database.fetch(root, kind, version, gid=game_id, part="score")
    if packed is None:
        packed = score_bytes(sample_bytes(root, card, kind), version)
    elif database.signature(root, kind, version, gid=game_id, part="sample") != card["sample_sha256"]:
        raise ValueError("R1_SAMPLE_HASH")
    with np.load(BytesIO(packed), allow_pickle=False) as data:
        if str(data["version"]) != version or str(data["sample_sha256"]) != card["sample_sha256"]:
            raise ValueError("CHANGED_SCORE_VERSION")
        return data["score"]
