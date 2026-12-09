from functools import lru_cache
from hashlib import sha256
import json
from zipfile import ZipFile

from ice_engine.core.files import digest, file_hash, read_json
from ice_engine.core.state import inside


def bind(project, target, seal, optimizer):
    config = read_json(inside(project, "config/integrity.json"))
    if file_hash(target / "runtime_manifest.json") != config["runtime_sha256"]:
        raise ValueError("Изменился реестр архивных прогнозов")
    for rel, expected in config["current"].items():
        if file_hash(inside(project, rel)) != expected:
            raise ValueError(f"Изменился код выпуска {rel}")

    # Проверка архивных версий по исходным контрольным суммам
    bundle = inside(project, "config/frozen_sources.zip")
    if file_hash(bundle) != config["sources_sha256"]:
        raise ValueError("Изменился архив исходного кода")
    with ZipFile(bundle) as sources:
        report = sources.read("release/runtime_manifest.json")
        if sha256(report).hexdigest() != seal["original_sha256"]:
            raise ValueError("Изменились сведения об исходном выпуске")
        for group in (json.loads(report)["serving_source_code"], optimizer):
            for rel, expected in group.items():
                if sha256(sources.read(rel)).hexdigest() != expected:
                    raise ValueError(f"Изменился исходный файл {rel}")
    return digest(config)


# Исходные параметры нужны только для восстановления опубликованного прогноза
@lru_cache(maxsize=4)
def archived_identity(project):
    bundle = inside(project, "config/frozen_sources.zip")
    expected = read_json(inside(project, "config/integrity.json"))["sources_sha256"]
    if file_hash(bundle) != expected:
        raise ValueError("Изменился архив исходного кода")
    with ZipFile(bundle) as sources:
        return json.loads(sources.read("release/identity.json"))
