import hashlib
import json
import os
import stat
from pathlib import Path
from zipfile import ZipFile


def verify_bundle(archive):
    with ZipFile(archive) as data:
        members = data.namelist()
        if len(set(members)) != len(members):
            raise ValueError("Повторяющиеся имена в архиве")
        manifest = json.loads(data.read("manifest.json"))
        expected = manifest["output_sha256"]
        if set(members) != set(expected) | {"manifest.json"}:
            raise ValueError("Перечень архива расходится с манифестом")
        for name, wanted in expected.items():
            with data.open(name) as item:
                if hashlib.file_digest(item, "sha256").hexdigest() != wanted:
                    raise ValueError(f"Расхождение SHA-256 для {name}")
        return len(expected)


def _display(path, project):
    return path.relative_to(project).as_posix() if path.is_relative_to(project) else str(path)


def _link(path):
    try:
        record = path.lstat()
    except FileNotFoundError:
        return False
    return (stat.S_ISLNK(record.st_mode)
            or bool(getattr(record, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT))


def _within(project, value):
    # Сначала проверяем путь. Исключаем ссылки и точки соединения
    # Windows, даже если они ведут внутрь проекта
    path = Path(os.path.abspath(project / value))
    if not path.is_relative_to(project):
        raise ValueError("Путь за пределами выбранного проекта. Используйте вход внутри --project.")
    current = project
    for part in path.relative_to(project).parts:
        current = current / part
        if _link(current):
            raise ValueError(f"Ссылка или точка повторного разбора в проекте пропущена: {_display(current, project)}")
    return path
