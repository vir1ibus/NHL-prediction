from functools import lru_cache
from hashlib import sha256
from pathlib import Path

BUILD = "ice-edge-2026-12-19-moneypuck"
ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = tuple(sorted({
    "app/.streamlit/config.toml", "config/__init__.py", "config/paths.py", "app/__init__.py", "engine/__init__.py", "requirements.txt", "ice_control.py", "upcoming.py",
    *(p.relative_to(ROOT).as_posix() for group in ("app/interface","app/backend","engine/compat","engine/goalies","services")
      for p in (ROOT/group).rglob("*") if p.is_file() and p.suffix in
      {".py",".css",".svg",".json",".mjs",".html"} and "__pycache__" not in p.parts)
}))


@lru_cache(maxsize=3)
def build_sha(project):
    identity = sha256()
    for name in SOURCE_FILES:
        identity.update(name.encode("utf-8"))
        identity.update(b"\0")
        identity.update(sha256((project / name).read_bytes()).digest())
    return identity.hexdigest()

