import sys
from pathlib import Path

# При запуске Streamlit каталог страницы стоит перед корнем приложения
# Даём пакету app приоритет перед одноимённым файлом страницы
PROJECT = Path(__file__).resolve().parents[3]
for folder in (PROJECT / "engine", PROJECT):
    location = str(folder)
    if location in sys.path:
        sys.path.remove(location)
    sys.path.insert(0, location)
