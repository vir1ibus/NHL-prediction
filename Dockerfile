FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    NUMBA_CACHE_DIR=/tmp/numba \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    NUMBA_NUM_THREADS=1 \
    BLIS_NUM_THREADS=1 \
    ICE_EDGE_CONTAINER=1 \
    ICE_EDGE_AUTO_UPDATE=0

WORKDIR /app

# Для Linux устанавливаем пакеты из колёс отдельно от библиотек Windows
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt \
    && python -m pip check \
    && python -B -c "import fastapi, uvicorn, streamlit, numba, sklearn, scipy, psutil; from zoneinfo import ZoneInfo; ZoneInfo('America/New_York')"

RUN groupadd --gid 1000 ice && useradd --uid 1000 --gid ice --create-home ice
# Включаем только файлы из разрешённого списка в .dockerignore
COPY . ./
RUN test -f app/backend/launcher.py && test -f services/maintenance.py \
    && test -f app/interface/app.py && test -f engine/ice_engine/core/files.py \
    && test -f app/interface/ice_edge/not_found.html && test -f app/interface/ice_edge/about_scores.json \
    && test ! -e app/vendor && test ! -e data && test ! -e models
USER ice
EXPOSE 8501
CMD ["python", "-B", "-m", "app.backend.launcher", "--container"]
