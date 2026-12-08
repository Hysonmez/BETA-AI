FROM --platform=$BUILDPLATFORM python:3.10-slim-bookworm AS model
WORKDIR /app
COPY src/modeli_hazirla.py src/
COPY model/indir.txt model/LICENSE-Perch model/NOTICE-Perch model/
RUN python src/modeli_hazirla.py --hedef /perch-v2

FROM python:3.10-slim-bookworm
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TF_CPP_MIN_LOG_LEVEL=2
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt \
    && python -m pip check
COPY src/ src/
COPY --from=model /perch-v2 /app/model/perch-v2
COPY LICENSE /app/LICENSE
USER 65532:65532
ENTRYPOINT ["python", "/app/src/perch.py", "--model", "/app/model/perch-v2"]
