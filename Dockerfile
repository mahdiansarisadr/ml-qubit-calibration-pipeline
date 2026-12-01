# Calibration runner image: `docker run --rm -v $PWD/runs:/app/runs qcal run`
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg

WORKDIR /app

# git is used only to stamp the commit into run metadata
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[tracking]"

COPY configs ./configs

RUN useradd --create-home qcal && mkdir -p /app/runs && chown -R qcal /app
USER qcal

ENTRYPOINT ["qcal"]
CMD ["run", "--config", "configs/default.yaml", "--runs-dir", "runs"]
