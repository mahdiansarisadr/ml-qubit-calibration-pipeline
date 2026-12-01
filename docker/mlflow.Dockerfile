# Minimal MLflow tracking server (SQLite backend, local artifact store).
FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1
RUN pip install "mlflow==3.18.0"
RUN useradd --create-home mlflow && mkdir -p /mlflow && chown mlflow /mlflow
USER mlflow
EXPOSE 5000
CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000", \
     "--backend-store-uri", "sqlite:////mlflow/mlflow.db", \
     "--artifacts-destination", "/mlflow/artifacts", "--serve-artifacts"]
