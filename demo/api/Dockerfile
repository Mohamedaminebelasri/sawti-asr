# API de la démo HITL (D058) : E4c en glouton sur CPU. Construit depuis la racine du dépôt.
# Le modèle n'est PAS dans l'image : models/ est monté en lecture seule (scripts/hitl/fetch_e4c.py).
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONUTF8=1 PIP_NO_CACHE_DIR=1 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TRANSFORMERS_VERBOSITY=error
WORKDIR /app
RUN pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
COPY demo/api/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-deps .
COPY configs/hitl.yaml configs/data.yaml ./configs/
COPY demo/__init__.py ./demo/
COPY demo/api ./demo/api
COPY demo/static ./demo/static
COPY eval/hitl ./eval/hitl
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=120s --retries=12 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "demo.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
