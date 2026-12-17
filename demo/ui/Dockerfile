# Interface Gradio de la démo HITL (D058) : appelle l'API, ne charge pas le modèle.
# Aucun audio dans l'image : les exemples sont lus dans demo_data/e2e, monté en lecture seule (docker-compose.yml).
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONUTF8=1 PIP_NO_CACHE_DIR=1 GRADIO_ANALYTICS_ENABLED=False \
    HITL_UI_HOST=0.0.0.0 HITL_UI_PORT=7860
WORKDIR /app
COPY demo/ui/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt
COPY demo/ui/app.py demo/ui/ui_helpers.py ./
COPY demo/static/fonts ./static/fonts
EXPOSE 7860
CMD ["python", "app.py"]
