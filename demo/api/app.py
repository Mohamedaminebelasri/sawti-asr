"""API de transcription de la démo HITL (D058). Swagger (thème sombre, servi en local) : http://localhost:8000/docs

  POST /transcribe  [Transcription]       audio -> texte, mots + confiance + couleur, score, alertes, « à revoir »
  POST /validate    [Relecture humaine]   enregistre la correction dans la base SQLite (avec le WER)
  GET  /history     [Relecture humaine]   dernières corrections de la base (lecture seule)
  GET  /health      [Santé]               modèle, T, nombre de corrections, précision des couleurs (validation)

Fonctionne sans Internet : Swagger UI et les polices sont dans demo/static/ (aucun CDN ; ReDoc désactivé).
Lancement sans Docker : uvicorn demo.api.app:app --port 8000 (depuis la racine du dépôt).
Variables : HITL_CONFIG (défaut configs/hitl.yaml), HITL_DB (défaut : storage.sqlite de la config).
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from sawti_asr.config import load_config
from sawti_asr.hitl import db
from sawti_asr.hitl.calibration import COLOR_TABLE
from sawti_asr.hitl.service import analyse, load_audio

STATE: dict = {}
STATIC = Path(__file__).resolve().parents[1] / "static"


def text_cfg() -> dict:
    return load_config("configs/data.yaml")["text"] if os.path.exists("configs/data.yaml") else {}


def color_precision() -> dict:
    """Précision des mots de chaque couleur mesurée sur la validation (D058), depuis le tableau versionné."""
    if not os.path.exists(COLOR_TABLE):
        return {}
    import csv

    with open(COLOR_TABLE, encoding="utf-8") as f:
        return {r["couleur"]: {"mots": int(r["mots"]), "precision": float(r["precision"])} for r in csv.DictReader(f)}


@asynccontextmanager
async def lifespan(app: FastAPI):
    from sawti_asr.hitl.transcriber import Transcriber

    hcfg = load_config(os.environ.get("HITL_CONFIG", "configs/hitl.yaml"))
    if hcfg["calibration"].get("temperature") is None:
        raise RuntimeError("T absente de la config : lancer scripts/hitl/calibrate_hitl.py d'abord")
    STATE.update(cfg=hcfg, tr=Transcriber(hcfg), text=text_cfg(), colors=color_precision(),
                 db=os.environ.get("HITL_DB", hcfg["storage"]["sqlite"]))
    yield
    STATE.clear()


# Les exemples ci-dessous sont de vraies réponses de la démo (audios cs et propre de scripts/hitl/hitl_e2e.py).
TAGS = [
    {"name": "Transcription", "description": "Transcrire un audio avec E4c (glouton, CPU) et la confiance calibrée de chaque mot."},
    {"name": "Relecture humaine", "description": "Enregistrer la correction d'un humain et relire la base d'erreurs."},
    {"name": "Santé", "description": "État du service : modèle chargé, température, base."},
]

app = FastAPI(
    title="Sawti-ASR · démo HITL", version="1.1", openapi_tags=TAGS, docs_url=None, redoc_url=None,
    description="Transcription de la Darija marocaine avec relecture humaine (D058).\n\n"
                "**Modèle** : E4c (Whisper-base + LoRA), décodage glouton sur CPU, confiance calibrée par température.\n\n"
                "**Décision** : une phrase est « à revoir » si son score (minimum des mots) est sous 0,50 ou s'il y a une "
                "alerte (boucle, longueur anormale, mot latin). Mots : vert ≥ 0,80, orange 0,50 à 0,80, rouge < 0,50.",
    lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


# ----- schémas (avec exemples pour Swagger) -----
class Word(BaseModel):
    word: str = Field(description="mot transcrit")
    confidence: float = Field(description="confiance calibrée : minimum des probabilités de ses jetons")
    color: str = Field(description="vert (≥ 0,80), orange (≥ 0,50) ou rouge")


class Alert(BaseModel):
    type: str = Field(description="boucle, longueur ou latin")
    detail: str


class Transcription(BaseModel):
    text: str
    words: list[Word]
    sentence_score: float = Field(description="minimum des confiances des mots")
    alerts: list[Alert]
    review: bool = Field(description="vrai : la phrase doit être relue par un humain")
    duration_s: float
    model_version: str
    temperature: float
    audio_sha256: str = Field(description="empreinte du signal (PCM 16 bits, 16 kHz)")
    seconds: float = Field(description="temps de calcul")

    model_config = {"json_schema_extra": {"examples": [{
        "text": "اعاودو ينوضولينا للروينة فهاد الويب فهاد social media الحاج مسترك بيها ولا لا",
        "words": [{"word": "اعاودو", "confidence": 0.3742, "color": "rouge"},
                  {"word": "الويب", "confidence": 0.8638, "color": "vert"},
                  {"word": "social", "confidence": 0.9232, "color": "vert"}],
        "sentence_score": 0.3742, "alerts": [{"type": "latin", "detail": "mots en lettres latines : social media"}],
        "review": True, "duration_s": 5.6, "model_version": "sawti-whisper-base-e4c v1", "temperature": 0.982,
        "audio_sha256": "35ccfa13a48bc294…", "seconds": 1.578}]}}


class Validation(BaseModel):
    audio_sha256: str
    model_text: str
    sentence_score: float
    alerts: list[dict] = []
    corrected_text: str = Field(description="texte corrigé par l'humain (sert de référence pour le WER)")

    model_config = {"json_schema_extra": {"examples": [{
        "audio_sha256": "02b7bd1f25cb1db6…", "model_text": "غادي يخصنا نحتفظو على الطاقة ديالنا على قبل طلعة والنزلة",
        "sentence_score": 0.496, "alerts": [],
        "corrected_text": "غادي خاصنا نحافضو على الطاقة ديالنا على قبل الطلعة والنزلة"}]}}


class Correction(BaseModel):
    id: int
    date: str
    model_version: str
    audio_sha256: str
    model_text: str
    score: float
    alerts: list[dict] | str
    corrected_text: str
    wer: float | None = Field(description="WER du texte du modèle face au texte corrigé ; vide si la correction est vide")

    model_config = {"json_schema_extra": {"examples": [{
        "id": 4, "date": "2026-12-16T21:23:02+00:00", "model_version": "sawti-whisper-base-e4c v1",
        "audio_sha256": "02b7bd1f25cb1db6…", "model_text": "غادي يخصنا نحتفظو على الطاقة ديالنا على قبل طلعة والنزلة",
        "score": 0.496, "alerts": [], "corrected_text": "غادي خاصنا نحافضو على الطاقة ديالنا على قبل الطلعة والنزلة",
        "wer": 0.3}]}}


class Health(BaseModel):
    ok: bool
    model: str
    temperature: float
    decodage: str
    corrections: int
    precision_couleurs: dict = Field(description="précision des mots par couleur, mesurée sur la validation (D058)")
    seuils: dict = Field(description="seuils de configs/hitl.yaml : vert, orange, envoi vers l'humain")

    model_config = {"json_schema_extra": {"examples": [{
        "ok": True, "model": "sawti-whisper-base-e4c v1", "temperature": 0.982, "decodage": "glouton",
        "corrections": 6, "precision_couleurs": {"vert": {"mots": 2674, "precision": 0.829095},
                                                 "orange": {"mots": 1828, "precision": 0.466083},
                                                 "rouge": {"mots": 1769, "precision": 0.18485}},
        "seuils": {"green": 0.8, "orange": 0.5, "review_below": 0.5}}]}}


# ----- Swagger UI local, thème sombre -----
@app.get("/docs", include_in_schema=False)
def docs() -> HTMLResponse:
    page = get_swagger_ui_html(
        openapi_url=app.openapi_url, title="Sawti-ASR · API", swagger_js_url="/static/swagger/swagger-ui-bundle.js",
        swagger_css_url="/static/swagger/swagger-ui.css", swagger_favicon_url="/static/favicon.svg",
        swagger_ui_parameters={"syntaxHighlight": {"theme": "monokai"}, "defaultModelsExpandDepth": 0,
                               "displayRequestDuration": True, "tryItOutEnabled": True})
    html = page.body.decode("utf-8").replace(
        "</head>", '<link rel="stylesheet" href="/static/swagger-dark.css"></head>', 1)
    return HTMLResponse(html)


# ----- routes -----
@app.get("/health", tags=["Santé"], response_model=Health, summary="État du service",
         description="Modèle chargé, température de calibration, nombre de corrections dans la base, et précision "
                     "des mots de chaque couleur mesurée sur la validation (légende de l'interface).")
def health():
    h = STATE["cfg"]
    return {"ok": True, "model": f"{h['model']['registry']} v{h['model']['version']}",
            "temperature": STATE["tr"].temperature, "decodage": "glouton", "corrections": db.count(STATE["db"]),
            "precision_couleurs": STATE["colors"], "seuils": h["confidence"]}


@app.post("/transcribe", tags=["Transcription"], response_model=Transcription, summary="Transcrire un audio",
          description="Reçoit un fichier audio (wav, flac, ogg ou mp3, 30 s au plus), le transcrit avec E4c en glouton "
                      "sur CPU et renvoie le texte, chaque mot avec sa confiance calibrée et sa couleur, le score de la "
                      "phrase, les alertes et la décision « à revoir ».",
          responses={400: {"description": "audio illisible, trop court ou trop long"}})
async def transcribe(audio: UploadFile = File(..., description="fichier audio (wav, flac, ogg, mp3)")):
    data = await audio.read()
    try:
        x = load_audio(data)
    except Exception as e:  # format illisible
        raise HTTPException(400, f"Audio illisible : {e}") from e
    if len(x) < 1600:
        raise HTTPException(400, "Audio trop court (moins de 0,1 s)")
    if len(x) > 30 * 16000:
        raise HTTPException(400, "Audio trop long : 30 s au plus (fenêtre de Whisper)")
    return analyse(x, STATE["tr"], STATE["cfg"])


@app.post("/validate", tags=["Relecture humaine"], response_model=Correction, summary="Enregistrer une correction",
          description="Enregistre dans la base SQLite la date, la version du modèle, l'empreinte de l'audio, le texte du "
                      "modèle, le score, les alertes, le texte corrigé et le WER entre les deux.")
def validate(v: Validation):
    h = STATE["cfg"]["model"]
    row = db.save(STATE["db"], f"{h['registry']} v{h['version']}", v.audio_sha256, v.model_text,
                  v.sentence_score, v.alerts, v.corrected_text, STATE["text"])
    return row


@app.get("/history", tags=["Relecture humaine"], response_model=list[Correction], summary="Dernières corrections",
         description="Les dernières lignes de la base d'erreurs, de la plus récente à la plus ancienne, en lecture seule.")
def history(limit: int = Query(20, ge=1, le=200, description="nombre de lignes")):
    return db.history(STATE["db"], limit)
