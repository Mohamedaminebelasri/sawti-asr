"""API de transcription de la démo HITL (D058). Swagger : http://localhost:8000/docs

  POST /transcribe  (fichier audio)  -> texte, mots + confiance + couleur, score, alertes, « à revoir »
  POST /validate    (JSON)           -> enregistre la correction dans la base SQLite (avec le WER)
  GET  /health                       -> modèle, T, nombre de corrections

Lancement sans Docker : uvicorn demo.api.app:app --port 8000 (depuis la racine du dépôt).
Variables : HITL_CONFIG (défaut configs/hitl.yaml), HITL_DB (défaut : storage.sqlite de la config).
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from sawti_asr.config import load_config
from sawti_asr.hitl import db
from sawti_asr.hitl.service import analyse, load_audio

STATE: dict = {}


def text_cfg() -> dict:
    return load_config("configs/data.yaml")["text"] if os.path.exists("configs/data.yaml") else {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    from sawti_asr.hitl.transcriber import Transcriber

    hcfg = load_config(os.environ.get("HITL_CONFIG", "configs/hitl.yaml"))
    if hcfg["calibration"].get("temperature") is None:
        raise RuntimeError("T absente de la config : lancer scripts/calibrate_hitl.py d'abord")
    STATE.update(cfg=hcfg, tr=Transcriber(hcfg), text=text_cfg(),
                 db=os.environ.get("HITL_DB", hcfg["storage"]["sqlite"]))
    yield
    STATE.clear()


app = FastAPI(title="Sawti-ASR : démo HITL", version="1.0",
              description="E4c (Whisper-base + LoRA), décodage glouton sur CPU, confiance calibrée par température "
                          "(D058). Les mots sous le seuil ou les alertes envoient la phrase vers l'humain.",
              lifespan=lifespan)


class Validation(BaseModel):
    audio_sha256: str
    model_text: str
    sentence_score: float
    alerts: list[dict] = []
    corrected_text: str


@app.get("/health")
def health():
    h = STATE["cfg"]
    return {"ok": True, "model": f"{h['model']['registry']} v{h['model']['version']}",
            "temperature": STATE["tr"].temperature, "decodage": "glouton", "corrections": db.count(STATE["db"])}


@app.post("/transcribe")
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


@app.post("/validate")
def validate(v: Validation):
    h = STATE["cfg"]["model"]
    row = db.save(STATE["db"], f"{h['registry']} v{h['version']}", v.audio_sha256, v.model_text,
                  v.sentence_score, v.alerts, v.corrected_text, STATE["text"])
    return row
