"""Analyse d'un audio pour la démo HITL (D058) : texte, mots et confiance, score, alertes, décision.
Partagé par l'API (demo/api/app.py) et les tests ; même code avec ou sans Docker."""
from __future__ import annotations

import io
import time

import numpy as np

from .alerts import detect_alerts
from .confidence import color, needs_review, sentence_score

SR = 16000


def load_audio(data: bytes) -> np.ndarray:
    """Octets d'un fichier audio (wav, flac, ogg, mp3) -> signal mono float32 à 16 kHz."""
    import soundfile as sf
    import soxr

    x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        x = soxr.resample(x, sr, SR)
    return np.ascontiguousarray(x, dtype=np.float32)


def audio_sha256(x: np.ndarray) -> str:
    """Empreinte du signal (même calcul que les manifestes : PCM 16 bits, D041)."""
    from sawti_asr.evaluate.manifests import sha256_audio

    return sha256_audio({"array": x, "sampling_rate": SR})[0]


def analyse(x: np.ndarray, tr, hcfg: dict) -> dict:
    """x : signal mono à 16 kHz ; tr : Transcriber."""
    t0 = time.perf_counter()
    duration = len(x) / SR
    g = tr.greedy(tr.features([x]))[0]
    probs = tr.probs_for(g["logits"], g["ids"])
    words = tr.words(g["ids"], probs)
    ccfg = hcfg["confidence"]
    for w in words:
        w["confidence"] = round(w["confidence"], 4)
        w["color"] = color(w["confidence"], ccfg)
    score = sentence_score(words)
    alerts = detect_alerts([w["word"] for w in words], duration, hcfg["alerts"], g["hit_cap"])
    m = hcfg["model"]
    return {"text": tr.tok.decode(g["ids"], skip_special_tokens=True).strip(), "words": words,
            "sentence_score": round(score, 4), "alerts": alerts,
            "review": needs_review(score, alerts, ccfg), "duration_s": round(duration, 3),
            "model_version": f"{m['registry']} v{m['version']}", "temperature": tr.temperature,
            "audio_sha256": audio_sha256(x), "seconds": round(time.perf_counter() - t0, 3)}
