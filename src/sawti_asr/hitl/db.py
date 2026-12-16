"""Base d'erreurs SQLite de la démo HITL (D058) : une ligne à chaque « Valider »."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS corrections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    model_version TEXT NOT NULL,
    audio_sha256 TEXT NOT NULL,
    model_text TEXT NOT NULL,
    score REAL NOT NULL,
    alerts TEXT NOT NULL,
    corrected_text TEXT NOT NULL,
    wer REAL
)"""


def connect(path: str | Path) -> sqlite3.Connection:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path))
    con.execute(SCHEMA)
    return con


def correction_wer(model_text: str, corrected_text: str, text_cfg: dict | None = None) -> float | None:
    """WER du texte du modèle face au texte corrigé (référence), après la normalisation du projet.
    None si le texte corrigé est vide (pas de référence)."""
    import jiwer

    from sawti_asr.data.normalize import normalize_text

    tc = text_cfg or {}
    ref, hyp = normalize_text(corrected_text, **tc), normalize_text(model_text, **tc)
    if not ref:
        return None
    o = jiwer.process_words(ref, hyp or "<vide>")
    return (o.substitutions + o.deletions + o.insertions) / (o.substitutions + o.deletions + o.hits)


def save(path: str | Path, model_version: str, audio_sha256: str, model_text: str, score: float,
         alerts: list[dict], corrected_text: str, text_cfg: dict | None = None) -> dict:
    row = {"date": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model_version": model_version,
           "audio_sha256": audio_sha256, "model_text": model_text, "score": float(score),
           "alerts": json.dumps(alerts, ensure_ascii=False), "corrected_text": corrected_text,
           "wer": correction_wer(model_text, corrected_text, text_cfg)}
    con = connect(path)
    try:
        with con:  # commit
            cur = con.execute(f"INSERT INTO corrections ({', '.join(row)}) VALUES ({', '.join('?' * len(row))})",
                              list(row.values()))
        row["id"] = cur.lastrowid
    finally:
        con.close()
    return row


def count(path: str | Path) -> int:
    con = connect(path)
    try:
        return int(con.execute("SELECT COUNT(*) FROM corrections").fetchone()[0])
    finally:
        con.close()


def history(path: str | Path, limit: int = 20) -> list[dict]:
    """Les `limit` dernières corrections, de la plus récente à la plus ancienne (lecture seule)."""
    if not Path(path).exists():
        return []
    con = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute("SELECT id, date, model_version, audio_sha256, model_text, score, alerts, "
                           "corrected_text, wer FROM corrections ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
    except sqlite3.OperationalError:  # table pas encore créée
        return []
    finally:
        con.close()
    return [{**dict(r), "alerts": json.loads(r["alerts"])} for r in rows]
