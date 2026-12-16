"""Démo HITL (D058) de bout en bout, dans le même processus (API FastAPI + vrai modèle E4c sur CPU),
sur 3 audios de validation (propre, bruité, code-switching).

Ignoré si le modèle (models/e4c-v1) ou les audios (demo_data/e2e, `python scripts/hitl_e2e.py export`)
sont absents : aucun audio dans Git. Durée : environ 1 min sur le PC (chargement du modèle compris).
"""
import json
from pathlib import Path

import pytest

E2E = Path("demo_data/e2e")
pytestmark = pytest.mark.skipif(
    not (Path("models/e4c-v1/model/model.safetensors").exists() and (E2E / "references.json").exists()),
    reason="modèle ou audios de bout en bout absents (scripts/fetch_e4c.py, scripts/hitl_e2e.py export)")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import os
    import sys

    from fastapi.testclient import TestClient

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # paquet demo/ à la racine du dépôt
    os.environ["HITL_DB"] = str(tmp_path_factory.mktemp("db") / "hitl.sqlite")
    from demo.api.app import app

    with TestClient(app) as c:
        yield c
    os.environ.pop("HITL_DB", None)


@pytest.mark.parametrize("name", ["propre", "bruite", "cs"])
def test_transcrire_puis_valider(client, name):
    ref = json.loads((E2E / "references.json").read_text(encoding="utf-8"))[name]["reference"]
    with open(E2E / f"{name}.wav", "rb") as f:
        r = client.post("/transcribe", files={"audio": (f"{name}.wav", f, "audio/wav")})
    assert r.status_code == 200
    res = r.json()
    assert res["text"] and res["words"]
    assert {"word", "confidence", "color"} <= set(res["words"][0])
    assert all(0 <= w["confidence"] <= 1 and w["color"] in ("vert", "orange", "rouge") for w in res["words"])
    assert res["sentence_score"] == min(w["confidence"] for w in res["words"])
    assert res["review"] == (res["sentence_score"] < 0.50 or bool(res["alerts"]))
    from sawti_asr.config import load_config

    assert res["temperature"] == pytest.approx(load_config("configs/hitl.yaml")["calibration"]["temperature"])
    n0 = client.get("/health").json()["corrections"]
    v = client.post("/validate", json={"audio_sha256": res["audio_sha256"], "model_text": res["text"],
                                       "sentence_score": res["sentence_score"], "alerts": res["alerts"],
                                       "corrected_text": ref})
    assert v.status_code == 200 and v.json()["wer"] is not None
    assert client.get("/health").json()["corrections"] == n0 + 1


def test_audio_illisible_refuse(client):
    r = client.post("/transcribe", files={"audio": ("x.wav", b"pas un audio", "audio/wav")})
    assert r.status_code == 400
