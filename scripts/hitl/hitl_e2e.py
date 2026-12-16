"""Test de bout en bout de la démo HITL (D058) sur 3 audios de VALIDATION (propre, bruité, code-switching).

  python scripts/hitl/hitl_e2e.py export     # écrit demo_data/e2e/*.wav (hors Git)
  python scripts/hitl/hitl_e2e.py local      # démo sans Docker sur une base TEMPORAIRE, puis arrêt
  python scripts/hitl/hitl_e2e.py docker     # démo Docker sur une base TEMPORAIRE (dans le conteneur), puis down

« local » et « docker » démarrent eux-mêmes l'API et l'interface avec HITL_DB sur une base temporaire,
lancent le test, arrêtent tout et suppriment la base : la vraie base de la démo (demo_data/hitl.sqlite)
n'est jamais touchée. Les ports 8000 et 7860 doivent être libres (démo arrêtée).
« run --api URL [--ui URL] » teste une démo déjà lancée : il ÉCRIT dans la base de cette démo.

Le test envoie chaque audio à l'API (/transcribe), valide avec la référence comme correction
(/validate), vérifie que la base SQLite a une ligne de plus par audio, puis passe un audio par
l'interface Gradio (gradio_client) pour vérifier la chaîne interface -> API. Même script avec ou sans Docker.
Choix des audios (déterministe) : premier extrait de 3 à 8 s ; bruité : jeu à 10 dB, extrait identique
au jeu figé (empreinte du manifeste) ; code-switching : référence avec lettres arabes ET latines.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

OUT = Path("demo_data/e2e")


def export() -> dict:
    import numpy as np
    import pandas as pd
    import soundfile as sf
    from datasets import load_from_disk

    from sawti_asr.config import load_config
    from sawti_asr.data.normalize import has_arabic, has_latin
    from sawti_asr.evaluate.manifests import sha256_audio

    h = load_config("configs/hitl.yaml")
    val = load_from_disk(h["data"]["validation"])
    noisy = load_from_disk(h["data"]["validation_noisy"])["snr_10"]
    man = pd.read_csv("eval/manifests/validation_noisy_snr_10.tsv", sep="\t")
    dur = [len(a["array"]) / a["sampling_rate"] for a in val["audio"]] if "duration" not in val.column_names \
        else list(val["duration"])
    texts = val["text"]
    pick = {
        "propre": next(i for i, (t, d) in enumerate(zip(texts, dur)) if 3 <= d <= 8 and not has_latin(t)),
        "cs": next(i for i, (t, d) in enumerate(zip(texts, dur)) if 3 <= d <= 10 and has_latin(t) and has_arabic(t)),
    }
    for i in range(len(noisy)):
        ex = noisy[i]
        d = len(ex["audio"]["array"]) / 16000
        if 3 <= d <= 8 and not has_latin(ex["text"]) and sha256_audio(ex["audio"])[0] == man.sha256_audio[i]:
            pick["bruite"] = i
            break
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {}
    for name, i in pick.items():
        ex = (noisy if name == "bruite" else val)[i]
        x = np.asarray(ex["audio"]["array"], dtype=np.float32)
        sf.write(OUT / f"{name}.wav", x, 16000, subtype="PCM_16")
        meta[name] = {"jeu": "validation_noisy_snr_10" if name == "bruite" else "validation", "indice": int(i),
                      "duree_s": round(len(x) / 16000, 2), "reference": ex["text"]}
    (OUT / "references.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return meta


def run(api: str, ui: str | None) -> list[dict]:
    import requests

    meta = json.loads((OUT / "references.json").read_text(encoding="utf-8"))
    n0 = requests.get(f"{api}/health", timeout=30).json()["corrections"]
    rows = []
    for name, m in meta.items():
        t0 = time.perf_counter()
        with open(OUT / f"{name}.wav", "rb") as f:
            r = requests.post(f"{api}/transcribe", files={"audio": (f"{name}.wav", f)}, timeout=300)
        r.raise_for_status()
        res = r.json()
        rtt = time.perf_counter() - t0
        v = requests.post(f"{api}/validate", timeout=60, json={
            "audio_sha256": res["audio_sha256"], "model_text": res["text"], "sentence_score": res["sentence_score"],
            "alerts": res["alerts"], "corrected_text": m["reference"]})
        v.raise_for_status()
        rows.append({"audio": name, "duree_s": m["duree_s"], "reponse_s": round(rtt, 2), "calcul_s": res["seconds"],
                     "score": res["sentence_score"], "a_revoir": res["review"],
                     "alertes": [a["type"] for a in res["alerts"]], "wer_correction": v.json()["wer"],
                     "couleurs": [w["color"] for w in res["words"]], "texte": res["text"], "reference": m["reference"]})
    n1 = requests.get(f"{api}/health", timeout=30).json()["corrections"]
    assert n1 == n0 + len(meta), f"base SQLite : {n0} -> {n1} lignes, attendu +{len(meta)}"
    for r in rows:
        print(json.dumps(r, ensure_ascii=False))
    print(f"base SQLite : {n0} -> {n1} lignes")
    if ui:
        from gradio_client import Client, handle_file

        t0 = time.perf_counter()
        out = Client(ui, verbose=False).predict(handle_file(str(OUT / "propre.wav")), api_name="/transcrire")
        assert "Score de la phrase" in out[0] and out[1], "réponse de l'interface inattendue"
        print(f"interface Gradio -> API : OK ({time.perf_counter() - t0:.1f} s), texte : {out[1]}")
    return rows


API, UI = "http://127.0.0.1:8000", "http://127.0.0.1:7860"


def _ports_free() -> None:
    import socket

    for port in (8000, 7860):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                raise SystemExit(f"port {port} occupé : arrêter la démo avant le test (base temporaire)")


def _wait(url: str, seconds: int = 300) -> None:
    import requests

    t0 = time.time()
    while time.time() - t0 < seconds:
        try:
            if requests.get(url, timeout=3).status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(2)
    raise SystemExit(f"{url} ne répond pas après {seconds} s")


def run_local() -> list[dict]:
    """API et interface en sous-processus, HITL_DB sur une base temporaire supprimée à la fin."""
    import os
    import subprocess
    import sys
    import tempfile

    _ports_free()
    with tempfile.TemporaryDirectory(prefix="hitl_e2e_") as tmp:
        env = {**os.environ, "HITL_DB": str(Path(tmp) / "hitl.sqlite"), "PYTHONUTF8": "1",
               "GRADIO_ANALYTICS_ENABLED": "False", "HITL_API": API,
               "PYTHONPATH": os.pathsep.join(filter(None, ["src", os.environ.get("PYTHONPATH")]))}
        log = open(Path(tmp) / "serveurs.log", "w")
        procs = [subprocess.Popen([sys.executable, "-m", "uvicorn", "demo.api.app:app", "--port", "8000"],
                                  env=env, stdout=log, stderr=log),
                 subprocess.Popen([sys.executable, "demo/ui/app.py"], env=env, stdout=log, stderr=log)]
        try:
            _wait(f"{API}/health")
            _wait(UI)
            rows = run(API, UI)
        finally:
            for p in procs:
                p.terminate()
            for p in procs:
                p.wait(timeout=60)
            log.close()
    print("base temporaire supprimée ; demo_data/hitl.sqlite non touchée")
    return rows


def run_docker() -> list[dict]:
    """docker compose avec HITL_E2E_DB : la base est dans /tmp du conteneur, supprimée par « down »."""
    import os
    import subprocess

    _ports_free()
    env = {**os.environ, "HITL_E2E_DB": "/tmp/hitl_e2e.sqlite"}
    subprocess.run(["docker", "compose", "up", "-d", "--build", "--wait"], env=env, check=True)
    try:
        _wait(UI)
        rows = run(API, UI)
    finally:
        subprocess.run(["docker", "compose", "down"], env=env, check=True)
    print("conteneurs supprimés avec leur base temporaire ; demo_data/hitl.sqlite non touchée")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["export", "local", "docker", "run"])
    ap.add_argument("--api", default=API, help="seulement pour « run » (démo déjà lancée, base réelle)")
    ap.add_argument("--ui")
    a = ap.parse_args()
    {"export": export, "local": run_local, "docker": run_docker}.get(a.action, lambda: run(a.api.rstrip("/"), a.ui))()


if __name__ == "__main__":
    main()
