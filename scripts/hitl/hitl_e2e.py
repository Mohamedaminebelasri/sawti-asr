"""Test de bout en bout de la démo HITL (D058) sur 3 audios de VALIDATION (propre, bruité, code-switching).

  python scripts/hitl/hitl_e2e.py export                                  # écrit demo_data/e2e/*.wav (hors Git)
  python scripts/hitl/hitl_e2e.py run --api http://localhost:8000 --ui http://localhost:7860

« run » envoie chaque audio à l'API (/transcribe), valide avec la référence comme correction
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["export", "run"])
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--ui")
    a = ap.parse_args()
    export() if a.action == "export" else run(a.api.rstrip("/"), a.ui)


if __name__ == "__main__":
    main()
