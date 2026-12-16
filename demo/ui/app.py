"""Interface Gradio de la démo HITL (D058) : audio importé ou micro, mots colorés selon la confiance,
zone de correction, bouton Valider. Elle appelle l'API (demo/api/app.py) ; elle ne charge pas le modèle.

Lancement sans Docker : python demo/ui/app.py   (http://localhost:7860)
Variable : HITL_API (défaut http://localhost:8000).
"""
from __future__ import annotations

import html
import os

import gradio as gr
import requests

API = os.environ.get("HITL_API", "http://localhost:8000").rstrip("/")
COLORS = {"vert": "#c8f2cf", "orange": "#ffe2b3", "rouge": "#ffc4c4"}
LEGEND = ("<div style='margin-top:6px;font-size:0.85em'>vert : confiance ≥ 0,80 · orange : 0,50 à 0,80 · "
          "rouge : &lt; 0,50 (confiance calibrée, minimum des jetons du mot)</div>")


def render(res: dict) -> str:
    """Mots colorés (texte de droite à gauche), score, décision et alertes."""
    words = "".join(
        f"<span title='confiance {w['confidence']:.2f}' style='background:{COLORS[w['color']]};"
        f"padding:2px 5px;margin:2px;border-radius:4px;display:inline-block'>{html.escape(w['word'])}</span>"
        for w in res["words"]) or "<i>(aucun mot)</i>"
    decision = ("<b style='color:#b00020'>À REVOIR</b>" if res["review"]
                else "<b style='color:#1b7f3b'>validable sans relecture</b>")
    alerts = "".join(f"<li>{html.escape(a['type'])} : {html.escape(a['detail'])}</li>" for a in res["alerts"])
    return (f"<div dir='rtl' style='font-size:1.4em;line-height:2'>{words}</div>{LEGEND}"
            f"<p>Score de la phrase : <b>{res['sentence_score']:.2f}</b> (seuil 0,50) — {decision}</p>"
            + (f"<p>Alertes :</p><ul>{alerts}</ul>" if alerts else "<p>Aucune alerte.</p>")
            + f"<p style='font-size:0.8em;color:#666'>{html.escape(res['model_version'])}, glouton, CPU, "
              f"T = {res['temperature']:.3f}, {res['duration_s']:.1f} s d'audio, réponse {res['seconds']:.1f} s</p>")


def transcribe(path):
    if not path:
        return "<p>Ajoute un audio.</p>", "", None, ""
    with open(path, "rb") as f:
        r = requests.post(f"{API}/transcribe", files={"audio": (os.path.basename(path), f)}, timeout=300)
    if r.status_code != 200:
        return f"<p style='color:#b00020'>Erreur de l'API : {html.escape(r.text)}</p>", "", None, ""
    res = r.json()
    return render(res), res["text"], res, ""


def validate(res, corrected):
    if not res:
        return "Transcris d'abord un audio."
    r = requests.post(f"{API}/validate", timeout=60, json={
        "audio_sha256": res["audio_sha256"], "model_text": res["text"], "sentence_score": res["sentence_score"],
        "alerts": res["alerts"], "corrected_text": corrected or ""})
    if r.status_code != 200:
        return f"Erreur de l'API : {r.text}"
    row = r.json()
    wer = "non calculé (texte corrigé vide)" if row["wer"] is None else f"{row['wer']:.2f}"
    return f"Enregistré (ligne {row['id']}) : WER entre le texte du modèle et le texte corrigé = {wer}."


with gr.Blocks(title="Sawti-ASR : démo HITL") as demo:
    gr.Markdown("## Sawti-ASR — transcription de la Darija avec relecture humaine\n"
                "E4c (Whisper-base + LoRA), décodage glouton sur CPU. Les mots peu sûrs sont colorés ; "
                "corrige le texte puis clique sur **Valider** : la correction va dans la base d'erreurs.")
    state = gr.State(None)
    with gr.Row():
        with gr.Column():
            audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Audio (≤ 30 s)")
            go = gr.Button("Transcrire", variant="primary")
        with gr.Column():
            out = gr.HTML()
    corrected = gr.Textbox(label="Correction (texte de référence)", lines=3, rtl=True)
    ok = gr.Button("Valider")
    status = gr.Markdown()
    go.click(transcribe, audio, [out, corrected, state, status], api_name="transcrire")
    ok.click(validate, [state, corrected], status, api_name="valider")


if __name__ == "__main__":
    demo.launch(server_name=os.environ.get("HITL_UI_HOST", "127.0.0.1"),
                server_port=int(os.environ.get("HITL_UI_PORT", "7860")))
