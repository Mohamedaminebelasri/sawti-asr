"""Interface Gradio de la démo HITL (D058) : thème sombre, indicateur d'étapes (① Audio → ② Résultat → ③ Correction),
colonne gauche = audio, exemples et bouton Transcrire ; colonne droite = légende compacte, mots en pastilles colorées,
jauge du score, décision, alertes, puis correction et bouton Valider (vert). Après Valider : confirmation avec le WER
et mots changés par l'humain mis en évidence (comparaison mot à mot, ui_helpers.word_diff). Onglet Historique
(20 dernières corrections). Mise en page sur toute la largeur (max. 1680 px, centrée) : lisible de 1366 à 1920 px.

Elle appelle l'API (demo/api/app.py) pour tout : transcription, validation, historique, seuils et légende ;
elle ne lit ni le modèle ni la base SQLite. Fonctionne sans Internet : polices intégrées en base64 (demo/static/fonts).

Lancement sans Docker : python demo/ui/app.py   (http://localhost:7860)
Variables : HITL_API (défaut http://localhost:8000) ; HITL_EXAMPLES, dossier des 3 audios d'exemple, hors Git
(défaut demo_data/e2e, rempli par scripts/hitl/hitl_e2e.py export) : fichiers absents = boutons cachés.
"""
from __future__ import annotations

import base64
import html
import os
from pathlib import Path

import gradio as gr
import requests

from ui_helpers import find_examples, word_diff

API = os.environ.get("HITL_API", "http://localhost:8000").rstrip("/")
HERE = Path(__file__).resolve().parent
FONTS = next((p for p in (HERE / "static" / "fonts", HERE.parent / "static" / "fonts") if p.exists()), None)
IN_DOCKER = Path("/.dockerenv").exists()
EXAMPLES = find_examples(os.environ.get("HITL_EXAMPLES", "demo_data/e2e"))
COLORS = {"vert": ("#22c55e", "rgba(34,197,94,.16)"), "orange": ("#f59e0b", "rgba(245,158,11,.16)"),
          "rouge": ("#ef4444", "rgba(239,68,68,.16)")}


def font_faces() -> str:
    """@font-face en base64 : aucune requête réseau pour les polices."""
    if FONTS is None:
        return ""
    out = []
    for fam, file, weight in (("Inter", "inter-latin-wght-normal.woff2", "100 900"),
                              ("IBM Plex Sans Arabic", "ibm-plex-sans-arabic-arabic-400-normal.woff2", "400"),
                              ("IBM Plex Sans Arabic", "ibm-plex-sans-arabic-arabic-600-normal.woff2", "600")):
        data = base64.b64encode((FONTS / file).read_bytes()).decode("ascii")
        out.append(f'@font-face{{font-family:"{fam}";font-weight:{weight};font-style:normal;font-display:swap;'
                   f'src:url(data:font/woff2;base64,{data}) format("woff2");}}')
    return "\n".join(out)


CSS = font_faces() + """
body, gradio-app, .gradio-container { background:
  radial-gradient(1100px 560px at 8% -12%, rgba(139,92,246,.20), transparent 60%),
  radial-gradient(900px 520px at 100% 0%, rgba(59,130,246,.16), transparent 60%), #0b0d17 !important; }
.gradio-container { max-width: 1680px !important; width: 100% !important; margin: 0 auto !important;
  padding-left: clamp(12px, 2.2vw, 40px) !important; padding-right: clamp(12px, 2.2vw, 40px) !important; font-family: "Inter","IBM Plex Sans Arabic",system-ui,sans-serif !important; }
footer { display:none !important; }
.sx-card { background: rgba(255,255,255,.045) !important; border:1px solid rgba(255,255,255,.09) !important; border-radius:18px !important;
  backdrop-filter: blur(12px); box-shadow: 0 10px 40px rgba(0,0,0,.30); padding: 14px !important; }
.sx-head { display:flex; align-items:center; justify-content:space-between; gap:16px; flex-wrap:wrap;
  padding:16px 22px; border-radius:18px; background:rgba(255,255,255,.045); border:1px solid rgba(255,255,255,.09); backdrop-filter:blur(12px); }
.sx-title { font-size:1.55rem; font-weight:800; letter-spacing:-.02em; background:linear-gradient(90deg,#a78bfa,#60a5fa);
  -webkit-background-clip:text; background-clip:text; -webkit-text-fill-color:transparent; margin:0; }
.sx-sub { color:#9aa0b8; font-size:.9rem; margin-top:2px; }
.sx-badges { display:flex; gap:8px; flex-wrap:wrap; }
.sx-badge { padding:5px 12px; border-radius:999px; font-size:.78rem; font-weight:600; color:#fff;
  background:rgba(255,255,255,.07); border:1px solid rgba(255,255,255,.09); }
.sx-badge.grad { background:linear-gradient(90deg,#a78bfa,#60a5fa); border:none; }
.sx-ar { direction:rtl; text-align:right; font-family:"IBM Plex Sans Arabic","Inter",sans-serif; }
.sx-words { display:flex; flex-wrap:wrap; gap:8px; line-height:1.9; font-size:1.45rem; padding:6px 2px 10px; }
.sx-pill { padding:2px 12px; border-radius:12px; border:1px solid; cursor:help; font-weight:600; }
.sx-row { display:flex; align-items:center; gap:14px; flex-wrap:wrap; margin-top:10px; }
.sx-decision { padding:10px 20px; border-radius:14px; font-size:1.15rem; font-weight:800; color:#fff; }
.sx-decision.ok { background:linear-gradient(90deg,#16a34a,#22c55e); }
.sx-decision.rev { background:linear-gradient(90deg,#dc2626,#f97316); }
.sx-gauge { flex:1; min-width:220px; }
.sx-gauge .bar { position:relative; height:12px; border-radius:999px; background:rgba(255,255,255,.08); overflow:hidden; }
.sx-gauge .fill { height:100%; border-radius:999px; }
.sx-gauge .mark { position:absolute; top:-3px; width:2px; height:18px; background:#fff; opacity:.7; }
.sx-gauge .lbl { display:flex; justify-content:space-between; color:#9aa0b8; font-size:.8rem; margin-top:4px; }
.sx-alert { display:inline-block; padding:4px 12px; border-radius:999px; font-size:.82rem; font-weight:600; margin:4px 6px 0 0;
  background:rgba(245,158,11,.14); color:#fbbf24; border:1px solid rgba(245,158,11,.35); }
.sx-alert.none { background:rgba(34,197,94,.12); color:#4ade80; border-color:rgba(34,197,94,.35); }
.sx-legend { display:flex; align-items:center; gap:8px; flex-wrap:nowrap; overflow-x:auto; white-space:nowrap;
  color:#9aa0b8; font-size:.78rem; padding:2px 0; }
.sx-legend .lg { display:inline-flex; align-items:center; gap:6px; padding:3px 10px; border-radius:999px;
  background:rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.08); }
.sx-legend .lg b { color:#e6e8f2; font-weight:600; }
.sx-legend .src { margin-inline-start:auto; opacity:.8; }
@media (max-width: 1500px) { .sx-legend .src { display:none; } .sx-steps { margin-top:6px; } }
.sx-steps { display:flex; align-items:center; justify-content:center; gap:10px; flex-wrap:wrap; margin:12px 0 2px; }
.sx-step { display:inline-flex; align-items:center; gap:8px; padding:7px 16px; border-radius:999px; font-weight:600;
  font-size:.92rem; color:#9aa0b8; background:rgba(255,255,255,.04); border:1px solid rgba(255,255,255,.08); }
.sx-step .n { display:inline-grid; place-items:center; width:22px; height:22px; border-radius:50%; font-size:.78rem;
  background:rgba(255,255,255,.08); color:#e6e8f2; }
.sx-step.on { color:#fff; background:linear-gradient(90deg,rgba(167,139,250,.30),rgba(96,165,250,.30));
  border-color:rgba(167,139,250,.65); box-shadow:0 0 0 3px rgba(139,92,246,.15); }
.sx-step.on .n { background:linear-gradient(90deg,#a78bfa,#60a5fa); }
.sx-step.done { color:#4ade80; border-color:rgba(34,197,94,.35); }
.sx-step.done .n { background:#16a34a; }
.sx-arrow { color:#5b6180; }
.sx-section { color:#9aa0b8; font-size:.78rem; font-weight:600; text-transform:uppercase; letter-spacing:.06em; margin:2px 0 6px; }
.sx-pill.chg { text-decoration:line-through; text-decoration-thickness:2px; opacity:.75; outline:2px dashed #e6e8f2; outline-offset:1px; }
.sx-fix { margin-top:12px; padding:10px 12px; border-radius:14px; background:rgba(34,197,94,.06); border:1px solid rgba(34,197,94,.22); }
.sx-fix .sx-words { font-size:1.25rem; padding:4px 2px; }
.sx-fix .w { padding:1px 6px; border-radius:8px; }
.sx-fix .w.chg { background:rgba(34,197,94,.22); color:#bbf7d0; box-shadow:inset 0 -2px 0 #22c55e; font-weight:600; }
.sx-ok-msg { display:flex; align-items:center; gap:10px; padding:10px 16px; border-radius:14px; font-weight:700; font-size:1.02rem;
  color:#dcfce7; background:linear-gradient(90deg,rgba(22,163,74,.35),rgba(34,197,94,.18)); border:1px solid rgba(34,197,94,.55); }
.sx-err-msg { padding:10px 16px; border-radius:14px; color:#fecaca; background:rgba(239,68,68,.14); border:1px solid rgba(239,68,68,.45); }
.sx-hint-msg { padding:8px 14px; border-radius:14px; color:#9aa0b8; background:rgba(255,255,255,.04); border:1px solid rgba(255,255,255,.08); }
.sx-dot { display:inline-block; width:10px; height:10px; border-radius:50%; margin-inline-end:6px; vertical-align:middle; }
.sx-meta { color:#9aa0b8; font-size:.78rem; margin-top:10px; }
.sx-empty { color:#9aa0b8; padding:40px 10px; text-align:center; }
.sx-table { width:100%; border-collapse:collapse; font-size:.86rem; table-layout:fixed; }
.sx-table td { overflow-wrap:anywhere; }
.sx-table td .clip { max-height:5.6em; overflow-y:auto; }
.sx-table td.nowrap { white-space:nowrap; font-variant-numeric:tabular-nums; }
.sx-table th { text-align:left; color:#9aa0b8; font-weight:600; padding:8px; border-bottom:1px solid rgba(255,255,255,.09); }
.sx-table td { padding:8px; border-bottom:1px solid rgba(255,255,255,.05); vertical-align:top; color:#e6e8f2; }
.sx-table, .sx-table th, .sx-table td { border-left:none !important; border-right:none !important; border-top:none !important; }
.sx-table th { border-bottom:1px solid rgba(255,255,255,.14) !important; background:rgba(255,255,255,.03); }
.sx-table td { border-bottom:1px solid rgba(255,255,255,.06) !important; }
.sx-table tbody tr:hover td { background:rgba(139,92,246,.06); }
.sx-table td.ar { direction:rtl; text-align:right; font-family:"IBM Plex Sans Arabic","Inter",sans-serif; font-size:.98rem; }
#sx-go { background:linear-gradient(90deg,#a78bfa,#60a5fa) !important; border:none !important; color:#fff !important; font-weight:700; }
#sx-ok { background:linear-gradient(90deg,#16a34a,#22c55e) !important; border:none !important; color:#fff !important; font-weight:700; }
.sx-ex button { font-size:.85rem !important; white-space:nowrap !important; padding-left:8px !important; padding-right:8px !important; }
textarea { font-family:"IBM Plex Sans Arabic","Inter",sans-serif !important; font-size:1.1rem !important; }
"""

THEME = gr.themes.Base(primary_hue="violet", secondary_hue="blue", neutral_hue="slate", radius_size="lg",
                       font=["Inter", "IBM Plex Sans Arabic", "system-ui", "sans-serif"],
                       font_mono=["ui-monospace", "Consolas", "monospace"]).set(
    body_background_fill="#0b0d17", body_background_fill_dark="#0b0d17",
    body_text_color="#e6e8f2", body_text_color_dark="#e6e8f2",
    body_text_color_subdued="#9aa0b8", body_text_color_subdued_dark="#9aa0b8",
    block_background_fill="rgba(255,255,255,0.045)", block_background_fill_dark="rgba(255,255,255,0.045)",
    block_border_color="rgba(255,255,255,0.09)", block_border_color_dark="rgba(255,255,255,0.09)",
    block_label_text_color="#9aa0b8", block_label_text_color_dark="#9aa0b8",
    block_title_text_color="#e6e8f2", block_title_text_color_dark="#e6e8f2",
    input_background_fill="#11142a", input_background_fill_dark="#11142a",
    input_border_color="rgba(255,255,255,0.12)", input_border_color_dark="rgba(255,255,255,0.12)",
    background_fill_primary="#0f1222", background_fill_primary_dark="#0f1222",
    background_fill_secondary="#11142a", background_fill_secondary_dark="#11142a",
    border_color_primary="rgba(255,255,255,0.09)", border_color_primary_dark="rgba(255,255,255,0.09)",
    button_secondary_background_fill="rgba(255,255,255,0.06)", button_secondary_background_fill_dark="rgba(255,255,255,0.06)",
    button_secondary_text_color="#e6e8f2", button_secondary_text_color_dark="#e6e8f2",
    color_accent_soft="rgba(139,92,246,0.18)", color_accent_soft_dark="rgba(139,92,246,0.18)",
)
# Force le mode sombre de Gradio, quel que soit le réglage du navigateur.
HEAD = "<script>document.documentElement.classList.add('dark');document.addEventListener('DOMContentLoaded',()=>document.body.classList.add('dark'));</script>"


def fr(x: float, d: int = 2) -> str:
    return f"{x:.{d}f}".replace(".", ",")


def api_info() -> dict:
    try:
        return requests.get(f"{API}/health", timeout=10).json()
    except Exception:  # API pas encore prête : légende sans précision
        return {}


def legend(info: dict) -> str:
    """Une seule ligne : 3 pastilles (couleur, seuil, précision mesurée), lues depuis GET /health."""
    s = info.get("seuils") or {"green": 0.8, "orange": 0.5}
    p = info.get("precision_couleurs") or {}
    g, o = fr(s["green"]), fr(s["orange"])

    def item(c, seuil):
        prec = f" · <b>{p[c]['precision'] * 100:.1f} %</b>".replace(".", ",") if c in p else ""
        return (f"<span class='lg' title='précision des mots {c}s mesurée sur la validation (D058)'>"
                f"<span class='sx-dot' style='background:{COLORS[c][0]};margin:0'></span>{c} {seuil}{prec}</span>")

    return ("<div class='sx-legend'>" + item("vert", f"≥ {g}") + item("orange", f"{o}–{g}") + item("rouge", f"&lt; {o}")
            + "<span class='src'>précision mesurée sur la validation</span></div>")


def steps(current: int) -> str:
    """Indicateur ① Audio → ② Résultat → ③ Correction ; current = 4 : tout est fait."""
    names = ("Audio", "Résultat", "Correction")
    parts = []
    for i, name in enumerate(names, 1):
        cls = "on" if i == current else "done" if i < current else ""
        mark = "✓" if i < current else "①②③"[i - 1]
        parts.append(f"<span class='sx-step {cls}'><span class='n'>{mark}</span>{name}</span>")
    return "<div class='sx-steps'>" + "<span class='sx-arrow'>→</span>".join(parts) + "</div>"


def header() -> str:
    mode = "Docker" if IN_DOCKER else "Python local"
    return ("<div class='sx-head'><div><div class='sx-title'>Sawti-ASR</div>"
            "<div class='sx-sub'>Transcription de la Darija marocaine avec relecture humaine</div></div>"
            "<div class='sx-badges'><span class='sx-badge grad'>Modèle E4c · Whisper-base + LoRA</span>"
            "<span class='sx-badge'>Glouton</span><span class='sx-badge'>CPU</span>"
            f"<span class='sx-badge'>{mode}</span></div></div>")


def empty_result() -> str:
    return "<div class='sx-empty'>Importe un audio, enregistre-toi ou choisis un exemple, puis clique sur <b>Transcrire</b>.</div>"


def render(res: dict, info: dict, corrected: str | None = None) -> str:
    """Pastilles colorées (confiance au survol), jauge du score, décision, alertes.
    Avec corrected (après Valider) : mots du modèle changés par l'humain barrés, et correction avec ses mots
    changés ou ajoutés surlignés (comparaison mot à mot, ui_helpers.word_diff)."""
    review_below = (info.get("seuils") or {}).get("review_below", 0.5)
    words = res["words"]
    fix = ""
    chg_a = [False] * len(words)
    if corrected and corrected.strip():
        cw = corrected.split()
        chg_a, chg_b = word_diff([w["word"] for w in words], cw)
        marked = " ".join(f"<span class='w{' chg' if c else ''}'>{html.escape(w)}</span>" for w, c in zip(cw, chg_b))
        fix = (f"<div class='sx-fix'><div class='sx-section'>Correction humaine · {sum(chg_a)} mot(s) du modèle changé(s), "
               f"{sum(chg_b)} mot(s) corrigé(s) ou ajouté(s)</div><div class='sx-ar sx-words' dir='rtl'>{marked}</div></div>")
    pills = "".join(
        f"<span class='sx-pill{' chg' if c else ''}' title='confiance {w['confidence']:.2f}"
        f"{' · changé par l’humain' if c else ''}' style='color:{COLORS[w['color']][0]};"
        f"background:{COLORS[w['color']][1]};border-color:{COLORS[w['color']][0]}55'>{html.escape(w['word'])}</span>"
        for w, c in zip(words, chg_a)) or "<span class='sx-meta'>(aucun mot)</span>"
    score = float(res["sentence_score"])
    fill = COLORS["vert" if score >= 0.8 else "orange" if score >= 0.5 else "rouge"][0]
    decision = ("<span class='sx-decision rev'>À revoir</span>" if res["review"]
                else "<span class='sx-decision ok'>Accepté</span>")
    gauge = (f"<div class='sx-gauge'><div class='bar'><div class='fill' style='width:{score * 100:.0f}%;background:{fill}'></div>"
             f"<div class='mark' style='left:{review_below * 100:.0f}%'></div></div>"
             f"<div class='lbl'><span>Score de la phrase : <b style='color:#e6e8f2'>{fr(score)}</b></span>"
             f"<span>seuil {fr(review_below)}</span></div></div>")
    alerts = "".join(f"<span class='sx-alert' title='{html.escape(a['detail'])}'>⚠ {html.escape(a['type'])} : "
                     f"{html.escape(a['detail'])}</span>" for a in res["alerts"]) \
        or "<span class='sx-alert none'>✓ aucune alerte</span>"
    meta = (f"{html.escape(res['model_version'])} · glouton · CPU · T = {res['temperature']:.3f} · "
            f"{res['duration_s']:.1f} s d'audio · calcul {res['seconds']:.1f} s").replace(".", ",")
    return (f"<div class='sx-section'>Texte du modèle</div><div class='sx-ar sx-words' dir='rtl'>{pills}</div>"
            f"<div class='sx-row'>{decision}{gauge}</div><div style='margin-top:8px'>{alerts}</div>"
            f"{fix}<div class='sx-meta'>{meta}</div>")


def transcribe(path):
    """Sorties : résultat, texte (pré-rempli dans la correction), état, message, étapes, légende."""
    info = api_info()
    if not path:
        return empty_result(), "", None, "", steps(1), legend(info)
    with open(path, "rb") as f:
        r = requests.post(f"{API}/transcribe", files={"audio": (os.path.basename(path), f)}, timeout=300)
    if r.status_code != 200:
        return (f"<div class='sx-err-msg'>Erreur de l'API : {html.escape(r.text)}</div>", "", None, "",
                steps(1), legend(info))
    res = r.json()
    return render(res, info), res["text"], res, "", steps(2), legend(info)


def validate(res, corrected):
    """Sorties : message de confirmation, résultat (mots changés en évidence), étapes."""
    if not res:
        return "<div class='sx-hint-msg'>Transcris d'abord un audio.</div>", gr.update(), steps(1)
    r = requests.post(f"{API}/validate", timeout=60, json={
        "audio_sha256": res["audio_sha256"], "model_text": res["text"], "sentence_score": res["sentence_score"],
        "alerts": res["alerts"], "corrected_text": corrected or ""})
    if r.status_code != 200:
        return f"<div class='sx-err-msg'>Erreur de l'API : {html.escape(r.text)}</div>", gr.update(), steps(3)
    row = r.json()
    wer = "non calculé (correction vide)" if row["wer"] is None else f"WER {fr(row['wer'])}"
    gr.Info(f"✓ Enregistré · {wer}", duration=6)  # visible même si le message est sous l'écran (1366×768)
    msg = (f"<div class='sx-ok-msg'>✓ Enregistré · {wer}<span style='font-weight:500;opacity:.8;font-size:.85rem'>"
           f"(ligne {row['id']} · WER entre le texte du modèle et la correction)</span></div>")
    return msg, render(res, api_info(), corrected), steps(4)


def load_example(label: str):
    return EXAMPLES.get(label)


def history_html() -> str:
    """20 dernières corrections, lues via l'API (GET /history), en lecture seule."""
    try:
        rows = requests.get(f"{API}/history", params={"limit": 20}, timeout=30).json()
    except Exception as e:
        return f"<div class='sx-empty' style='color:#f87171'>API injoignable : {html.escape(str(e))}</div>"
    if not rows:
        return "<div class='sx-empty'>La base est vide : valide une transcription pour la remplir.</div>"

    def alerts(a):
        a = a if isinstance(a, list) else []
        return "".join(f"<span class='sx-alert'>{html.escape(x.get('type', ''))}</span>" for x in a) or "—"

    def num(x, d=2):
        return "—" if x is None else f"{x:.{d}f}".replace(".", ",")

    def date(d):
        d = d.replace("T", " ")
        return f"{html.escape(d[:10])}<br>{html.escape(d[11:19])}"

    body = "".join(
        f"<tr><td class='nowrap'>{date(r['date'])}</td><td>{html.escape(r['model_version'])}</td>"
        f"<td class='nowrap'>{num(r['score'])}</td><td>{alerts(r['alerts'])}</td>"
        f"<td class='ar' dir='rtl'><div class='clip'>{html.escape(r['model_text'])}</div></td>"
        f"<td class='ar' dir='rtl'><div class='clip'>{html.escape(r['corrected_text'])}</div></td>"
        f"<td class='nowrap'>{num(r['wer'])}</td></tr>" for r in rows)
    cols = "".join(f"<col style='width:{w}'>" for w in ("9%", "12%", "6%", "11%", "28%", "28%", "6%"))
    return (f"<table class='sx-table'><colgroup>{cols}</colgroup><thead><tr><th>Date (UTC)</th><th>Modèle</th>"
            "<th>Score</th><th>Alertes</th><th>Texte du modèle</th><th>Texte corrigé</th><th>WER</th></tr></thead>"
            "<tbody>" + body + "</tbody></table>"
            f"<div class='sx-meta'>{len(rows)} dernière(s) ligne(s) de la base, lues via GET /history.</div>")


with gr.Blocks(title="Sawti-ASR · démo HITL") as demo:
    gr.HTML(header())
    state = gr.State(None)
    with gr.Tabs():
        with gr.Tab("Transcription", id="transcription"):
            step_bar = gr.HTML(steps(1))
            with gr.Row(equal_height=False):
                with gr.Column(scale=4, min_width=340, elem_classes="sx-card"):
                    audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="Audio (30 s au plus)")
                    with gr.Row(visible=bool(EXAMPLES), elem_classes="sx-ex"):
                        ex_buttons = [gr.Button(f"▶ {label}", size="sm", variant="secondary", min_width=80) for label in EXAMPLES]
                    go = gr.Button("Transcrire", variant="primary", elem_id="sx-go")
                with gr.Column(scale=7, min_width=420, elem_classes="sx-card"):
                    leg = gr.HTML(legend({}))
                    out = gr.HTML(empty_result())
                    corrected = gr.Textbox(label="Correction (texte de référence)", lines=3, rtl=True)
                    ok = gr.Button("Valider", elem_id="sx-ok")
                    status = gr.HTML()
        with gr.Tab("Historique", id="historique") as tab_hist:
            with gr.Column(elem_classes="sx-card"):
                refresh = gr.Button("Rafraîchir", elem_id="sx-refresh")
                hist = gr.HTML()
    go.click(transcribe, audio, [out, corrected, state, status, step_bar, leg], api_name="transcrire")
    ok.click(validate, [state, corrected], [status, out, step_bar], api_name="valider")
    for label, b in zip(EXAMPLES, ex_buttons):
        b.click(lambda lab=label: load_example(lab), None, audio, api_name=False)
    # Étape 1 tant qu'aucun résultat ; une modification de la correction fait passer à l'étape 3.
    audio.change(lambda a: steps(1), audio, step_bar, api_name=False)
    corrected.input(lambda st: steps(3) if st else steps(1), state, step_bar, api_name=False)
    refresh.click(history_html, None, hist, api_name="historique")
    tab_hist.select(history_html, None, hist)
    demo.load(lambda: (empty_result(), legend(api_info())), None, [out, leg])


if __name__ == "__main__":
    demo.launch(server_name=os.environ.get("HITL_UI_HOST", "127.0.0.1"),
                server_port=int(os.environ.get("HITL_UI_PORT", "7860")),
                theme=THEME, css=CSS, head=HEAD, footer_links=[],
                allowed_paths=sorted({str(Path(p).parent) for p in EXAMPLES.values()}))
