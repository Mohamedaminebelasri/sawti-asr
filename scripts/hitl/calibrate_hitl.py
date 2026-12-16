"""Calibration par température de la démo HITL (D058), sur CPU, sur la VALIDATION seulement.

  python scripts/hitl/calibrate_hitl.py --limit 20 --no-tracking   # chronométrage (rien n'est écrit)
  python scripts/hitl/calibrate_hitl.py                            # 600 extraits : T, ECE, run MLflow

Sous-ensemble fixe de 600 extraits de validation (empreinte vérifiée ; jamais le test, D025).
1. T minimise la NLL des jetons de référence (passage forcé, teacher forcing).
2. ECE de la confiance par mot (minimum des jetons) des sorties GLOUTONNES, avant (T = 1) et après (T).
3. T est écrit dans configs/hitl.yaml ; tableaux dans results/hitl/ et dans un run MLflow « HITL-calibration » ;
   précision par couleur aussi dans eval/hitl/calibration_couleurs.csv (versionné, légende de la démo).
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import time
from pathlib import Path

import numpy as np

from sawti_asr.config import load_config

log = logging.getLogger("calibrate_hitl")


def write_temperature(path: str, t: float) -> None:
    """Remplace la valeur de calibration.temperature dans le YAML, sans toucher aux commentaires."""
    s = Path(path).read_text(encoding="utf-8")
    s2, n = re.subn(r"(?m)^(  temperature: )\S+", rf"\g<1>{t:.3f}", s, count=1)
    if n != 1:
        raise RuntimeError(f"calibration.temperature introuvable dans {path}")
    Path(path).write_text(s2, encoding="utf-8")


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--hitl", default="configs/hitl.yaml")
    ap.add_argument("--limit", type=int, help="chronométrage sur N extraits : T et config non écrits")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--no-tracking", action="store_true")
    ap.add_argument("--out", default="results/hitl")
    a = ap.parse_args()

    import pandas as pd
    import torch
    from datasets import load_from_disk

    from sawti_asr.data.subset import subset_indices
    from sawti_asr.evaluate.metrics import compute_metrics
    from sawti_asr.hitl.alerts import detect_alerts
    from sawti_asr.hitl.calibration import (T_GRID, ece, fit_temperature, lse_on_grid, nll_curve, probs_at,
                                            word_correctness)
    from sawti_asr.hitl.confidence import (color, needs_review, sentence_score, words_with_confidence)
    from sawti_asr.hitl.transcriber import Transcriber

    cfg = load_config("configs/base.yaml", "configs/data.yaml")
    hcfg = load_config(a.hitl)
    tc = cfg["text"]
    trial = bool(a.limit)
    val = load_from_disk(hcfg["data"]["validation"])
    v = cfg["validation_eval"]
    idx = subset_indices(val["source"], int(v["subset_size"]), int(v["seed"]))
    sub = val.select(idx)
    from sawti_asr.evaluate.manifests import global_hash, manifest_lines
    expected = pd.read_csv("eval/manifests/empreintes.tsv", sep="\t").set_index("jeu").loc["validation_subset", "sha256"]
    if global_hash(manifest_lines(sub)) != expected:
        raise SystemExit("Sous-ensemble de validation différent de l'empreinte figée : arrêt.")
    if trial:
        sub = sub.select(range(a.limit))
    tr = Transcriber(hcfg, temperature=1.0)
    tok = tr.tok
    t0 = time.perf_counter()
    tf_lse, tf_z, g_lse, g_z, clips = [], [], [], [], []
    for s in range(0, len(sub), a.batch):
        part = sub.select(range(s, min(s + a.batch, len(sub))))
        arrays = [np.asarray(ex["audio"]["array"], dtype=np.float32) for ex in part]
        feats = tr.features(arrays)
        greedy = tr.greedy(feats)
        forced = tr.teacher_forced(feats, list(part["text"]))
        for ex, x, g, f in zip(part, arrays, greedy, forced):
            if not torch.isfinite(g["logits"]).all():
                raise RuntimeError("Logits non finis : ce ne sont pas les logits bruts.")
            if f is not None:
                tf_lse.append(lse_on_grid(f["logits"]))
                tf_z.append(f["logits"][torch.arange(len(f["targets"])), torch.tensor(f["targets"])].numpy())
            ids = g["ids"]
            z = g["logits"][torch.arange(len(ids)), torch.tensor(ids, dtype=torch.long)].numpy() if ids else np.zeros(0)
            clips.append({"ids": ids, "n": len(ids), "ref": ex["text"], "dur": len(x) / 16000,
                          "hit_cap": g["hit_cap"], "source": ex.get("source", "")})
            g_lse.append(lse_on_grid(g["logits"]) if ids else np.zeros((0, len(T_GRID))))
            g_z.append(z)
        done = min(s + a.batch, len(sub))
        el = time.perf_counter() - t0
        log.info("%d / %d extraits, %.0f s (%.2f s par extrait)", done, len(sub), el, el / done)
    seconds = time.perf_counter() - t0
    log.info("Temps de calcul : %.0f s pour %d extraits (%.2f s par extrait) ; estimation pour 600 : %.1f min",
             seconds, len(sub), seconds / len(sub), seconds / len(sub) * 600 / 60)

    nll = nll_curve(np.concatenate(tf_lse), np.concatenate(tf_z))
    t_star = fit_temperature(nll)
    i1 = int(np.where(T_GRID == 1.0)[0][0])
    from scipy.interpolate import CubicSpline
    nll_t = float(CubicSpline(T_GRID, nll)(t_star))
    rows, preds, flagged, alert_counts = [], [], 0, {"boucle": 0, "longueur": 0, "latin": 0}
    for k, (c, lse, z) in enumerate(zip(clips, g_lse, g_z)):
        p1 = list(np.exp(z - lse[:, i1])) if c["n"] else []
        pt = list(probs_at(lse, z, t_star)) if c["n"] else []
        toks = tok.convert_ids_to_tokens(c["ids"])
        dec = lambda x: tok.decode(x, skip_special_tokens=True)  # noqa: E731
        w1 = words_with_confidence(c["ids"], p1, toks, dec)
        wt = words_with_confidence(c["ids"], pt, toks, dec)
        words = [w["word"] for w in wt]
        ok = word_correctness(words, c["ref"], tc)
        for w_1, w_t, y in zip(w1, wt, ok):
            rows.append({"extrait": k, "mot": w_t["word"], "confiance_T1": w_1["confidence"],
                         "confiance_T": w_t["confidence"], "juste": y,
                         "couleur": color(w_t["confidence"], hcfg["confidence"])})
        text = dec(c["ids"]).strip()
        preds.append(text)
        al = detect_alerts(words, c["dur"], hcfg["alerts"], c["hit_cap"])
        for x in al:
            alert_counts[x["type"]] += 1
        flagged += needs_review(sentence_score(wt), al, hcfg["confidence"])
    words_df = pd.DataFrame(rows)
    ev = words_df[words_df.juste.notna()]
    y = ev.juste.astype(bool).values
    met = compute_metrics([c["ref"] for c in clips], preds, tc)
    summary = {
        "essai": trial, "extraits": len(clips), "temperature": round(t_star, 3),
        "temperature_au_bord_de_la_grille": bool(t_star <= T_GRID[0] + 1e-9 or t_star >= T_GRID[-1] - 1e-9),
        "nll_T1": float(nll[i1]), "nll_T": nll_t, "jetons_reference": int(sum(len(z) for z in tf_z)),
        "mots_evalues": int(len(ev)), "precision_mots": float(y.mean()),
        "confiance_moyenne_T1": float(ev.confiance_T1.mean()), "confiance_moyenne_T": float(ev.confiance_T.mean()),
        "ece_T1": ece(ev.confiance_T1.values, y, int(hcfg["calibration"]["n_bins"])),
        "ece_T": ece(ev.confiance_T.values, y, int(hcfg["calibration"]["n_bins"])),
        "wer_glouton_cpu": met["wer"], "cer_glouton_cpu": met["cer"],
        "a_revoir": flagged, "part_a_revoir": flagged / len(clips), "alertes": alert_counts,
        "couleurs_mots": words_df.couleur.value_counts().to_dict(),
        "secondes": round(seconds, 1), "secondes_par_extrait": round(seconds / len(clips), 3),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if trial:
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    words_df.to_csv(out / "calibration_mots.csv", index=False)
    pd.DataFrame({"T": T_GRID, "nll": nll}).to_csv(out / "calibration_nll.csv", index=False)
    pd.DataFrame({"extrait": range(len(clips)), "reference": [c["ref"] for c in clips], "prediction": preds}
                 ).to_csv(out / "calibration_predictions.csv", index=False)
    (out / "calibration_resume.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    from sawti_asr.hitl.calibration import COLOR_TABLE, color_table
    color_table(str(out / "calibration_mots.csv"), str(out / "calibration_couleurs.csv"))
    color_table(str(out / "calibration_mots.csv"), COLOR_TABLE)  # versionné, légende de la démo
    write_temperature(a.hitl, t_star)
    log.info("T = %.3f écrit dans %s", t_star, a.hitl)
    if a.no_tracking:
        return
    import mlflow

    from sawti_asr.hitl.secrets import load_secrets
    from sawti_asr.tracking.mlflow_utils import flatten, setup_mlflow

    load_secrets()
    setup_mlflow(cfg["mlflow"]["experiment"])
    with mlflow.start_run(run_name="HITL-calibration"):
        mlflow.set_tags({"experiment_id": "HITL-calibration", "source_model": "sawti-whisper-base-e4c v1",
                         "decodage": "glouton", "device": "cpu", "jeu": "validation_subset (600)"})
        mlflow.log_params(flatten(hcfg))
        mlflow.log_metrics({k: float(v) for k, v in summary.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
        for f in ("calibration_mots.csv", "calibration_nll.csv", "calibration_couleurs.csv", "calibration_resume.json"):
            mlflow.log_artifact(str(out / f), "analyses")
        mlflow.log_artifact(str(out / "calibration_predictions.csv"), "predictions")
        mlflow.log_artifact(a.hitl, "config")


if __name__ == "__main__":
    main()
