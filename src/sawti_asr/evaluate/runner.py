"""Transcription et évaluation d'un modèle Whisper sur des jeux d'évaluation.

Utilisé par E0 (scripts/train/run_e0.py) et, après l'entraînement, par scripts/train/train.py :
même décodage (langue forcée, max_new_tokens) et mêmes métriques pour tous les runs.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

from .metrics import compute_metrics

log = logging.getLogger(__name__)

METRIC_KEYS = ("wer", "wer_ci_low", "wer_ci_high", "cer", "cer_ci_low", "cer_ci_high", "seconds")


def transcribe(ds, model, processor, cfg, device, dtype, decoding: dict | None = None):
    """Prédictions du modèle sur `ds` (colonne audio), par lots de eval.batch_size.

    Sans `decoding` : décodage glouton de toutes les expériences (inchangé).
    Avec `decoding` (D056) : faisceau, anti-répétition et plafond de jetons par lot
    (evaluate/decoding.py) ; les extraits sont groupés par durée voisine, puis les
    prédictions sont remises dans l'ordre du jeu.
    """
    import torch

    if decoding:
        return _transcribe_decoding(ds, model, processor, cfg, device, dtype, decoding)
    preds, bs = [], cfg["eval"]["batch_size"]
    for i in range(0, len(ds), bs):
        batch = ds[i:i + bs]
        arrays = [a["array"] for a in batch["audio"]]
        feats = processor.feature_extractor(
            arrays, sampling_rate=16000, return_tensors="pt"
        ).input_features.to(device, dtype)
        with torch.no_grad():
            ids = model.generate(
                feats, language=cfg["model"]["language"], task=cfg["model"]["task"],
                max_new_tokens=cfg["eval"]["max_new_tokens"],
            )
        preds += processor.batch_decode(ids, skip_special_tokens=True)
    return preds


def _transcribe_decoding(ds, model, processor, cfg, device, dtype, decoding: dict):
    import torch

    from .decoding import durations_of, generate_kwargs

    bs, dur = cfg["eval"]["batch_size"], durations_of(ds)
    order = sorted(range(len(ds)), key=lambda i: dur[i])  # tri stable : reproductible
    preds = [None] * len(ds)
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        arrays = [a["array"] for a in ds.select(idx)["audio"]]
        feats = processor.feature_extractor(
            arrays, sampling_rate=16000, return_tensors="pt"
        ).input_features.to(device, dtype)
        with torch.no_grad():
            ids = model.generate(feats, language=cfg["model"]["language"], task=cfg["model"]["task"],
                                 **generate_kwargs(decoding, [dur[i] for i in idx]))
        for i, p in zip(idx, processor.batch_decode(ids, skip_special_tokens=True)):
            preds[i] = p
    return preds


def load_test_sets(cfg: dict) -> dict:
    """Jeux de test : propres/CS depuis paths.processed, bruités depuis paths.noisy_test."""
    from datasets import load_from_disk

    test_sets = {}
    processed = load_from_disk(cfg["paths"]["processed"])
    for split in cfg["eval"]["test_sets"]:
        if split in processed:
            test_sets[split] = processed[split]
        else:
            log.warning("Jeu absent, ignoré : %s", split)
    noisy_path = Path(cfg["paths"]["noisy_test"])
    if cfg["eval"]["include_noisy"] and noisy_path.exists():
        for split, ds in load_from_disk(str(noisy_path)).items():
            test_sets[f"test_noisy_{split}"] = ds
    return test_sets


def load_validation_sets(cfg: dict) -> dict:
    """Validation propre COMPLÈTE + validation bruitée (un jeu par SNR)."""
    from datasets import load_from_disk

    sets = {"validation": load_from_disk(cfg["paths"]["processed"])["validation"]}
    noisy_path = Path(cfg["paths"]["noisy_validation"])
    if noisy_path.exists():
        for split, ds in load_from_disk(str(noisy_path)).items():
            sets[f"validation_noisy_{split}"] = ds
    else:
        log.warning("Validation bruitée absente : %s", noisy_path)
    return sets


def evaluate_sets(sets: dict, model, processor, cfg, device, dtype, out_dir=None,
                  file_prefix: str = "", log_metrics=None, log_artifact=None,
                  with_ci: bool = True, step: int | None = None, decoding: dict | None = None):
    """Évalue chaque jeu ; renvoie (lignes du tableau, durée totale de transcription).

    `log_metrics(dict, step)` et `log_artifact(path, artifact_path)` : MLflow ou None.
    `decoding` : décodage amélioré (D056) ; None = glouton.
    """
    rows, total = [], 0.0
    if out_dir is not None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
    for split, ds in sets.items():
        n = cfg["eval"].get("max_samples")
        if n:
            ds = ds.select(range(min(n, len(ds))))
        t0 = time.time()
        preds = transcribe(ds, model, processor, cfg, device, dtype, decoding=decoding)
        m = {"seconds": time.time() - t0}  # durée de transcription seule
        total += m["seconds"]
        # WER/CER + IC à 95 % (bootstrap sur les extraits, 1 000 tirages, graine fixe)
        m.update(compute_metrics(ds["text"], preds, cfg["text"], with_ci=with_ci))
        if with_ci:
            log.info("%s : WER=%.3f [%.3f ; %.3f] CER=%.3f (n=%d)", split, m["wer"],
                     m["wer_ci_low"], m["wer_ci_high"], m["cer"], m["n"])
        else:
            log.info("%s : WER=%.3f CER=%.3f (n=%d)", split, m["wer"], m["cer"], m["n"])
        if log_metrics is not None:
            log_metrics({f"{split}/{k}": m[k] for k in METRIC_KEYS if k in m}, step)
        rows.append({"split": split, **m})
        if out_dir is not None:
            import pandas as pd

            pred_file = Path(out_dir) / f"{file_prefix}{split}_predictions.csv"
            pd.DataFrame({"reference": ds["text"], "prediction": preds}).to_csv(
                pred_file, index=False)
            if log_artifact is not None:
                log_artifact(str(pred_file), "predictions")
    return rows, total
