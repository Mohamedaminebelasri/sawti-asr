"""Décodage amélioré pour l'évaluation (D056) : recherche en faisceau, anti-répétition et
plafond de longueur proportionnel à la durée de l'audio.

Le décodage glouton reste celui de toutes les expériences (runner.transcribe sans `decoding`).
"""
from __future__ import annotations

import math

# Le décodeur de Whisper a 448 positions ; 4 sont prises par les jetons de départ
# (<|startoftranscript|>, langue, tâche, <|notimestamps|>).
MAX_NEW_TOKENS_CAP = 444


def max_new_tokens_for(durations_s, decoding: dict) -> int:
    """Plafond de jetons d'un lot : tokens_per_second × durée la plus longue du lot + extra_tokens,
    ou un plafond fixe `max_new_tokens` s'il est donné (2e essai de D056 : celui du glouton, 225)."""
    if decoding.get("max_new_tokens") is not None:
        return max(1, min(int(decoding["max_new_tokens"]), MAX_NEW_TOKENS_CAP))
    longest = max(float(d) for d in durations_s)
    n = math.ceil(float(decoding["tokens_per_second"]) * longest) + int(decoding["extra_tokens"])
    return max(1, min(n, MAX_NEW_TOKENS_CAP))


def generate_kwargs(decoding: dict, durations_s) -> dict:
    """Arguments de model.generate pour un lot (langue et tâche sont passées à part)."""
    return {"num_beams": int(decoding["num_beams"]),
            "no_repeat_ngram_size": int(decoding["no_repeat_ngram_size"]),
            "do_sample": False,
            "max_new_tokens": max_new_tokens_for(durations_s, decoding)}


def durations_of(ds) -> list[float]:
    """Durée de chaque extrait (colonne `duration` si elle existe, sinon longueur de l'audio)."""
    if "duration" in getattr(ds, "column_names", []):
        return [float(d) for d in ds["duration"]]
    return [len(a["array"]) / float(a.get("sampling_rate") or 16000) for a in ds["audio"]]


def retained(greedy: dict, new: dict) -> bool:
    """Règle D025 appliquée au décodage (D056), sur la validation complète seulement :
    le nouveau décodage est retenu s'il améliore le WER bruité moyen sans dégrader le WER propre.

    `greedy` et `new` : {"validation_wer": ..., "validation_noisy_mean_wer": ...}.
    """
    return (new["validation_noisy_mean_wer"] < greedy["validation_noisy_mean_wer"]
            and new["validation_wer"] <= greedy["validation_wer"])
