"""WER, CER, gain relatif et intervalles de confiance par rééchantillonnage.

Intervalles de confiance (IC) à 95 % : bootstrap sur les EXTRAITS (on retire au
hasard, avec remise, autant d'extraits qu'il y en a, et on recalcule le WER du
corpus), 1 000 tirages, graine fixe. Pour le gain relatif entre deux modèles, le
rééchantillonnage est APPARIÉ : les mêmes extraits sont tirés pour les deux
modèles, ce qui retire la variabilité due au choix des phrases.
"""
from __future__ import annotations

import jiwer
import numpy as np

from ..data.normalize import normalize_text

_EMPTY = "∅"  # remplace une prédiction vide (même nombre d'erreurs pour le WER)
N_BOOT = 1000
SEED = 0
ALPHA = 0.05


def _pairs(references, predictions, text_cfg, normalizer=None):
    """Références et prédictions normalisées. `normalizer` (texte -> texte) remplace
    notre normalisation (ex. celle du leaderboard, evaluate/leaderboard.py)."""
    norm = normalizer or (lambda s: normalize_text(s, **text_cfg))
    refs, hyps = [], []
    for r, h in zip(references, predictions):
        r = norm("" if r is None else str(r))
        if not r:
            continue  # une référence vide n'est pas évaluable
        refs.append(r)
        hyps.append(norm("" if h is None else str(h)) or _EMPTY)
    if not refs:
        raise ValueError("Aucune référence non vide à évaluer")
    return refs, hyps


def utterance_counts(references: list[str], predictions: list[str],
                     text_cfg: dict | None = None, normalizer=None) -> dict[str, np.ndarray]:
    """Erreurs et longueurs de référence PAR EXTRAIT (mots et caractères).

    WER du corpus = somme des erreurs / somme des mots de référence (comme jiwer).
    """
    refs, hyps = _pairs(references, predictions, text_cfg or {}, normalizer)
    c = {k: np.zeros(len(refs)) for k in ("word_err", "word_ref", "char_err", "char_ref")}
    for i, (r, h) in enumerate(zip(refs, hyps)):
        w = jiwer.process_words(r, h)
        ch = jiwer.process_characters(r, h)
        c["word_err"][i] = w.substitutions + w.deletions + w.insertions
        c["word_ref"][i] = w.substitutions + w.deletions + w.hits
        c["char_err"][i] = ch.substitutions + ch.deletions + ch.insertions
        c["char_ref"][i] = ch.substitutions + ch.deletions + ch.hits
    return c


def _indices(n: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def _bounds(values: np.ndarray, alpha: float) -> tuple[float, float]:
    return float(np.quantile(values, alpha / 2)), float(np.quantile(values, 1 - alpha / 2))


def bootstrap_ci(errors, totals, n_boot: int = N_BOOT, seed: int = SEED,
                 alpha: float = ALPHA) -> tuple[float, float]:
    """IC (percentiles) du taux sum(erreurs) / sum(totaux), extraits tirés avec remise."""
    errors, totals = np.asarray(errors, float), np.asarray(totals, float)
    idx = _indices(len(errors), n_boot, seed)
    rates = errors[idx].sum(axis=1) / np.maximum(totals[idx].sum(axis=1), 1e-12)
    return _bounds(rates, alpha)


def compute_metrics(references: list[str], predictions: list[str],
                    text_cfg: dict | None = None, with_ci: bool = False,
                    n_boot: int = N_BOOT, seed: int = SEED, normalizer=None) -> dict[str, float]:
    """WER et CER du corpus ; avec `with_ci`, bornes de l'IC à 95 % de chacun.
    `normalizer` : autre normalisation (par défaut la nôtre, `text_cfg`)."""
    text_cfg = text_cfg or {}
    refs, hyps = _pairs(references, predictions, text_cfg, normalizer)
    out = {"wer": jiwer.wer(refs, hyps), "cer": jiwer.cer(refs, hyps), "n": len(refs)}
    if with_ci:
        c = utterance_counts(references, predictions, text_cfg, normalizer)
        out["wer_ci_low"], out["wer_ci_high"] = bootstrap_ci(c["word_err"], c["word_ref"], n_boot, seed)
        out["cer_ci_low"], out["cer_ci_high"] = bootstrap_ci(c["char_err"], c["char_ref"], n_boot, seed)
    return out


def relative_gain(wer_baseline: float, wer_model: float) -> float:
    """Gain = (WER_baseline - WER_modèle) / WER_baseline."""
    return (wer_baseline - wer_model) / wer_baseline


def paired_gain_ci(base: dict, model: dict, unit: str = "word", n_boot: int = N_BOOT,
                   seed: int = SEED, alpha: float = ALPHA) -> dict[str, float]:
    """Gain relatif du modèle sur la baseline et son IC à 95 %, bootstrap APPARIÉ.

    `base` et `model` : sorties de utterance_counts sur les MÊMES références, dans
    le même ordre. Chaque tirage reprend les mêmes extraits pour les deux modèles.
    """
    e, t = f"{unit}_err", f"{unit}_ref"
    if len(base[e]) != len(model[e]) or not np.array_equal(base[t], model[t]):
        raise ValueError("Comparaison impossible : les deux modèles n'ont pas les mêmes références")
    idx = _indices(len(base[e]), n_boot, seed)
    ref = base[t][idx].sum(axis=1)
    wb = base[e][idx].sum(axis=1) / ref
    wm = model[e][idx].sum(axis=1) / ref
    gains = (wb - wm) / np.maximum(wb, 1e-12)
    point = relative_gain(base[e].sum() / base[t].sum(), model[e].sum() / model[t].sum())
    low, high = _bounds(gains, alpha)
    return {"gain": float(point), "gain_ci_low": low, "gain_ci_high": high}
