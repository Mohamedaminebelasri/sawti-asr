"""Analyse du code-switching (D040) : PIER, erreur aux bascules, latin produit.

Mesures complémentaires ; notre WER/CER reste la métrique principale. Même
normalisation que notre WER (data/normalize.py : le latin est gardé, en minuscules)
et même alignement mot à mot (jiwer).

- PIER (Ugan et al. 2025, « PIER: A Novel Metric for Evaluating What Matters in
  Code-Switching », arXiv 2501.09512) : erreurs (substitutions, suppressions,
  insertions) comptées seulement sur les mots d'intérêt de la référence, ici les mots
  latins, divisées par leur nombre. Convention pour les insertions (non fixée par
  l'article) : une insertion est rattachée au mot de référence qui la SUIT ; une
  insertion après le dernier mot est rattachée au dernier mot (l'article la compte
  quand le dernier mot est un mot d'intérêt). Avec cette convention, la somme des
  erreurs de tous les mots redonne exactement notre WER.
- Bascule : mot de référence juste avant ou juste après un changement arabe <-> latin.
  Les mots sans lettre (chiffres) ne comptent pas comme changement.
- Latin produit : part des mots latins dans la prédiction, et part de ceux-ci
  alignés sur un mot identique de la référence (corrects).
Limite : un mot emprunté au français écrit en arabe dans la référence (D002) est un
mot arabe ici, même s'il est français à l'oral.
IC à 95 % : bootstrap sur les extraits (1 000 tirages, graine fixe), comme le WER.
"""
from __future__ import annotations

import jiwer
import numpy as np

from ..data.normalize import has_arabic, has_latin, normalize_text
from .metrics import ALPHA, N_BOOT, SEED, _bounds, _indices

_EMPTY = "∅"


def word_script(word: str) -> str:
    """« arabe », « latin » ou « autre » (ni l'un ni l'autre, ex. chiffres)."""
    if has_arabic(word):
        return "arabe"
    if has_latin(word):
        return "latin"
    return "autre"


def align(ref_words: list[str], hyp_words: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(erreurs par mot de référence, correct par mot de prédiction).

    Erreur d'un mot de référence = 1 s'il est substitué ou supprimé, + le nombre
    d'insertions placées juste avant lui (les insertions finales vont au dernier mot).
    """
    n = len(ref_words)
    err = np.zeros(n)
    ok_hyp = np.zeros(len(hyp_words), dtype=bool)
    if not n:
        raise ValueError("référence vide")
    hyp = hyp_words or [_EMPTY]
    out = jiwer.process_words(" ".join(ref_words), " ".join(hyp))
    for c in out.alignments[0]:
        if c.type == "equal":
            if hyp_words:
                ok_hyp[c.hyp_start_idx:c.hyp_end_idx] = True
        elif c.type in ("substitute", "delete"):
            err[c.ref_start_idx:c.ref_end_idx] += 1
        elif c.type == "insert":
            err[min(c.ref_start_idx, n - 1)] += c.hyp_end_idx - c.hyp_start_idx
    return err, ok_hyp


def switch_mask(scripts: list[str]) -> np.ndarray:
    """Vrai pour un mot juste avant ou juste après un changement arabe <-> latin."""
    m = np.zeros(len(scripts), dtype=bool)
    idx = [i for i, s in enumerate(scripts) if s != "autre"]
    for a, b in zip(idx, idx[1:]):
        if scripts[a] != scripts[b]:
            m[a] = m[b] = True
    return m


KEYS = ("mots", "err", "latin", "err_latin", "arabe", "err_arabe", "bascule", "err_bascule",
        "hors_bascule", "err_hors_bascule", "hyp_mots", "hyp_latin", "hyp_latin_ok")


def utterance_counts(references: list[str], predictions: list[str], text_cfg: dict | None = None) -> dict:
    """Comptes par extrait (tableaux numpy) ; les références vides sont ignorées."""
    text_cfg = text_cfg or {}
    rows = {k: [] for k in KEYS}
    for r, h in zip(references, predictions):
        rw = normalize_text(r, **text_cfg).split()
        if not rw:
            continue
        hw = normalize_text(h, **text_cfg).split()
        err, ok_hyp = align(rw, hw)
        sc = [word_script(w) for w in rw]
        lat = np.array([s == "latin" for s in sc])
        ar = np.array([s == "arabe" for s in sc])
        sw = switch_mask(sc)
        hl = np.array([word_script(w) == "latin" for w in hw], dtype=bool)
        for k, v in (("mots", len(rw)), ("err", err.sum()), ("latin", lat.sum()), ("err_latin", err[lat].sum()),
                     ("arabe", ar.sum()), ("err_arabe", err[ar].sum()), ("bascule", sw.sum()),
                     ("err_bascule", err[sw].sum()), ("hors_bascule", (~sw).sum()),
                     ("err_hors_bascule", err[~sw].sum()), ("hyp_mots", len(hw)),
                     ("hyp_latin", hl.sum()), ("hyp_latin_ok", (hl & ok_hyp).sum())):
            rows[k].append(float(v))
    return {k: np.asarray(v) for k, v in rows.items()}


RATES = {  # nom -> (numérateur, dénominateur)
    "wer": ("err", "mots"),
    "pier_latin": ("err_latin", "latin"),
    "erreur_mots_arabes": ("err_arabe", "arabe"),
    "erreur_bascule": ("err_bascule", "bascule"),
    "erreur_hors_bascule": ("err_hors_bascule", "hors_bascule"),
    "part_latin_reference": ("latin", "mots"),
    "part_latin_prediction": ("hyp_latin", "hyp_mots"),
    "latin_produit_correct": ("hyp_latin_ok", "hyp_latin"),
}


def analyse(references: list[str], predictions: list[str], text_cfg: dict | None = None,
            n_boot: int = N_BOOT, seed: int = SEED, alpha: float = ALPHA) -> dict:
    """Taux et IC à 95 % ; « ecart_bascule » = erreur aux bascules − erreur ailleurs (IC apparié)."""
    c = utterance_counts(references, predictions, text_cfg)
    idx = _indices(len(c["mots"]), n_boot, seed)
    out = {"extraits": int(len(c["mots"])), **{f"n_{k}": int(c[k].sum()) for k in
                                                ("mots", "latin", "arabe", "bascule", "hyp_latin", "hyp_latin_ok")}}
    boot = {}
    for name, (num, den) in RATES.items():
        d = c[den].sum()
        out[name] = float(c[num].sum() / d) if d else None
        bd = c[den][idx].sum(axis=1)
        boot[name] = c[num][idx].sum(axis=1) / np.maximum(bd, 1e-12)
        out[f"{name}_ic"] = _bounds(boot[name], alpha) if d else None
    if out["erreur_bascule"] is not None and out["erreur_hors_bascule"] is not None:
        out["ecart_bascule"] = out["erreur_bascule"] - out["erreur_hors_bascule"]
        out["ecart_bascule_ic"] = _bounds(boot["erreur_bascule"] - boot["erreur_hors_bascule"], alpha)
    return out
