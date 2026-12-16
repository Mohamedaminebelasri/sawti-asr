"""Calibration par température (D058) : fonctions sans modèle.

Pour chaque jeton, on garde le log-somme-exp des logits divisés par T sur une grille de T
(`lse_on_grid`) au lieu des logits complets (51 865 valeurs par jeton) ; la NLL totale est une
fonction lisse de T, interpolée par une spline pour trouver son minimum (`fit_temperature`).
La grille contient T = 1 : les confiances « avant calibration » sont exactes.
"""
from __future__ import annotations

import numpy as np

T_GRID = np.round(np.arange(0.50, 4.0001, 0.05), 2)  # contient 1,00


def lse_on_grid(logits, grid=T_GRID, chunk: int = 8):
    """logits (n, V) torch -> log-somme-exp de logits / T pour chaque T : tableau (n, len(grid))."""
    import torch

    out = []
    with torch.no_grad():
        for i in range(0, len(grid), chunk):
            t = torch.tensor(grid[i:i + chunk], dtype=logits.dtype).view(-1, 1, 1)
            out.append(torch.logsumexp(logits.unsqueeze(0) / t, dim=-1).T)
    return torch.cat(out, dim=1).float().numpy()


def nll_curve(lse: np.ndarray, target_logit: np.ndarray, grid=T_GRID) -> np.ndarray:
    """NLL moyenne des jetons de référence pour chaque T : mean(lse(T) - z_cible / T)."""
    return (lse - target_logit[:, None] / np.asarray(grid)[None, :]).mean(axis=0)


def fit_temperature(nll: np.ndarray, grid=T_GRID, step: float = 0.001) -> float:
    """T qui minimise la NLL (spline cubique sur la grille, puis grille fine)."""
    from scipy.interpolate import CubicSpline

    fine = np.arange(grid[0], grid[-1] + step / 2, step)
    return float(fine[np.argmin(CubicSpline(grid, nll)(fine))])


def probs_at(lse: np.ndarray, chosen_logit: np.ndarray, temperature: float, grid=T_GRID) -> np.ndarray:
    """Probabilité du jeton choisi à la température T (lse interpolé ; exact si T est sur la grille)."""
    from scipy.interpolate import CubicSpline

    lse_t = CubicSpline(grid, lse, axis=1)(temperature)
    return np.exp(chosen_logit / temperature - lse_t)


def ece(confidence, correct, n_bins: int = 15) -> float:
    """Expected Calibration Error : cases de même largeur sur ]0, 1], écart |précision - confiance| pondéré."""
    c, y = np.asarray(confidence, float), np.asarray(correct, float)
    if len(c) == 0:
        return float("nan")
    idx = np.clip(np.ceil(c * n_bins).astype(int) - 1, 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.sum() * abs(y[m].mean() - c[m].mean())
    return float(total / len(c))


COLOR_TABLE = "eval/hitl/calibration_couleurs.csv"  # versionné : lu par l'API pour la légende (D058)


def color_table(words_csv: str, out_csv: str = COLOR_TABLE):
    """Précision mesurée des mots de chaque couleur (validation), depuis calibration_mots.csv."""
    import pandas as pd

    d = pd.read_csv(words_csv)
    e = d[d.juste.notna()].copy()
    e["juste"] = e.juste.astype(str).str.lower().eq("true")
    t = (e.groupby("couleur").agg(mots=("juste", "size"), precision=("juste", "mean"),
                                  confiance_moyenne=("confiance_T", "mean"))
         .reindex(["vert", "orange", "rouge"]))
    from pathlib import Path

    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(out_csv)
    return t


def word_correctness(words: list[str], reference: str, text_cfg: dict | None = None) -> list[bool | None]:
    """Chaque mot prédit est-il juste ? Alignement jiwer après la normalisation du projet.
    None : mot vide après normalisation (ponctuation seule), exclu de l'ECE."""
    import jiwer

    from sawti_asr.data.normalize import normalize_text

    tc = text_cfg or {}
    pieces, owner = [], []
    for i, w in enumerate(words):
        for p in normalize_text(w, **tc).split():
            pieces.append(p)
            owner.append(i)
    ref = normalize_text(reference, **tc).split()
    flags: list[bool | None] = [None] * len(words)
    if not pieces:
        return flags
    if not ref:
        for i in owner:
            flags[i] = False
        return flags
    ok = [False] * len(pieces)
    for chunk in jiwer.process_words(" ".join(ref), " ".join(pieces)).alignments[0]:
        if chunk.type == "equal":
            for k in range(chunk.hyp_start_idx, chunk.hyp_end_idx):
                ok[k] = True
    for k, i in enumerate(owner):
        flags[i] = ok[k] if flags[i] is None else (flags[i] and ok[k])
    return flags
