"""Validation utilisée PENDANT l'entraînement (D037).

Validation propre de 1 000 extraits ou moins : évaluée en entier. Au-delà : un
sous-ensemble FIXE d'environ `subset_size` extraits, tiré avec une graine fixe et
proportionnel à chaque source (DODa, MoulSot…). Ce sous-ensemble a son empreinte
dans eval/manifests/ (jeu `validation_subset`), comme les jeux de test.

Pas de torch ici : ce module sert aussi à scripts/data/fetch_data.py (vérification).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

SUBSET_NAME = "validation_subset"


def proportional_counts(sizes: dict[str, int], total: int) -> dict[str, int]:
    """Répartit `total` entre les groupes au prorata de leur taille (plus forts restes)."""
    n = sum(sizes.values())
    if total >= n:
        return dict(sizes)
    exact = {k: total * v / n for k, v in sizes.items()}
    counts = {k: int(np.floor(x)) for k, x in exact.items()}
    reste = total - sum(counts.values())
    # plus forts restes ; à égalité, ordre alphabétique (déterministe)
    for k in sorted(exact, key=lambda k: (-(exact[k] - counts[k]), k))[:reste]:
        counts[k] += 1
    return counts


def subset_indices(sources: list[str], size: int, seed: int) -> list[int]:
    """Indices triés d'un sous-ensemble fixe, proportionnel à chaque source."""
    groupes: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(sources):
        groupes[str(s)].append(i)
    counts = proportional_counts({k: len(v) for k, v in groupes.items()}, size)
    rng = np.random.default_rng(seed)
    choisis: list[int] = []
    for s in sorted(groupes):
        choisis += rng.choice(groupes[s], size=counts[s], replace=False).tolist()
    return sorted(int(i) for i in choisis)


def validation_for_training(ds, cfg: dict):
    """(jeu évalué pendant l'entraînement, "full" ou "subset").

    `ds` : la validation propre (colonne `source`). Seule cette colonne est lue.
    """
    v = cfg.get("validation_eval") or {}
    if len(ds) <= int(v.get("max_full", 1000)):
        return ds, "full"
    idx = subset_indices(ds["source"], int(v.get("subset_size", 600)), int(v.get("seed", 42)))
    return ds.select(idx), "subset"
