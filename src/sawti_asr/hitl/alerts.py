"""Alertes de la démo HITL (D058) : boucle, longueur anormale, mot latin.

Valeurs dans configs/hitl.yaml (section alerts), validées par Amine le 16/12/2026 :
- boucle : même groupe de 1 à 4 mots répété au moins 4 fois de suite (la Darija répète
  normalement 2 ou 3 fois, « واه واه »), ou génération arrêtée au plafond de jetons sans fin ;
- longueur : texte vide, plus de 5 mots par seconde, ou moins de 0,3 mot par seconde pour un
  audio de plus de 2 s (référence de validation : médiane 1,86 mot/s) ;
- latin : au moins un mot en lettres latines (faiblesse connue sur le français, D057).
"""
from __future__ import annotations

from sawti_asr.data.normalize import has_latin, normalize_text


def _key(word: str) -> str:
    return normalize_text(word) or word


def repeated_run(words: list[str], max_ngram: int) -> tuple[int, int, list[str]]:
    """Plus longue suite de répétitions consécutives d'un même groupe de 1 à max_ngram mots :
    (nombre de répétitions, taille du groupe, groupe)."""
    keys = [_key(w) for w in words]
    best = (1, 1, keys[:1])
    for n in range(1, max_ngram + 1):
        for start in range(len(keys) - n + 1):
            gram, reps, j = keys[start:start + n], 1, start + n
            while keys[j:j + n] == gram:
                reps, j = reps + 1, j + n
            if reps > best[0]:
                best = (reps, n, gram)
    return best


def detect_alerts(words: list[str], duration_s: float, cfg: dict, hit_token_cap: bool = False) -> list[dict]:
    """Liste d'alertes {"type": "boucle" | "longueur" | "latin", "detail": ...}."""
    alerts = []
    reps, n, gram = repeated_run(words, int(cfg["loop_max_ngram"])) if words else (0, 0, [])
    if reps >= int(cfg["loop_min_repeats"]):
        alerts.append({"type": "boucle", "detail": f"« {' '.join(gram)} » répété {reps} fois de suite"})
    elif hit_token_cap:
        alerts.append({"type": "boucle", "detail": "génération arrêtée au plafond de jetons, sans fin de phrase"})
    wps = len(words) / duration_s if duration_s > 0 else 0.0
    if not words:
        alerts.append({"type": "longueur", "detail": "texte vide"})
    elif wps > float(cfg["max_words_per_second"]):
        alerts.append({"type": "longueur", "detail": f"{wps:.1f} mots par seconde (trop long)"})
    elif duration_s > float(cfg["min_duration_for_short"]) and wps < float(cfg["min_words_per_second"]):
        alerts.append({"type": "longueur", "detail": f"{wps:.2f} mot par seconde (trop court)"})
    if cfg.get("latin", True):
        latin = [w for w in words if has_latin(w)]
        if latin:
            alerts.append({"type": "latin", "detail": "mots en lettres latines : " + " ".join(latin)})
    return alerts
