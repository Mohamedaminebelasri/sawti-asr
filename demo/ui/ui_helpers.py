"""Fonctions pures de l'interface HITL (D058), sans Gradio ni réseau, pour pouvoir les tester :

- word_diff : comparaison mot à mot du texte du modèle et de la correction (mots changés par l'humain) ;
- find_examples : audios d'exemple de la démo, lus dans un dossier local hors Git (absents = pas de bouton).

Les audios d'exemple viennent du dataset privé : jamais dans Git ni dans l'image Docker ; le dossier est monté
en lecture seule (docker-compose.yml). Par défaut : demo_data/e2e, rempli par `python scripts/hitl/hitl_e2e.py export`.
"""
from __future__ import annotations

import difflib
import unicodedata
from pathlib import Path

# Bouton -> fichier attendu dans le dossier des exemples (noms écrits par scripts/hitl/hitl_e2e.py export).
EXAMPLES = {"Propre": "propre.wav", "Bruité 10 dB": "bruite.wav", "Code-switching": "cs.wav"}


def _key(word: str) -> str:
    """Forme comparée : minuscules, sans ponctuation (une virgule ajoutée n'est pas un mot changé)."""
    return "".join(c for c in word.lower() if not unicodedata.category(c).startswith("P"))


def word_diff(model_words: list[str], corrected_words: list[str]) -> tuple[list[bool], list[bool]]:
    """Alignement mot à mot (difflib). Renvoie deux listes de booléens :
    - pour chaque mot du modèle : True s'il a été remplacé ou supprimé par l'humain ;
    - pour chaque mot de la correction : True s'il remplace un mot du modèle ou s'il a été ajouté."""
    a = [_key(w) for w in model_words]
    b = [_key(w) for w in corrected_words]
    changed_a, changed_b = [False] * len(a), [False] * len(b)
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        for i in range(i1, i2):
            changed_a[i] = True
        for j in range(j1, j2):
            changed_b[j] = True
    return changed_a, changed_b


def find_examples(folder: str | Path | None) -> dict[str, str]:
    """{libellé du bouton: chemin} pour les seuls fichiers présents ; dossier absent ou vide -> {} (aucune erreur)."""
    if not folder:
        return {}
    d = Path(folder)
    try:
        return {label: str((d / name).resolve()) for label, name in EXAMPLES.items() if (d / name).is_file()}
    except OSError:  # dossier illisible : pas d'exemple
        return {}
