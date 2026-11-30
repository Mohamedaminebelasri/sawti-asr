"""WER et CER « leaderboard » : mesure complémentaire (D042). Notre WER reste la métrique principale.

`normalize_arabic_text` est recopiée telle quelle depuis `eval.py` de l'Open Universal
Arabic ASR Leaderboard :
  https://github.com/Natural-Language-Processing-Elm/open_universal_arabic_asr_leaderboard
  fichier eval.py, commit 8fce8595b49057c98bafc2ba41b69c331cb5176e (27/07/2026).
Licence : le dépôt ne déclare AUCUNE licence (pas de fichier LICENSE, champ « license »
vide sur GitHub au 30/11/2026). Copie gardée pour la comparaison avec le leaderboard,
avec citation de la source (D042).

Différences avec notre normalisation (data/normalize.py) :
  - le latin n'est PAS mis en minuscules (aucun appel à lower()) : « Merci » ≠ « merci » ;
  - la ponctuation est SUPPRIMÉE (pas remplacée par une espace) : « l'entrée » -> « lentrée » ;
  - ء est supprimé, ؤ -> و, ئ -> ي, پ -> ب, ڤ -> ف ; chiffres arabo-indiens -> 0-9 ;
  - « و » isolé est collé au mot suivant ;
  - pas de NFKC, ni de tatwil, ni d'unification de ڭ/گ.
Le WER est celui de NeMo `word_error_rate` : erreurs totales / mots de référence totaux,
comme jiwer (evaluate/metrics.py).
"""
from __future__ import annotations

import re

SOURCE = ("https://github.com/Natural-Language-Processing-Elm/open_universal_arabic_asr_leaderboard"
          "/blob/8fce8595b49057c98bafc2ba41b69c331cb5176e/eval.py")


# ---------------------------------------------------------------- copie exacte (eval.py)
def normalize_arabic_text(text):
    """
    Arabic text normalization:
    1. Remove punctuation
    2. Remove diacritics
    3. Eastern Arabic numerals to Western Arabic numerals

    Arguments
    ---------
    text: str
        text to normalize
    Output
    ---------
    normalized text
    """
    # Remove punctuation
    punctuation = r'[!"#$%&\'()*+,\-./:;<=>?@\[\\\]^_`{|}~،؛؟]'
    text = re.sub(punctuation, '', text)

    # Remove diacritics
    diacritics = r'[ً-ْ]'  # Arabic diacritical marks (Fatha, Damma, etc.)
    text = re.sub(diacritics, '', text)

    # Normalize Hamzas and Maddas
    text = re.sub('پ', 'ب', text)
    text = re.sub('ڤ', 'ف', text)
    text = re.sub(r'[آ]', 'ا', text)
    text = re.sub(r'[أإ]', 'ا', text)
    text = re.sub(r'[ؤ]', 'و', text)
    text = re.sub(r'[ئ]', 'ي', text)
    text = re.sub(r'[ء]', '', text)

    # Transliterate Eastern Arabic numerals to Western Arabic numerals
    eastern_to_western_numerals = {
        '٠': '0', '١': '1', '٢': '2', '٣': '3', '٤': '4',
        '٥': '5', '٦': '6', '٧': '7', '٨': '8', '٩': '9'
    }
    for eastern, western in eastern_to_western_numerals.items():
        text = text.replace(eastern, western)

    # Attach the conjunction و to the following word
    text = re.sub(r'(^|\s)و\s+', r'\1و', text)
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text
# ---------------------------------------------------------------- fin de la copie


def leaderboard_metrics(references: list[str], predictions: list[str], with_ci: bool = True) -> dict:
    """WER et CER avec la normalisation du leaderboard (IC par bootstrap, comme les nôtres)."""
    from .metrics import compute_metrics

    return compute_metrics(references, predictions, with_ci=with_ci, normalizer=normalize_arabic_text)
