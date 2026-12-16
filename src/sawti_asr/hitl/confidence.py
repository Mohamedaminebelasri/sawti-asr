"""Score de confiance (D058).

- confiance d'un jeton = probabilité calibrée (logits / T) du jeton choisi ;
- confiance d'un mot = minimum de ses jetons ;
- score de la phrase = minimum de ses mots ;
- la phrase est « à revoir » si son score est sous le seuil fixe ou s'il y a une alerte.
"""
from __future__ import annotations

WORD_START = "Ġ"  # espace en tête d'un jeton BPE de Whisper (niveau octet) : début d'un mot


def group_word_indices(tokens: list[str]) -> list[list[int]]:
    """Indices des jetons de chaque mot : un nouveau mot commence à chaque jeton précédé d'une espace."""
    groups: list[list[int]] = []
    for i, t in enumerate(tokens):
        if not groups or t.startswith(WORD_START):
            groups.append([i])
        else:
            groups[-1].append(i)
    return groups


def words_with_confidence(token_ids: list[int], token_probs: list[float], tokens: list[str],
                          decode) -> list[dict]:
    """Mots du texte et leur confiance (minimum des jetons). `decode(ids) -> str` (tokenizer).
    Un groupe vide une fois décodé (espace seule) passe ses jetons au mot suivant."""
    words, pending = [], []
    for g in group_word_indices(tokens):
        g = pending + g
        text = decode([token_ids[i] for i in g]).strip()
        if not text:
            pending = g
            continue
        pending = []
        words.append({"word": text, "confidence": float(min(token_probs[i] for i in g))})
    if pending and words:  # jetons vides en fin de texte : rattachés au dernier mot
        words[-1]["confidence"] = float(min([words[-1]["confidence"]] + [token_probs[i] for i in pending]))
    return words


def sentence_score(words: list[dict]) -> float:
    """Minimum des confiances des mots ; 0 si aucun mot (texte vide : à revoir)."""
    return float(min((w["confidence"] for w in words), default=0.0))


def color(confidence: float, cfg: dict) -> str:
    """vert (>= green), orange (>= orange), rouge sinon."""
    if confidence >= float(cfg["green"]):
        return "vert"
    if confidence >= float(cfg["orange"]):
        return "orange"
    return "rouge"


def needs_review(score: float, alerts: list[dict], cfg: dict) -> bool:
    return score < float(cfg["review_below"]) or bool(alerts)
