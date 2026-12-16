"""Démo HITL (D058) : alertes boucle, longueur anormale et mot latin."""
from sawti_asr.hitl.alerts import detect_alerts, repeated_run

CFG = {"loop_min_repeats": 4, "loop_max_ngram": 4, "max_words_per_second": 5.0,
       "min_words_per_second": 0.3, "min_duration_for_short": 2.0, "latin": True}


def types(words, dur=3.0, cap=False):
    return [a["type"] for a in detect_alerts(words, dur, CFG, cap)]


def test_repetitions_normales_de_la_darija_sans_alerte():
    assert types(["واه", "واه"]) == []
    assert types(["واه", "واه", "واه", "صافي"]) == []  # 3 fois : normal


def test_boucle_d_un_mot_ou_d_un_groupe():
    assert types(["لا"] * 4, dur=10) == ["boucle"]
    assert types(["انا", "قلت", "ليك"] * 4, dur=10) == ["boucle"]
    assert repeated_run(["a", "b", "a", "b", "a", "b"], 4)[:2] == (3, 2)
    assert types(["كلام"], cap=True) == ["boucle"]  # plafond de jetons atteint sans fin


DIFF = [f"ك{'ل' * i}" for i in range(1, 12)]  # 11 mots tous différents (pas de boucle)


def test_longueur_anormale():
    assert types([]) == ["longueur"]  # texte vide
    assert types(DIFF, dur=2.0) == ["longueur"]  # 5,5 mots par seconde
    assert types(DIFF[:10], dur=2.0) == []  # 5,0 : limite incluse
    assert types(["ا"], dur=4.0) == ["longueur"]  # 0,25 mot par seconde sur plus de 2 s
    assert types(["ا"], dur=1.5) == []  # audio court : pas d'alerte « trop court »


def test_mot_latin():
    assert types(["غادي", "normalement", "نجي"]) == ["latin"]
    assert types(["غادي", "نجي"]) == []
    a = detect_alerts(["ok", "ça", "va"], 3.0, CFG)
    assert a[0]["detail"].endswith("ok ça va")
