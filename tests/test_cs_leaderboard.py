"""Mesures complémentaires : analyse du code-switching (D040) et WER « leaderboard » (D042)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sawti_asr.evaluate.codeswitch import align, analyse, switch_mask, word_script
from sawti_asr.evaluate.leaderboard import leaderboard_metrics, normalize_arabic_text
from sawti_asr.evaluate.metrics import compute_metrics


# ------------------------------------------------------------------ leaderboard (D042)
def test_normalisation_leaderboard():
    assert normalize_arabic_text("Merci, l'entrée") == "Merci lentrée"     # pas de minuscules
    assert normalize_arabic_text("و قال أحمد") == "وقال احمد"               # و collé, أ -> ا
    assert normalize_arabic_text("٣ مسائل؟") == "3 مسايل"                  # chiffres, ئ -> ي, ؟


def test_wer_leaderboard_distinct_du_notre():
    refs, hyps = ["Merci بزاف"], ["merci بزاف"]
    assert compute_metrics(refs, hyps)["wer"] == 0.0                      # notre normalisation
    assert leaderboard_metrics(refs, hyps, with_ci=False)["wer"] == 0.5    # casse gardée


# ------------------------------------------------------------------ code-switching (D040)
def test_ecriture_et_bascules():
    assert [word_script(w) for w in ["واش", "la", "2024"]] == ["arabe", "latin", "autre"]
    sc = ["arabe", "arabe", "latin", "latin", "autre", "arabe"]
    assert switch_mask(sc).tolist() == [False, True, True, True, False, True]  # « autre » sauté


def test_alignement_et_insertions():
    err, ok = align(["a", "b", "c"], ["a", "x", "y", "c", "z"])
    # jiwer : x inséré avant b -> b ; b substitué par y -> b ; z inséré à la fin -> dernier mot (c)
    assert err.tolist() == [0, 2, 1] and ok.tolist() == [True, False, False, True, False]
    assert err.sum() == 3                                                  # = S + D + I du WER
    err, ok = align(["a", "b"], [])
    assert err.tolist() == [1, 1] and ok.tolist() == []


def test_pier_et_wer_coherents():
    refs = ["كنمشي la plage مع صحابي", "هادشي normal بزاف"]
    hyps = ["كنمشي لا بلاج مع صحابي", "هادشي normal بزاف"]
    r = analyse(refs, hyps, n_boot=50)
    assert r["n_latin"] == 3 and r["n_hyp_latin"] == 1 and r["n_hyp_latin_ok"] == 1
    assert r["pier_latin"] == pytest.approx(2 / 3)                         # la, plage faux
    assert r["wer"] == pytest.approx(compute_metrics(refs, hyps)["wer"])  # même alignement
    assert r["latin_produit_correct"] == 1.0
    assert r["erreur_mots_arabes"] == 0.0
    lo, hi = r["ecart_bascule_ic"]
    assert lo <= r["ecart_bascule"] <= hi


def test_script_cs_switch_analysis(tmp_path):
    d = tmp_path / "e1"
    d.mkdir()
    pd.DataFrame({"reference": ["واش نتا ok", "شكرا merci"],
                  "prediction": ["واش نتا ok", "شكرا ميرسي"]}).to_csv(
        d / "whisper-base_test_cs_moulsot_predictions.csv", index=False)
    spec = importlib.util.spec_from_file_location("cs", Path("scripts/eval/cs_switch_analysis.py"))
    cs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cs)
    t = cs.run([d], ["E1"])
    assert t.loc[0, "pier_latin"] == 0.5 and t.loc[0, "n_latin"] == 2
    assert np.isfinite(t.loc[0, "pier_latin_ic_bas"])
