"""Démo HITL (D058) : score de confiance, calibration, ECE et base d'erreurs, sans modèle."""
import numpy as np
import pytest

from sawti_asr.hitl.calibration import T_GRID, ece, fit_temperature, nll_curve, probs_at, word_correctness
from sawti_asr.hitl.confidence import (color, group_word_indices, needs_review, sentence_score,
                                       words_with_confidence)

CCFG = {"green": 0.80, "orange": 0.50, "review_below": 0.50}


def test_groupes_de_mots_par_espace_bpe():
    assert group_word_indices(["ĠØ", "§", "ĠØ¨", "Ġbon", "jour"]) == [[0, 1], [2], [3, 4]]
    assert group_word_indices(["Ø", "Ġx"]) == [[0], [1]]  # premier jeton sans espace : premier mot


def test_mot_minimum_de_ses_jetons_et_phrase_minimum_des_mots():
    toks = ["Ġa", "b", "Ġc", "Ġ", "d"]
    dec = {0: "a", 1: "b", 2: "c", 3: " ", 4: "d"}
    words = words_with_confidence([0, 1, 2, 3, 4], [0.9, 0.4, 0.95, 0.7, 0.99], toks,
                                  lambda ids: "".join(dec[i] for i in ids))
    assert [w["word"] for w in words] == ["ab", "c", "d"]
    assert [w["confidence"] for w in words] == [0.4, 0.95, 0.7]  # « Ġ » seul passe au mot suivant
    assert sentence_score(words) == 0.4
    assert sentence_score([]) == 0.0


def test_couleurs_et_decision():
    assert [color(c, CCFG) for c in (0.80, 0.79, 0.50, 0.49)] == ["vert", "orange", "orange", "rouge"]
    assert needs_review(0.49, [], CCFG) and not needs_review(0.50, [], CCFG)
    assert needs_review(0.99, [{"type": "latin", "detail": "x"}], CCFG)


def test_ece():
    assert ece([0.9] * 10, [1] * 9 + [0]) == pytest.approx(0.0)
    assert ece([1.0, 1.0], [0, 0]) == pytest.approx(1.0)
    assert ece([0.25, 0.75], [0, 1], n_bins=2) == pytest.approx(0.25)


def test_temperature_retrouvee_sur_des_logits_simules():
    import torch

    from sawti_asr.hitl.calibration import lse_on_grid

    rng = np.random.default_rng(0)
    true_t, n, v = 1.6, 3000, 20
    logits = rng.normal(0, 3, size=(n, v))
    p = np.exp(logits / true_t)
    p /= p.sum(1, keepdims=True)
    targets = np.array([rng.choice(v, p=row) for row in p])
    lse = lse_on_grid(torch.tensor(logits, dtype=torch.float64))
    z = logits[np.arange(n), targets]
    t = fit_temperature(nll_curve(lse, z))
    assert abs(t - true_t) < 0.15
    i1 = int(np.where(T_GRID == 1.0)[0][0])
    exact = np.exp(z - lse[:, i1])
    assert np.allclose(probs_at(lse, z, 1.0), exact, atol=1e-6)


def test_mots_justes_par_alignement():
    assert word_correctness(["غادي", "يخصنا", "على"], "غادي خاصنا على") == [True, False, True]
    assert word_correctness(["Bonjour,", "!"], "bonjour") == [True, None]  # normalisation, ponctuation exclue
    assert word_correctness(["x"], "") == [False]


def test_base_sqlite_et_wer_de_correction(tmp_path):
    from sawti_asr.hitl import db

    path = tmp_path / "hitl.sqlite"
    row = db.save(path, "sawti-whisper-base-e4c v1", "abc", "غادي يخصنا", 0.42,
                  [{"type": "latin", "detail": "x"}], "غادي خاصنا")
    assert row["wer"] == pytest.approx(0.5) and row["id"] == 1
    assert db.count(path) == 1
    assert db.correction_wer("a b", "") is None


def test_historique_plus_recent_d_abord_et_limite(tmp_path):
    from sawti_asr.hitl import db

    path = tmp_path / "hitl.sqlite"
    assert db.history(path) == []  # base absente : vide, sans la créer
    assert not path.exists()
    for i in range(25):
        db.save(path, "m v1", f"h{i}", f"texte {i}", 0.1 * (i % 10), [{"type": "latin", "detail": "x"}] if i % 2 else [],
                f"texte {i}")
    rows = db.history(path)
    assert len(rows) == 20 and rows[0]["id"] == 25 and rows[-1]["id"] == 6  # 20 dernières, plus récente d'abord
    assert rows[0]["alerts"] == [] and rows[1]["alerts"] == [{"type": "latin", "detail": "x"}]  # JSON relu
    assert set(rows[0]) == {"id", "date", "model_version", "audio_sha256", "model_text", "score", "alerts",
                            "corrected_text", "wer"}
    assert len(db.history(path, 3)) == 3 and db.count(path) == 25  # lecture seule : rien d'ajouté
