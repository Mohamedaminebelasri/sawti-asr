"""Interface de la démo HITL (D058) : fonctions pures de demo/ui/ui_helpers.py, sans Gradio ni réseau.
Comparaison mot à mot (mots changés par l'humain après Valider) et audios d'exemple absents (boutons cachés)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo" / "ui"))
from ui_helpers import EXAMPLES, find_examples, word_diff  # noqa: E402


def test_diff_identique():
    assert word_diff(["واحد", "جوج"], ["واحد", "جوج"]) == ([False, False], [False, False])


def test_diff_substitution():
    a, b = word_diff(["غادي", "يخصنا", "نحتفظو"], ["غادي", "الطاقة", "نحتفظو"])
    assert a == [False, True, False] and b == [False, True, False]


def test_diff_ajout_et_suppression():
    a, b = word_diff(["على", "قبل", "طلعة"], ["على", "طلعة", "مزيان"])
    assert a == [False, True, False]          # « قبل » supprimé
    assert b == [False, False, True]          # « مزيان » ajouté


def test_diff_code_switching_et_ponctuation():
    # Le français en latin est comparé comme l'arabe ; casse et ponctuation ne comptent pas comme un changement.
    a, b = word_diff(["merci", "بزاف", "la", "réunion"], ["Merci,", "بزاف", "le", "réunion."])
    assert a == [False, False, True, False] and b == [False, False, True, False]


def test_diff_correction_vide():
    assert word_diff(["واحد", "جوج"], []) == ([True, True], [])
    assert word_diff([], ["واحد"]) == ([], [True])


def test_exemples_absents(tmp_path):
    assert find_examples(tmp_path / "inexistant") == {}
    assert find_examples(tmp_path) == {}       # dossier vide
    assert find_examples(None) == {} and find_examples("") == {}


def test_exemples_partiels(tmp_path):
    (tmp_path / "propre.wav").write_bytes(b"RIFF")
    (tmp_path / "cs.wav").write_bytes(b"RIFF")
    ex = find_examples(tmp_path)
    assert list(ex) == ["Propre", "Code-switching"]   # « Bruité 10 dB » caché, sans erreur
    assert all(Path(p).is_file() for p in ex.values())
    assert set(EXAMPLES) == {"Propre", "Bruité 10 dB", "Code-switching"}
