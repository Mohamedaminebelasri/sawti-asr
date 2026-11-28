"""Filtre Arabizi : seul test_moulsot est filtré parmi les jeux de test."""
import pytest

datasets = pytest.importorskip("datasets")

from sawti_asr.data.prepare import _drop_latin_only_test  # noqa: E402

TEXTES = ["كيداير لاباس", "kidayr labas", "غادي نمشي للـ réunion", "salut cava"]


def _jeux():
    ds = datasets.Dataset.from_dict({"text": TEXTES})
    return {"test_moulsot": ds, "test_clean_doda": ds, "test_casablanca_all": ds}


def test_drop_latin_only_test_filtre_seulement_test_moulsot():
    dd = _jeux()
    _drop_latin_only_test(dd, {"drop_latin_only_test": True})
    assert dd["test_moulsot"]["text"] == ["كيداير لاباس", "غادي نمشي للـ réunion"]
    assert len(dd["test_clean_doda"]) == 4
    assert len(dd["test_casablanca_all"]) == 4


def test_drop_latin_only_test_desactive():
    dd = _jeux()
    _drop_latin_only_test(dd, {"drop_latin_only_test": False})
    assert len(dd["test_moulsot"]) == 4
    _drop_latin_only_test(dd, {})
    assert len(dd["test_moulsot"]) == 4


# ---- Transcriptions décalées (drop_misaligned_train) ----
from sawti_asr.config import load_config  # noqa: E402
from sawti_asr.data.prepare import _drop_misaligned, build_dataset, is_misaligned  # noqa: E402

M = load_config("configs/base.yaml", "configs/data.yaml")["misaligned"]
LONG = " ".join(["كلمة"] * 12)


def test_seuils_lus_dans_la_config():
    assert set(M) == {"short_audio_s", "min_words_short_audio", "long_audio_s", "max_words_long_audio"}


def test_is_misaligned():
    assert is_misaligned(LONG, 1.5, M)                # 12 mots en 1,5 s
    assert is_misaligned("واخا", 9.0, M)              # 1 mot en 9 s
    assert not is_misaligned(LONG, 4.0, M)            # 12 mots en 4 s : normal
    assert not is_misaligned("واخا", 1.0, M)          # 1 mot en 1 s : normal
    seuils = dict(M, min_words_short_audio=20)        # les seuils viennent bien de la config
    assert not is_misaligned(LONG, 1.5, seuils)


def _ds():
    return datasets.Dataset.from_dict({"text": [LONG, "واخا", "كيداير لاباس"], "duration": [1.5, 9.0, 2.0]})


def test_drop_misaligned_filtre():
    assert _drop_misaligned(_ds(), "train", M)["text"] == ["كيداير لاباس"]


def test_build_dataset_ne_filtre_jamais_les_tests(monkeypatch):
    import sawti_asr.data.prepare as prep

    fake = {"train": _ds(), "validation": _ds(), "test": _ds()}
    monkeypatch.setattr(prep, "prepare_doda", lambda cfg: dict(fake))
    cfg = load_config("configs/base.yaml", "configs/data.yaml")
    cfg["drop_misaligned_train"] = True
    dd = build_dataset(cfg, use_moulsot=False, use_casablanca=False)
    assert len(dd["train"]) == 1 and len(dd["validation"]) == 1
    assert len(dd["test_clean_doda"]) == 3            # le test garde les 3, même décalés
