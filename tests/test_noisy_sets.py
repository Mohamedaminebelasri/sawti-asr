"""Jeux bruités : la validation bruitée n'utilise jamais le fold de test (5)."""
import numpy as np
import pytest

datasets = pytest.importorskip("datasets")

from sawti_asr.augment.noise_bank import NoiseClip, esc50_fold  # noqa: E402
from sawti_asr.augment.noisy_sets import build_noisy, spec  # noqa: E402
from sawti_asr.config import load_config  # noqa: E402

SR = 16000


def _cfg():
    return load_config("configs/base.yaml", "configs/data.yaml")


def _clean(n=6):
    rng = np.random.default_rng(0)
    return datasets.Dataset.from_dict({
        "audio": [{"array": (0.1 * np.sin(np.arange(SR) / (5 + i))).astype(np.float32),
                   "sampling_rate": SR} for i in range(n)],
        "text": [f"جملة {i}" for i in range(n)],
    }).cast_column("audio", datasets.Audio(sampling_rate=SR))


def _noises(folds):
    rng = np.random.default_rng(1)
    return [NoiseClip((0.05 * rng.standard_normal(2 * SR)).astype(np.float32), "bruit", f"{f}-{i}-A-0.wav")
            for f in folds for i in range(2)]


def test_spec_validation_sans_fold_de_test():
    cfg = _cfg()
    s = spec(cfg, "validation")
    assert cfg["noise"]["test_fold"] not in s["folds"]
    assert s["source"] == "validation" and s["seed"] != spec(cfg, "test")["seed"]
    cfg["noise"]["validation_folds"] = [1, 5]
    with pytest.raises(ValueError):
        spec(cfg, "validation")


def test_validation_bruitee_jamais_fold_5():
    cfg = _cfg()
    dd = build_noisy(cfg, "validation", clean=_clean(), noises=_noises([1, 2, 3, 4]))
    assert sorted(dd) == sorted(f"snr_{int(s)}" for s in cfg["noise"]["snrs_db"])
    for k, ds in dd.items():
        assert len(ds) == 6
        assert {esc50_fold(f) for f in ds["noise_file"]} <= {1, 2, 3, 4}


def test_validation_bruitee_refuse_un_bruit_du_fold_5():
    with pytest.raises(ValueError, match="hors des folds"):
        build_noisy(_cfg(), "validation", clean=_clean(), noises=_noises([1, 5]))


def test_snr_et_graine_fixe():
    cfg = _cfg()
    a = build_noisy(cfg, "validation", clean=_clean(), noises=_noises([1, 2, 3, 4]))
    b = build_noisy(cfg, "validation", clean=_clean(), noises=_noises([1, 2, 3, 4]))
    propre = _clean()
    for k in a:
        assert a[k]["noise_file"] == b[k]["noise_file"]  # mêmes tirages à chaque fois
        x = np.asarray(a[k][0]["audio"]["array"]); p = np.asarray(propre[0]["audio"]["array"])
        g = np.dot(x, p) / np.dot(p, p)
        snr = 10 * np.log10(np.mean((g * p) ** 2) / np.mean((x - g * p) ** 2))
        assert abs(snr - a[k][0]["snr_db"]) < 0.5
