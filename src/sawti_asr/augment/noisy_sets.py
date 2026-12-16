"""Jeux bruités figés : test bruité (fold 5) et validation bruitée (folds 1-4).

Chaque phrase d'un jeu propre est mélangée à un bruit ESC-50, à chaque SNR
(20/10/5/0 dB), avec une graine fixe : les jeux sont identiques d'une session à
l'autre. Ils ne sont pas stockés sur le Hub : scripts/data/fetch_data.py les reconstruit.

  test       : test_clean_doda + bruits du fold de test (5)  -> paths.noisy_test
  validation : validation      + bruits des folds 1-4        -> paths.noisy_validation
               (JAMAIS le fold de test : il doit rester inconnu jusqu'au test)
"""
from __future__ import annotations

import logging

import numpy as np

from .noise_bank import NoiseClip, esc50_fold, load_esc50, mix_at_snr

log = logging.getLogger(__name__)

NOISY_SETS = ("test", "validation")


def spec(cfg: dict, which: str) -> dict:
    """Source, folds de bruit, graine et dossier de sortie d'un jeu bruité."""
    nc = cfg["noise"]
    test_fold = int(nc["test_fold"])
    if which == "test":
        return {"source": nc["noisy_source"], "folds": [test_fold], "seed": cfg["seed"],
                "path": cfg["paths"]["noisy_test"]}
    if which == "validation":
        folds = [int(f) for f in nc["validation_folds"]]
        if test_fold in folds:
            raise ValueError(f"noise.validation_folds contient le fold de test {test_fold}")
        return {"source": nc["validation_source"], "folds": folds,
                "seed": cfg["seed"] + int(nc["validation_seed_offset"]),
                "path": cfg["paths"]["noisy_validation"]}
    raise ValueError(f"Jeu bruité inconnu : {which} (attendu : {NOISY_SETS})")


def make_noisy(clean, noises: list[NoiseClip], folds: list[int], snrs_db: list[float],
               seed: int, sr: int = 16000):
    """Mélange chaque phrase de `clean` à un bruit de `noises`, à chaque SNR.

    Garde-fou : tout bruit hors de `folds` (par exemple le fold 5 pour la
    validation) déclenche une erreur avant le moindre mélange.
    """
    from datasets import Audio, Dataset, DatasetDict, Features, Value

    hors = sorted({c.filename for c in noises if esc50_fold(c.filename) not in folds})
    if hors:
        raise ValueError(f"Bruits hors des folds {folds} : {hors[:3]}")
    feats = Features({
        "audio": Audio(sampling_rate=sr), "text": Value("string"),
        "snr_db": Value("float32"), "noise_category": Value("string"),
        "noise_file": Value("string"),
    })

    def gen(snr):
        rng = np.random.default_rng(seed + int(snr))
        for ex in clean:
            noise = noises[rng.integers(len(noises))]
            mixed = mix_at_snr(np.asarray(ex["audio"]["array"]), noise.array, snr, rng)
            yield {"audio": {"array": mixed, "sampling_rate": sr}, "text": ex["text"],
                   "snr_db": float(snr), "noise_category": noise.category,
                   "noise_file": noise.filename}

    return DatasetDict({
        f"snr_{int(s)}": Dataset.from_generator(gen, features=feats, gen_kwargs={"snr": s})
        for s in snrs_db
    })


def build_noisy(cfg: dict, which: str, clean=None, noises: list[NoiseClip] | None = None):
    """Construit le jeu bruité `which` ("test" ou "validation") sans l'enregistrer.

    `clean` et `noises` sont lus depuis data/processed et ESC-50 s'ils ne sont pas
    fournis (les tests en fournissent des faux).
    """
    s, nc, sr = spec(cfg, which), cfg["noise"], cfg["sampling_rate"]
    if clean is None:
        from datasets import load_from_disk
        clean = load_from_disk(cfg["paths"]["processed"])[s["source"]]
    if noises is None:
        noises = load_esc50(nc["esc50_dir"], folds=s["folds"], sr=sr, min_rms=nc["min_rms"])
    log.info("%s bruité : %d phrases de %s, %d bruits (folds %s)",
             which, len(clean), s["source"], len(noises), s["folds"])
    return make_noisy(clean, noises, s["folds"], nc["snrs_db"], s["seed"], sr)
