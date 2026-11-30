"""Préparation des exemples d'entraînement à la volée (features log-Mel + étiquettes).

Les features sont calculées au moment de la lecture (`with_transform`), pas
stockées : 25 000 extraits x 80 x 3 000 flottants rempliraient le disque Kaggle.
L'augmentation (E2, E4, E5) n'est appliquée qu'au train ; la validation n'est
jamais augmentée.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..augment.augmenter import n_frames_of

SR = 16000


def _reseed_for_worker(augmenter, seed: int) -> None:
    """Chaque processus de lecture reçoit une copie de l'augmenteur : sans nouvelle
    graine, tous les processus tireraient les mêmes augmentations.

    Graine = (seed, graine torch du processus). torch donne à chaque processus une graine
    nouvelle à CHAQUE époque (base tirée par le processus principal) et différente par
    processus : les augmentations changent d'une époque à l'autre et entre processus,
    et restent reproductibles avec la graine du Trainer. (Avant : seed + 1000 x (id + 1),
    la même à chaque époque quand les processus sont recréés.)
    """
    try:
        from torch.utils.data import get_worker_info
    except ImportError:
        return
    info = get_worker_info()
    if info is not None and getattr(augmenter, "_worker_seed", None) != info.seed:
        augmenter.rng = np.random.default_rng([int(seed), int(info.seed)])
        augmenter._worker_seed = info.seed


def write_augment_stats(augmenter, stats_dir) -> None:
    """Compteurs de l'augmenteur de CE processus dans <stats_dir>/<pid>_<graine>.json (D053).

    Chaque processus de lecture (recréé à chaque époque) écrit son propre fichier ;
    read_augment_stats en fait la somme à la fin de l'entraînement.
    """
    d = Path(stats_dir)
    d.mkdir(parents=True, exist_ok=True)
    name = f"{os.getpid()}_{getattr(augmenter, '_worker_seed', 'principal')}.json"
    tmp = d / (name + ".tmp")
    tmp.write_text(json.dumps(augmenter.stats), encoding="utf-8")
    os.replace(tmp, d / name)  # écriture atomique : jamais de fichier à moitié écrit


def read_augment_stats(stats_dir) -> dict:
    """Somme des compteurs de tous les processus (toutes époques et sessions comprises)."""
    total: dict = {}
    d = Path(stats_dir)
    for f in sorted(d.glob("*.json")) if d.is_dir() else []:
        for k, v in json.loads(f.read_text(encoding="utf-8")).items():
            total[k] = total.get(k, 0) + int(v)
    return total


def make_transform(processor, augmenter=None, max_label_length: int = 448, seed: int = 42,
                   stats_dir=None):
    """Fonction pour `Dataset.with_transform` : audio + texte -> input_features + labels.

    `stats_dir` : si donné (avec augmentation), les compteurs de l'augmenteur y sont écrits
    après chaque appel (D053 : pics au-dessus de 1 après la vitesse et le pitch).
    """
    fe, tok = processor.feature_extractor, processor.tokenizer
    use_aug = augmenter is not None and augmenter.enabled

    def transform(batch):
        feats, labels = [], []
        for audio, text in zip(batch["audio"], batch["text"]):
            y = np.asarray(audio["array"], dtype=np.float32)
            if use_aug:
                _reseed_for_worker(augmenter, seed)
                y = augmenter.augment_audio(y)
            f = fe(y, sampling_rate=SR, return_tensors="np").input_features[0]
            if use_aug:
                f = augmenter.spec_augment(f, n_frames_of(len(y)))
            feats.append(f)
            labels.append(tok(text, truncation=True, max_length=max_label_length).input_ids)
        if use_aug and stats_dir is not None:
            write_augment_stats(augmenter, stats_dir)
        return {"input_features": feats, "labels": labels}

    return transform


@dataclass
class SpeechCollator:
    """Regroupe des exemples : features empilées, étiquettes complétées par -100."""

    processor: object
    decoder_start_token_id: int

    def __call__(self, features):
        batch = self.processor.feature_extractor.pad(
            [{"input_features": f["input_features"]} for f in features], return_tensors="pt")
        lab = self.processor.tokenizer.pad(
            [{"input_ids": f["labels"]} for f in features], return_tensors="pt")
        labels = lab["input_ids"].masked_fill(lab["attention_mask"].ne(1), -100)
        # Le modèle ajoute lui-même <|startoftranscript|> en tête du décodeur.
        if (labels[:, 0] == self.decoder_start_token_id).all().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch
