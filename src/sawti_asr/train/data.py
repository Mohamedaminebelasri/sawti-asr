"""Préparation des exemples d'entraînement à la volée (features log-Mel + étiquettes).

Les features sont calculées au moment de la lecture (`with_transform`), pas
stockées : 25 000 extraits x 80 x 3 000 flottants rempliraient le disque Kaggle.
L'augmentation (E2, E4, E5) n'est appliquée qu'au train ; la validation n'est
jamais augmentée.
"""
from __future__ import annotations

from dataclasses import dataclass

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


def make_transform(processor, augmenter=None, max_label_length: int = 448, seed: int = 42):
    """Fonction pour `Dataset.with_transform` : audio + texte -> input_features + labels."""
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
