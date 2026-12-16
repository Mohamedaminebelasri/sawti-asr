"""Augmentation à la volée, appliquée UNIQUEMENT au train.

Deux niveaux :
  1) signal audio (avant l'extraction des features) : vitesse, pitch, gain, puis bruit
     ESC-50 des folds d'entraînement (jamais le fold de test) à un SNR aléatoire ;
  2) features log-Mel de Whisper : SpecAugment (masques en fréquence et en temps).

Usage prévu (étape d'entraînement) :
    aug = build_augmenter(cfg, split="train")      # no-op pour tout autre split
    audio = aug.augment_audio(audio)                # dans la préparation d'un exemple
    feats = aug.spec_augment(feats, n_frames)       # après processor.feature_extractor

Réglages : configs/augment/forte.yaml (interrupteur augment.enabled).
Les paramètres réellement appliqués au dernier appel sont dans `aug.last`.
"""
from __future__ import annotations

import logging

import numpy as np

from .noise_bank import NoiseClip, esc50_fold, load_esc50, mix_at_snr

log = logging.getLogger(__name__)

HOP_LENGTH = 160  # Whisper : 1 trame log-Mel toutes les 10 ms à 16 kHz


def uses_noise(aug_cfg: dict) -> bool:
    """Vrai si la config peut ajouter du bruit (donc s'il faut charger ESC-50)."""
    if aug_cfg.get("mode") == "one_of":
        return "noise" in (aug_cfg.get("one_of") or {}).get("choices", [])
    return float((aug_cfg.get("noise") or {}).get("prob", 0.0)) > 0


class Augmenter:
    """Augmentation du train. Avec enabled=False (ou hors train), ne modifie rien."""

    def __init__(self, aug_cfg: dict, sr: int = 16000, noises: list[NoiseClip] | None = None,
                 test_fold: int = 5, max_duration_s: float = 30.0, seed: int = 42):
        self.cfg = aug_cfg or {}
        self.enabled = bool(self.cfg.get("enabled", False))
        self.sr = sr
        self.max_len = int(max_duration_s * sr)
        self.rng = np.random.default_rng(seed)
        self.last: dict = {}
        # Mode « one_of » (D055) : au plus une transformation audio par extrait.
        self.one_of = self.cfg.get("one_of") if self.cfg.get("mode") == "one_of" else None
        self._chosen: str | None = None
        # Compteurs depuis la création (ou la copie dans un processus de lecture) : extraits
        # augmentés, extraits touchés par la vitesse ou le pitch, et parmi eux ceux dont le pic
        # dépassait 1 avant correction (D053). Écrits sur disque par train/data.py.
        self.stats = {"extraits": 0, "vitesse_ou_pitch": 0, "vitesse_pitch_depasse_1": 0}

        self.noises = list(noises or [])
        bad = [c.filename for c in self.noises if esc50_fold(c.filename) == test_fold]
        if bad:  # garde-fou : le fold de test ne doit JAMAIS servir à l'entraînement
            raise ValueError(f"Bruits du fold de test {test_fold} interdits au train : {bad[:3]}")
        if self.enabled and uses_noise(self.cfg) and not self.noises:
            raise ValueError("augment.noise.prob > 0 mais aucun bruit d'entraînement chargé")

    # ---------- signal audio ----------
    def _prob(self, name: str) -> float:
        return float((self.cfg.get(name) or {}).get("prob", 0.0))

    def _choose(self) -> None:
        """Mode one_of : tire la seule transformation de cet extrait (ou aucune)."""
        self._chosen = None
        if self.one_of and self.rng.random() < float(self.one_of["prob"]):
            choices = list(self.one_of["choices"])
            self._chosen = choices[int(self.rng.integers(len(choices)))]

    def _draw(self, name: str) -> bool:
        if self.one_of:
            return name == self._chosen
        p = self._prob(name)
        return p > 0 and self.rng.random() < p

    def augment_audio(self, audio: np.ndarray) -> np.ndarray:
        """Vitesse -> pitch -> gain -> bruit, chacun avec sa probabilité. Renvoie un nouveau tableau.

        Après chaque étape qui peut faire dépasser 1 (vitesse/pitch, gain, bruit), le pic est
        ramené à 1 en divisant tout l'extrait (pas d'écrêtage)."""
        self.last = {}
        if not self.enabled:
            return audio
        self.stats["extraits"] += 1
        self._choose()
        import audiomentations as A

        y = np.asarray(audio, dtype=np.float32)

        if self._draw("speed"):
            lo, hi = self.cfg["speed"]["rate"]
            rate = float(self.rng.uniform(lo, hi))
            # Ralentir ne doit pas dépasser la fenêtre de 30 s de Whisper (texte tronqué sinon).
            if len(y) / rate <= self.max_len:
                y = A.TimeStretch(min_rate=rate, max_rate=rate,
                                  leave_length_unchanged=False, p=1.0)(y, sample_rate=self.sr)
                self.last["speed_rate"] = rate

        if self._draw("pitch"):
            lo, hi = self.cfg["pitch"]["semitones"]
            st = float(self.rng.uniform(lo, hi))
            y = A.PitchShift(min_semitones=st, max_semitones=st, p=1.0)(y, sample_rate=self.sr)
            self.last["pitch_semitones"] = st

        # Vitesse et pitch (vocodeur de phase) peuvent faire dépasser 1 : pic ramené à 1, sans
        # écrêtage, comme pour le gain et le bruit (D053). Pic d'avant noté dans aug.last.
        if "speed_rate" in self.last or "pitch_semitones" in self.last:
            peak = float(np.abs(y).max()) if len(y) else 0.0
            self.last["peak_after_speed_pitch"] = peak
            self.stats["vitesse_ou_pitch"] += 1
            if peak > 1.0:
                self.stats["vitesse_pitch_depasse_1"] += 1
                y = y / peak

        # Gain (D043) : volume aléatoire ; si le pic dépasse 1, on le ramène à 1 (pas d'écrêtage).
        if self._draw("gain"):
            lo, hi = self.cfg["gain"]["db"]
            g = float(self.rng.uniform(lo, hi))
            y = y * np.float32(10 ** (g / 20))
            peak = float(np.abs(y).max()) if len(y) else 0.0
            if peak > 1.0:
                y = y / peak
            self.last["gain_db"] = g
            self.last["peak_after_gain"] = float(np.abs(y).max()) if len(y) else 0.0

        # Le bruit vient en dernier : le SNR est calculé sur la parole déjà transformée,
        # et le bruit lui-même n'est ni accéléré ni transposé.
        if self._draw("noise"):
            lo, hi = self.cfg["noise"]["snr_db"]
            zero = float(self.cfg["noise"].get("zero_db_prob", 0.0))
            if zero > 0 and self.rng.random() < zero:
                snr = 0.0
            else:
                snr = float(self.rng.uniform(lo, hi))
            # mix_at_snr refuse les morceaux de bruit silencieux (ValueError) : on essaie
            # alors un autre clip, et on ne bloque jamais l'entraînement pour un bruit.
            for _ in range(3):
                clip = self.noises[self.rng.integers(len(self.noises))]
                try:
                    y = mix_at_snr(y, clip.array, snr, self.rng)
                except ValueError:
                    continue
                self.last.update(snr_db=snr, noise_file=clip.filename)
                break
            else:
                log.warning("Aucun bruit valable après 3 clips : extrait laissé sans bruit")

        return y.astype(np.float32)

    # ---------- features log-Mel ----------
    def spec_augment(self, features, n_frames: int | None = None):
        """SpecAugment sur des features Whisper (n_mels, T), numpy ou torch.

        Les masques en temps restent dans la partie parlée (n_frames premières trames) :
        masquer le remplissage de 30 s ne servirait à rien. Valeur de masque : 0,
        comme le masquage intégré de Whisper dans transformers.
        """
        sa = self.cfg.get("spec_augment") or {}
        if not self.enabled or not sa.get("enabled", False):
            return features
        x = features.clone() if hasattr(features, "clone") else np.array(features, copy=True)
        n_mels, total = x.shape[-2], x.shape[-1]
        T = min(total, n_frames) if n_frames else total

        masks = []
        for _ in range(int(sa.get("n_freq_masks", 0))):
            f = int(self.rng.integers(0, int(sa["freq_mask_param"]) + 1))
            f0 = int(self.rng.integers(0, max(1, n_mels - f + 1)))
            x[..., f0:f0 + f, :] = 0
            masks.append(("f", f0, f))
        t_max = min(int(sa.get("time_mask_param", 0)), int(sa.get("time_mask_max_frac", 1.0) * T))
        for _ in range(int(sa.get("n_time_masks", 0))):
            t = int(self.rng.integers(0, t_max + 1)) if t_max > 0 else 0
            t0 = int(self.rng.integers(0, max(1, T - t + 1)))
            x[..., :, t0:t0 + t] = 0
            masks.append(("t", t0, t))
        self.last["spec_masks"] = masks
        return x


def n_frames_of(n_samples: int) -> int:
    """Nombre de trames log-Mel Whisper réellement couvertes par la parole."""
    return int(np.ceil(n_samples / HOP_LENGTH))


def build_augmenter(cfg: dict, split: str, noises: list[NoiseClip] | None = None) -> Augmenter:
    """Construit l'augmenteur. Pour tout split autre que "train", renvoie un no-op.

    `cfg` : config fusionnée (base + data + augment). Les bruits sont chargés depuis
    ESC-50 (folds augment.noise.folds) sauf si `noises` est fourni (tests).
    """
    aug_cfg = dict(cfg.get("augment") or {})
    nc = cfg.get("noise") or {}
    test_fold = int(nc.get("test_fold", 5))
    if split != "train":
        aug_cfg["enabled"] = False
    if aug_cfg.get("enabled") and noises is None and uses_noise(aug_cfg):
        folds = [int(f) for f in aug_cfg["noise"]["folds"]]
        if test_fold in folds:
            raise ValueError(f"augment.noise.folds contient le fold de test {test_fold}")
        noises = load_esc50(nc["esc50_dir"], folds=folds, sr=cfg.get("sampling_rate", 16000),
                            min_rms=nc.get("min_rms", 1e-4))
        log.info("Augmentation : %d bruits ESC-50 (folds %s)", len(noises), folds)
    return Augmenter(aug_cfg, sr=cfg.get("sampling_rate", 16000), noises=noises,
                     test_fold=test_fold, max_duration_s=cfg.get("max_duration_s", 30.0),
                     seed=cfg.get("seed", 42))
