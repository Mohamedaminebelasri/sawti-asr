"""Banque de bruits ESC-50 et mélange parole + bruit à un SNR donné.

Les folds 1-4 servent à l'augmentation (entraînement), le fold de test (5 par
défaut) sert uniquement à construire le jeu de test bruité : aucune fuite.

Beaucoup de clips ESC-50 commencent ou finissent par du silence numérique (le son
dure moins que les 5 s du clip). Un morceau de bruit tiré dans ce silence donnait
un mélange SANS bruit (337 extraits sur 8 000 dans les jeux de test bruités).
D'où deux garde-fous : le silence de début et de fin est retiré au chargement, et
mix_at_snr refuse un morceau de bruit trop faible et en tire un autre.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class NoiseClip:
    array: np.ndarray
    category: str
    filename: str


def esc50_fold(filename: str) -> int:
    """Fold d'un fichier ESC-50 : le nom commence par lui (« 5-9032-A-0.wav » -> 5)."""
    return int(Path(filename).name.split("-", 1)[0])


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def load_esc50(esc50_dir: str | Path, folds: list[int], sr: int = 16000,
               min_rms: float = 1e-4, top_db: float = 60.0,
               min_duration_s: float = 0.5) -> list[NoiseClip]:
    """Charge les clips ESC-50 des `folds`, sans le silence de début et de fin.

    Un clip est écarté si, après découpage, il dure moins de `min_duration_s`
    ou si son énergie (RMS) reste sous `min_rms`.
    """
    import librosa
    import pandas as pd

    root = Path(esc50_dir)
    meta = pd.read_csv(root / "meta" / "esc50.csv")
    meta = meta[meta["fold"].isin(folds)]
    clips, ecartes = [], 0
    for _, r in meta.iterrows():
        y, _ = librosa.load(root / "audio" / r["filename"], sr=sr, mono=True)
        # Retire le silence au début et à la fin (sous top_db dB du maximum du clip).
        y, _ = librosa.effects.trim(y, top_db=top_db)
        if len(y) < min_duration_s * sr or _rms(y) < min_rms:
            ecartes += 1  # trop court ou quasi silencieux après découpage
            continue
        clips.append(NoiseClip(y.astype(np.float32), r["category"], r["filename"]))
    if not clips:
        raise RuntimeError(f"Aucun bruit chargé depuis {root} pour les folds {folds} "
                           f"({ecartes} clips écartés : trop courts ou trop faibles)")
    return clips


def mix_at_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float,
               rng: np.random.Generator, min_rms: float = 1e-4,
               min_rel_rms: float = 0.1, max_tries: int = 20) -> np.ndarray:
    """Ajoute `noise` à `speech` pour obtenir un SNR de `snr_db` décibels.

    Le morceau de bruit (de la longueur de la phrase) est tiré au hasard dans le
    clip. S'il est trop faible (RMS < min_rms, ou < min_rel_rms × RMS du clip
    entier, signe d'un silence interne), on en tire un autre, au plus `max_tries`
    fois ; si aucun tirage ne convient, on tire directement parmi TOUTES les
    positions valables du clip. S'il n'y en a aucune : ValueError. On ne renvoie
    donc jamais un mélange sans bruit.
    """
    speech = speech.astype(np.float32)
    n = len(speech)
    noise = np.asarray(noise, dtype=np.float32)
    if len(noise) < n:  # on répète le bruit s'il est plus court que la phrase
        noise = np.tile(noise, int(np.ceil(n / len(noise))))
    seuil = max(min_rms, min_rel_rms * _rms(noise))

    for _ in range(max_tries):
        start = int(rng.integers(0, len(noise) - n + 1))
        if _rms(noise[start:start + n]) >= seuil:
            break
    else:
        # Dernier recours (clip très silencieux) : énergie de chaque position par somme cumulée.
        cumul = np.concatenate([[0.0], np.cumsum(np.square(noise, dtype=np.float64))])
        energie = (cumul[n:] - cumul[:-n]) / n
        valables = np.flatnonzero(energie >= seuil ** 2)
        if len(valables) == 0:
            raise ValueError(
                f"Aucun morceau de bruit assez fort dans ce clip (seuil RMS {seuil:.2e}, "
                f"RMS du clip {_rms(noise):.2e}) : clip trop silencieux ?")
        start = int(rng.choice(valables))
    segment = noise[start:start + n]

    p_speech = np.mean(speech ** 2) + 1e-10
    p_noise = float(np.mean(segment ** 2))  # > 0 garanti par le seuil ci-dessus
    scale = np.sqrt(p_speech / (p_noise * 10 ** (snr_db / 10)))
    mixed = speech + scale * segment
    peak = np.abs(mixed).max()
    if peak > 1.0:  # évite la saturation sans changer le SNR
        mixed = mixed / peak
    return mixed.astype(np.float32)
