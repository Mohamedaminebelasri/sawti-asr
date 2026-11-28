"""Bruits ESC-50 : jamais de mélange sans bruit, SNR exact (audio synthétique)."""
import numpy as np
import pytest

from sawti_asr.augment.noise_bank import load_esc50, mix_at_snr

SR = 16000


def _parole(seconds=2.0):
    t = np.arange(int(seconds * SR)) / SR
    return (0.1 * np.sin(2 * np.pi * 220 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)


def _clip_silence_fin(son_s=1.0, silence_s=4.0, seed=0):
    """Comme beaucoup de clips ESC-50 : un peu de son, puis du silence numérique."""
    son = 0.05 * np.random.default_rng(seed).standard_normal(int(son_s * SR))
    return np.concatenate([son, np.zeros(int(silence_s * SR))]).astype(np.float32)


def _snr(mixed, parole):
    """SNR mesuré : part de parole retrouvée par projection, le reste est le bruit.

    Robuste à la normalisation de crête de mix_at_snr (qui divise tout le mélange)."""
    a = np.dot(mixed, parole) / np.dot(parole, parole)
    bruit = mixed - a * parole
    return 10 * np.log10(np.mean((a * parole) ** 2) / np.mean(bruit ** 2))


@pytest.mark.parametrize("snr_cible", [20, 10, 5, 0])
def test_clip_avec_silence_jamais_sans_bruit_et_snr_exact(snr_cible):
    parole, clip = _parole(0.8), _clip_silence_fin()
    rng = np.random.default_rng(1)
    for _ in range(200):  # l'ancienne version tombait souvent dans les 4 s de silence
        mixed = mix_at_snr(parole, clip, snr_cible, rng)
        a = np.dot(mixed, parole) / np.dot(parole, parole)
        assert np.sqrt(np.mean((mixed - a * parole) ** 2)) > 1e-4  # il y a bien du bruit
        assert abs(_snr(mixed, parole) - snr_cible) < 0.5


def test_silence_interne_evite():
    # son 0,5 s, silence 3 s, son 0,5 s : un morceau de 1 s peut tomber dans le trou
    rng = np.random.default_rng(2)
    son = lambda: 0.05 * rng.standard_normal(SR // 2)
    clip = np.concatenate([son(), np.zeros(3 * SR), son()]).astype(np.float32)
    parole = _parole(1.0)
    for _ in range(200):
        mixed = mix_at_snr(parole, clip, 10, rng)
        assert abs(_snr(mixed, parole) - 10) < 0.5


def test_clip_entierement_silencieux_erreur_claire():
    with pytest.raises(ValueError, match="Aucun morceau de bruit"):
        mix_at_snr(_parole(1.0), np.zeros(5 * SR, dtype=np.float32), 10, np.random.default_rng(0))


def test_load_esc50_retire_le_silence_et_ecarte_les_clips_vides(tmp_path):
    sf = pytest.importorskip("soundfile")
    pytest.importorskip("librosa")
    (tmp_path / "audio").mkdir()
    (tmp_path / "meta").mkdir()
    rng = np.random.default_rng(3)
    clips = {
        "5-1-A-0.wav": np.concatenate([np.zeros(SR), 0.1 * rng.standard_normal(SR), np.zeros(3 * SR)]),
        "5-2-A-0.wav": np.zeros(5 * SR),                                             # vide
        "5-3-A-0.wav": np.concatenate([0.1 * rng.standard_normal(SR // 10), np.zeros(5 * SR)]),  # 0,1 s
    }
    rows = ["filename,fold,target,category,esc10,src_file,take"]
    for name, y in clips.items():
        sf.write(tmp_path / "audio" / name, y.astype(np.float32), SR)
        rows.append(f"{name},5,0,bruit,False,1,A")
    (tmp_path / "meta" / "esc50.csv").write_text("\n".join(rows) + "\n")

    charges = load_esc50(tmp_path, folds=[5], sr=SR)
    assert [c.filename for c in charges] == ["5-1-A-0.wav"]  # vide et trop court écartés
    assert abs(len(charges[0].array) / SR - 1.0) < 0.2      # ≈ 1 s de son (marge d'une trame), sans les 4 s de silence
