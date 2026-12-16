"""Augmentation du train : audio synthétique, ni GPU ni téléchargement."""
import numpy as np
import pytest

pytest.importorskip("audiomentations")

from sawti_asr.augment.augmenter import Augmenter, build_augmenter, esc50_fold  # noqa: E402
from sawti_asr.augment.noise_bank import NoiseClip, load_esc50  # noqa: E402
from sawti_asr.config import load_config  # noqa: E402

SR = 16000


def _speech(seconds=2.0, seed=0):
    """Pseudo-parole : sinusoïdes modulées, amplitude raisonnable."""
    t = np.arange(int(seconds * SR)) / SR
    rng = np.random.default_rng(seed)
    y = sum(np.sin(2 * np.pi * f * t) for f in rng.uniform(150, 1200, 4))
    return (0.1 * y * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)


def _noises(folds=(1, 2, 3, 4), per_fold=3):
    rng = np.random.default_rng(1)
    return [NoiseClip((0.05 * rng.standard_normal(SR * 5)).astype(np.float32), "bruit",
                      f"{f}-{1000 + i}-A-0.wav") for f in folds for i in range(per_fold)]


def _cfg(**probs):
    cfg = load_config("configs/base.yaml", "configs/data.yaml", "configs/augment/forte.yaml")
    for name in ("speed", "pitch", "gain", "noise"):
        cfg["augment"][name]["prob"] = probs.get(name, 0.0)
    return cfg


def test_config_charge_et_folds_sans_fold_de_test():
    cfg = load_config("configs/base.yaml", "configs/data.yaml", "configs/augment/forte.yaml")
    assert cfg["noise"]["test_fold"] not in cfg["augment"]["noise"]["folds"]


def test_duree_coherente_avec_la_vitesse():
    cfg = _cfg(speed=1.0, pitch=1.0)
    aug = build_augmenter(cfg, "train", noises=_noises())
    x = _speech(2.0)
    for _ in range(5):
        y = aug.augment_audio(x)
        rate = aug.last["speed_rate"]
        assert 0.9 <= rate <= 1.1
        assert "pitch_semitones" in aug.last
        assert abs(len(y) - len(x) / rate) <= 0.02 * len(x)  # ±2 %
        assert np.isfinite(y).all() and np.abs(y).max() <= 1.0


def test_pitch_seul_garde_la_duree():
    aug = build_augmenter(_cfg(pitch=1.0), "train", noises=_noises())
    x = _speech(1.5)
    y = aug.augment_audio(x)
    assert len(y) == len(x)


def test_snr_proche_de_la_cible():
    aug = build_augmenter(_cfg(noise=1.0), "train", noises=_noises())
    x = _speech(2.0)
    for _ in range(10):
        y = aug.augment_audio(x)
        cible = aug.last["snr_db"]
        assert 0 <= cible <= 20
        bruit = y - x  # pas de normalisation ici : le mélange reste sous 1
        mesure = 10 * np.log10(np.mean(x ** 2) / np.mean(bruit ** 2))
        assert abs(mesure - cible) < 0.5


def test_fold_5_jamais_utilise(tmp_path):
    # Faux ESC-50 sur disque : 2 fichiers par fold 1 à 5.
    sf = pytest.importorskip("soundfile")
    pytest.importorskip("librosa")
    (tmp_path / "audio").mkdir()
    (tmp_path / "meta").mkdir()
    rows = ["filename,fold,target,category,esc10,src_file,take"]
    rng = np.random.default_rng(2)
    for fold in range(1, 6):
        for i in range(2):
            name = f"{fold}-{100 + i}-A-0.wav"
            sf.write(tmp_path / "audio" / name, 0.1 * rng.standard_normal(SR), SR)
            rows.append(f"{name},{fold},0,bruit,False,{100 + i},A")
    (tmp_path / "meta" / "esc50.csv").write_text("\n".join(rows) + "\n")

    cfg = _cfg(noise=1.0)
    cfg["noise"]["esc50_dir"] = str(tmp_path)
    aug = build_augmenter(cfg, "train")
    assert {esc50_fold(c.filename) for c in aug.noises} == {1, 2, 3, 4}
    for _ in range(50):
        aug.augment_audio(_speech(0.5))
        assert esc50_fold(aug.last["noise_file"]) != 5

    # Garde-fous : fold 5 dans la config, ou bruit du fold 5 fourni directement.
    cfg["augment"]["noise"]["folds"] = [1, 5]
    with pytest.raises(ValueError):
        build_augmenter(cfg, "train")
    with pytest.raises(ValueError):
        Augmenter(cfg["augment"], noises=load_esc50(tmp_path, folds=[5]), test_fold=5)


def test_enabled_false_ne_modifie_rien():
    cfg = _cfg(speed=1.0, pitch=1.0, noise=1.0)
    cfg["augment"]["enabled"] = False
    aug = build_augmenter(cfg, "train", noises=_noises())
    x = _speech(1.0)
    assert np.array_equal(aug.augment_audio(x), x)
    feats = np.random.default_rng(3).standard_normal((80, 3000)).astype(np.float32)
    assert np.array_equal(aug.spec_augment(feats, 100), feats)


def test_hors_train_ne_modifie_rien():
    cfg = _cfg(speed=1.0, pitch=1.0, noise=1.0)
    x = _speech(1.0)
    feats = np.ones((80, 3000), dtype=np.float32)
    for split in ("validation", "test_clean_doda", "test_moulsot"):
        aug = build_augmenter(cfg, split, noises=_noises())
        assert np.array_equal(aug.augment_audio(x), x)
        assert np.array_equal(aug.spec_augment(feats, 100), feats)


def test_spec_augment_masque_dans_la_partie_parlee():
    aug = build_augmenter(_cfg(), "train", noises=_noises())
    feats = np.ones((80, 3000), dtype=np.float32)
    out = aug.spec_augment(feats, n_frames=200)
    assert feats.min() == 1.0  # l'entrée n'est pas modifiée
    assert out.shape == feats.shape
    assert (out[:, 200:] == 1.0).sum() >= (out.shape[0] - 2 * 27) * 2800  # remplissage intact hors masques fréquence
    for kind, start, width in aug.last["spec_masks"]:
        if kind == "t":
            assert width <= 20 and start + width <= 200  # 10 % de 200 trames
        else:
            assert width <= 27 and start + width <= 80


def test_spec_augment_torch():
    torch = pytest.importorskip("torch")
    aug = build_augmenter(_cfg(), "train", noises=_noises())
    feats = torch.ones(1, 80, 3000)
    out = aug.spec_augment(feats, n_frames=300)
    assert out.shape == feats.shape and feats.min().item() == 1.0


def test_gain_dans_la_plage_et_sans_ecretage():
    cfg = _cfg(gain=1.0)
    assert cfg["augment"]["gain"]["db"] == [-20, 6]
    aug = build_augmenter(cfg, split="train", noises=_noises())
    x = _speech()
    for _ in range(30):
        y = aug.augment_audio(x)
        g = aug.last["gain_db"]
        assert -20 <= g <= 6 and len(y) == len(x)
        assert np.abs(y).max() <= 1.0 + 1e-6                 # jamais d'écrêtage
        attendu = x * 10 ** (g / 20)
        if np.abs(attendu).max() <= 1.0:
            assert np.allclose(y, attendu, atol=1e-5)
    fort = (0.9 * x / np.abs(x).max()).astype(np.float32)   # +6 dB ferait dépasser 1
    for _ in range(30):
        assert np.abs(aug.augment_audio(fort)).max() <= 1.0 + 1e-6


def test_gain_jamais_hors_train():
    aug = build_augmenter(_cfg(gain=1.0), split="validation", noises=_noises())
    x = _speech()
    assert np.array_equal(aug.augment_audio(x), x)



def test_pic_ramene_a_1_apres_vitesse_et_pitch(monkeypatch):
    """Vitesse et pitch peuvent faire dépasser 1 : le pic est ramené à 1 sans écrêtage (D053)."""
    import audiomentations

    class Amplifie:  # simule un vocodeur de phase qui dépasse la pleine échelle
        def __init__(self, **kw):
            pass

        def __call__(self, y, sample_rate):
            return 3.0 * y

    monkeypatch.setattr(audiomentations, "PitchShift", Amplifie)
    aug = build_augmenter(_cfg(pitch=1.0), "train", noises=_noises())
    x = _speech(1.0)
    x = x / np.abs(x).max() * 0.9                     # pic 0,9 avant, 2,7 après le « pitch »
    y = aug.augment_audio(x)
    assert aug.last["peak_after_speed_pitch"] == pytest.approx(2.7, rel=1e-5)
    assert np.abs(y).max() == pytest.approx(1.0, rel=1e-6)
    np.testing.assert_allclose(y, 3.0 * x / 2.7, rtol=1e-5, atol=1e-7)  # forme gardée, pas d'écrêtage


def test_pic_inchange_si_vitesse_et_pitch_restent_sous_1():
    aug = build_augmenter(_cfg(speed=1.0, pitch=1.0), "train", noises=_noises())
    for _ in range(5):
        y = aug.augment_audio(_speech(1.0))
        assert aug.last["peak_after_speed_pitch"] <= 1.0 and np.abs(y).max() <= 1.0
    aug = build_augmenter(_cfg(gain=1.0), "train", noises=_noises())
    aug.augment_audio(_speech(1.0))
    assert "peak_after_speed_pitch" not in aug.last   # ni vitesse ni pitch : rien à mesurer


def test_compteurs_ecrits_et_additionnes(tmp_path, monkeypatch):
    """Pics au-dessus de 1 après vitesse/pitch comptés par processus, puis additionnés (D053)."""
    import audiomentations

    from sawti_asr.train.data import read_augment_stats, write_augment_stats

    class Amplifie:
        def __init__(self, **kw):
            pass

        def __call__(self, y, sample_rate):
            return 3.0 * y

    monkeypatch.setattr(audiomentations, "PitchShift", Amplifie)
    aug = build_augmenter(_cfg(pitch=1.0), "train", noises=_noises())
    x = _speech(1.0)
    aug.augment_audio(0.2 * x / np.abs(x).max())        # pic 0,6 après pitch : pas de dépassement
    aug.augment_audio(0.9 * x / np.abs(x).max())        # pic 2,7 : dépassement corrigé
    assert aug.stats == {"extraits": 2, "vitesse_ou_pitch": 2, "vitesse_pitch_depasse_1": 1}
    write_augment_stats(aug, tmp_path)
    aug._worker_seed = 123                               # un autre processus (autre époque)
    write_augment_stats(aug, tmp_path)
    assert len(list(tmp_path.glob("*.json"))) == 2 and not list(tmp_path.glob("*.tmp"))
    assert read_augment_stats(tmp_path) == {"extraits": 4, "vitesse_ou_pitch": 4, "vitesse_pitch_depasse_1": 2}
    assert read_augment_stats(tmp_path / "absent") == {}


# ------------------------------------------------------------------ augmentation douce (D055)
def _douce():
    return load_config("configs/base.yaml", "configs/data.yaml", "configs/augment/douce.yaml")


def test_augmentation_douce_une_seule_transformation():
    cfg = _douce()
    aug = build_augmenter(cfg, "train", noises=_noises())
    x, n = _speech(0.5), 3000
    compte = {"speed_rate": 0, "gain_db": 0, "snr_db": 0}
    snr = []
    for _ in range(n):
        y = aug.augment_audio(x)
        faits = [k for k in compte if k in aug.last]
        assert len(faits) <= 1 and "pitch_semitones" not in aug.last      # au plus une, jamais de pitch
        assert np.abs(y).max() <= 1.0 + 1e-6
        for k in faits:
            compte[k] += 1
        if not faits:
            np.testing.assert_array_equal(y, x)
        if "snr_db" in aug.last:
            snr.append(aug.last["snr_db"])
            assert esc50_fold(aug.last["noise_file"]) in (1, 2, 3, 4)
        if "gain_db" in aug.last:
            assert -6 <= aug.last["gain_db"] <= 6
        if "speed_rate" in aug.last:
            assert 0.9 <= aug.last["speed_rate"] <= 1.1
    assert sum(compte.values()) / n == pytest.approx(0.3, abs=0.03)       # probabilité totale
    for v in compte.values():
        assert v / n == pytest.approx(0.1, abs=0.02)                       # parts égales
    snr = np.array(snr)
    assert np.all((snr == 0) | ((snr >= 5) & (snr <= 20)))
    assert np.mean(snr == 0) == pytest.approx(0.1, abs=0.06)


def test_augmentation_douce_spec_augment_reduit_et_train_seul():
    cfg = _douce()
    aug = build_augmenter(cfg, "train", noises=_noises())
    for _ in range(20):
        aug.augment_audio(_speech(0.5))
        aug.spec_augment(np.ones((80, 3000), np.float32), 50)
        types = [m[0] for m in aug.last["spec_masks"]]
        assert types == ["f", "t"] and aug.last["spec_masks"][0][2] <= 15
    for split in ("validation", "test"):
        a = build_augmenter(cfg, split, noises=_noises())
        x = _speech(0.5)
        assert not a.enabled and a.augment_audio(x) is x
    assert cfg["augment"]["noise"]["folds"] == [1, 2, 3, 4] and cfg["noise"]["test_fold"] == 5
    with pytest.raises(ValueError):                                        # ESC-50 obligatoire
        Augmenter(cfg["augment"], noises=[])
