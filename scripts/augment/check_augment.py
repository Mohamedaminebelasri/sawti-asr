"""Court test de l'augmentation avant E2 et E4 (D053), sur Kaggle, en mode essai.

  python scripts/augment/check_augment.py --samples 300 --steps 30 --e4-lr 1e-3

Ne touche ni aux données ni aux jeux de test ; rien dans le Model Registry, aucun run MLflow.
  A. l'augmentation tourne sans erreur sur de vrais extraits du train : part des extraits
     touchés par chaque étape (vitesse, pitch, gain, bruit ESC-50, SpecAugment), plis de bruit
     utilisés (jamais le 5), pic après le gain (jamais au-dessus de 1) et pic final ;
  B. hasard : avec 2 processus de lecture recréés à chaque époque (comme le Trainer), les
     features d'un même extrait diffèrent d'une époque à l'autre et entre processus ;
  C. validation et test non augmentés : transformation de la validation identique aux
     features brutes ; build_augmenter hors train = aucune modification ;
  D. quelques vrais pas d'E4 (lr provisoire, essai seulement) et d'E2 avec augmentation :
     temps par pas (réel et calcul seul), comparés aux temps sans augmentation (D048, D051).
Résultat : results/bench/augment_<label>.json.
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # un seul GPU (D037)

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from sawti_asr.config import load_config  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("augment")
BASE = ["configs/base.yaml", "configs/data.yaml", "configs/augment/forte.yaml"]
E2, E4 = "configs/experiments/e2_fullft_aug.yaml", "configs/experiments/e4_lora_aug.yaml"
SR = 16000


def check_steps(train, aug, processor, n: int, seed: int) -> dict:
    """A. Chaque étape sur n extraits réels du train."""
    from sawti_asr.augment.augmenter import n_frames_of
    from sawti_asr.augment.noise_bank import esc50_fold

    idx = np.random.default_rng(seed).choice(len(train), min(n, len(train)), replace=False)
    seen, folds, errors = Counter(), Counter(), []
    peaks_gain, peaks_sp, peaks_out, secs = [], [], [], []
    for i in idx:
        y = np.asarray(train[int(i)]["audio"]["array"], dtype=np.float32)
        t0 = time.perf_counter()
        try:
            out = aug.augment_audio(y)
            f = processor.feature_extractor(out, sampling_rate=SR, return_tensors="np").input_features[0]
            aug.spec_augment(f, n_frames_of(len(out)))
        except Exception as e:  # noqa: BLE001 - on compte les erreurs au lieu de s'arrêter
            errors.append(f"{type(e).__name__}: {e}"[:200])
            continue
        secs.append(time.perf_counter() - t0)
        last = aug.last
        for k in ("speed_rate", "pitch_semitones", "gain_db", "snr_db"):
            seen[k] += k in last
        seen["spec_masks"] += bool(last.get("spec_masks"))
        if "noise_file" in last:
            folds[esc50_fold(last["noise_file"])] += 1
        if "peak_after_gain" in last:
            peaks_gain.append(last["peak_after_gain"])
        if "peak_after_speed_pitch" in last:
            peaks_sp.append(last["peak_after_speed_pitch"])
        peaks_out.append(float(np.abs(out).max()) if len(out) else 0.0)
    n_ok = len(secs)
    return {"extraits": int(len(idx)), "erreurs": errors[:5], "n_erreurs": len(errors),
            "part_par_etape": {k: round(v / max(n_ok, 1), 3) for k, v in seen.items()},
            "plis_de_bruit": dict(sorted(folds.items())),
            "pic_max_apres_gain": round(max(peaks_gain), 6) if peaks_gain else None,
            "gain_depasse_1": int(sum(p > 1.0 + 1e-6 for p in peaks_gain)),
            "vitesse_ou_pitch_appliques": len(peaks_sp),
            "vitesse_pitch_depasse_1_avant_correction": int(sum(p > 1.0 for p in peaks_sp)),
            "pic_max_vitesse_pitch_avant_correction": round(max(peaks_sp), 6) if peaks_sp else None,
            "pic_max_final": round(max(peaks_out), 6) if peaks_out else None,
            "final_depasse_1": int(sum(p > 1.0 + 1e-6 for p in peaks_out)),
            "s_par_extrait_cpu": round(float(np.mean(secs)), 4) if secs else None}


def check_randomness(train, aug, processor, seed: int, workers: int = 2, per_worker: int = 3) -> dict:
    """B. Même extrait répété : différent entre époques (processus recréés) et entre processus."""
    import torch
    from torch.utils.data import DataLoader, Dataset

    from sawti_asr.train.data import make_transform

    tf = make_transform(processor, aug, 448, seed)
    raw = train.select([0])

    class Repeat(Dataset):  # le même extrait, workers x per_worker fois
        def __len__(self):
            return workers * per_worker

        def __getitem__(self, k):
            return tf(raw[0:1])["input_features"][0]

    torch.manual_seed(seed)
    epochs = []
    for _ in range(2):  # persistent_workers=False : processus recréés à chaque époque, comme le Trainer
        dl = DataLoader(Repeat(), batch_size=None, num_workers=workers, persistent_workers=False)
        epochs.append([np.asarray(x) for x in dl])
    same_epoch = sum(np.array_equal(a, b) for a, b in zip(*epochs))
    # ordre par défaut : l'élément k va au processus k % workers ; 0 et 1 = 1er tirage de chaque processus
    same_worker = int(np.array_equal(epochs[0][0], epochs[0][1]))
    return {"elements_par_epoque": len(epochs[0]), "identiques_entre_epoques": int(same_epoch),
            "identiques_entre_processus_premier_tirage": same_worker}


def check_eval_untouched(cfg, data, processor, n: int = 20) -> dict:
    """C. La validation et le test ne passent jamais par l'augmentation."""
    from sawti_asr.augment.augmenter import build_augmenter
    from sawti_asr.train.data import make_transform

    val = data["validation"].select(range(n))
    tf = make_transform(processor, None, 448)  # comme eval_ds dans train/runner.py
    feats = tf(val[:n])["input_features"]
    same = sum(np.array_equal(f, processor.feature_extractor(np.asarray(ex["audio"]["array"], dtype=np.float32),
                                                             sampling_rate=SR, return_tensors="np").input_features[0])
               for f, ex in zip(feats, val))
    noop = {}
    for split in ("validation", "test"):
        a = build_augmenter(cfg, split=split, noises=[])
        y = np.asarray(val[0]["audio"]["array"], dtype=np.float32)
        noop[split] = (not a.enabled) and np.array_equal(a.augment_audio(y), y)
    return {"validation_features_identiques": f"{same}/{n}", "augmenteur_inactif_hors_train": noop}


def trainer_steps(exp: str, steps: int, out: Path, lr: float | None) -> dict:
    """D. Vrais pas d'entraînement avec augmentation (sans évaluation ni checkpoint)."""
    spec = importlib.util.spec_from_file_location("bench_speed", Path(__file__).resolve().parents[1] / "eval" / "bench_speed.py")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    cfg = load_config(*BASE, exp)
    if lr is not None:
        cfg["train"]["learning_rate"] = lr  # essai seulement (E4 : lr à fixer, D052)
    r = bench.bench_trainer(cfg, "w2-off", steps, out)
    r["experiment"] = cfg["experiment_id"]
    r["learning_rate"] = cfg["train"]["learning_rate"]
    r["augmentation"] = bool(cfg["augment"]["enabled"])
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="essai")
    ap.add_argument("--samples", type=int, default=300)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--e4-lr", type=float, default=1e-3, help="lr provisoire d'E4, pour l'essai seulement")
    ap.add_argument("--out", default="/kaggle/working/augment" if os.path.isdir("/kaggle") else "checkpoints/augment")
    ap.add_argument("--no-trainer", action="store_true")
    a = ap.parse_args()

    from datasets import load_from_disk

    from sawti_asr.augment.augmenter import build_augmenter
    from sawti_asr.train.model import load_for_training

    cfg = load_config(*BASE, E2)
    seed = int(cfg["seed"])
    data = load_from_disk(cfg["paths"]["processed"])
    _, processor = load_for_training(cfg)
    aug = build_augmenter(cfg, split="train")
    res = {"label": a.label, "bruits_charges": len(aug.noises)}
    res["A_etapes"] = check_steps(data["train"], aug, processor, a.samples, seed)
    log.info("A : %s", res["A_etapes"])
    res["B_hasard"] = check_randomness(data["train"], build_augmenter(cfg, split="train"), processor, seed)
    log.info("B : %s", res["B_hasard"])
    res["C_eval"] = check_eval_untouched(cfg, data, processor)
    log.info("C : %s", res["C_eval"])
    if not a.no_trainer:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        res["D_pas"] = [trainer_steps(E2, a.steps, out, None), trainer_steps(E4, a.steps, out, a.e4_lr)]
        for r in res["D_pas"]:
            log.info("D : %s", r)
    dest = Path(cfg["paths"]["results"]) / "bench" / f"augment_{a.label}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
