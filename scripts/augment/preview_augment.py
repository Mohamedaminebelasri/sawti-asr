"""Sauvegarde quelques exemples du train augmentés en .wav, pour les écouter.

Pour chaque exemple : <i>_original.wav et <i>_augmente.wav, plus un résumé
(texte, vitesse, pitch, SNR, bruit) dans resume.txt.

  python scripts/augment/preview_augment.py                       # 5 exemples du train
  python scripts/augment/preview_augment.py --n 10 --out results/preview_augment
Nécessite data/processed (python scripts/data/fetch_data.py) et ESC-50 dans data/ESC-50.
"""
import argparse
import logging
from pathlib import Path

import soundfile as sf
from datasets import load_from_disk

from sawti_asr.augment.augmenter import build_augmenter
from sawti_asr.config import load_config

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=[
        "configs/base.yaml", "configs/data.yaml", "configs/augment/forte.yaml"])
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--out", default="results/preview_augment")
    args = ap.parse_args()

    cfg = load_config(*args.configs)
    if not cfg["augment"].get("enabled"):
        logging.warning("augment.enabled est false : les fichiers augmentés seront identiques")
    sr = cfg["sampling_rate"]
    aug = build_augmenter(cfg, split="train")
    train = load_from_disk(cfg["paths"]["processed"])["train"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    lignes = []
    for i in range(min(args.n, len(train))):
        ex = train[i]
        x = ex["audio"]["array"]
        y = aug.augment_audio(x)
        sf.write(out / f"{i}_original.wav", x, sr)
        sf.write(out / f"{i}_augmente.wav", y, sr)
        lignes.append(f"{i} | {len(x) / sr:.2f} s -> {len(y) / sr:.2f} s | {aug.last} | {ex['text']}")
    (out / "resume.txt").write_text("\n".join(lignes) + "\n", encoding="utf-8")
    print("\n".join(lignes))
    print("Fichiers écrits dans", out)


if __name__ == "__main__":
    main()
