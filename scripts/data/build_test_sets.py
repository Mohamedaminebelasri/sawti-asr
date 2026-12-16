"""Étape 2 : construire les jeux BRUITÉS figés (graine fixe).

  test       : chaque phrase du test propre (DODa) + un bruit ESC-50 du fold de test (5)
  validation : chaque phrase de la validation + un bruit ESC-50 des folds 1-4 (jamais le 5)
à chaque SNR (20/10/5/0 dB). Toutes les expériences réutilisent ces fichiers.

  python scripts/data/build_test_sets.py                      # les deux
  python scripts/data/build_test_sets.py --only validation    # un seul
"""
import argparse
import logging

from sawti_asr.augment.noisy_sets import NOISY_SETS, build_noisy, spec
from sawti_asr.config import load_config

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["configs/base.yaml", "configs/data.yaml"])
    ap.add_argument("--only", choices=NOISY_SETS, help="ne construire qu'un des deux jeux")
    args = ap.parse_args()
    cfg = load_config(*args.configs)

    for which in [args.only] if args.only else NOISY_SETS:
        path = spec(cfg, which)["path"]
        dd = build_noisy(cfg, which)
        dd.save_to_disk(path)
        logging.info("Jeux bruités (%s) sauvegardés dans %s : %s", which, path, list(dd))


if __name__ == "__main__":
    main()
