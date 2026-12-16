"""Début de session : recharge data/processed depuis le Hub, puis les jeux bruités.

À lancer au début de chaque session Kaggle/Colab, avant les expériences :
  python scripts/data/fetch_data.py
1) data/processed absent -> rechargé depuis le Hub (dataset privé hub.repo_id).
2) data/processed présent -> reconstruit ceux des jeux bruités qui manquent :
   data/test_noisy (fold 5) et data/validation_noisy (folds 1-4), via
   scripts/data/build_test_sets.py (graine fixe : identiques d'une session à l'autre).
3) vérifie les empreintes des jeux d'évaluation (eval/manifests/) : arrêt avec un
   message clair si un jeu a changé.
Ne fait rien de plus si le dataset n'est pas (encore) sur le Hub.
"""
import argparse
import logging
import subprocess
import sys
from pathlib import Path

from sawti_asr.augment.noisy_sets import NOISY_SETS, spec
from sawti_asr.config import load_config
from sawti_asr.evaluate.manifests import ManifestMismatch, eval_sets, verify_manifests
from sawti_asr.data.hub import ensure_processed

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["configs/base.yaml", "configs/data.yaml"])
    ap.add_argument("--no-noisy", action="store_true", help="ne pas reconstruire les jeux bruités")
    ap.add_argument("--no-verify", action="store_true",
                    help="ne pas vérifier les empreintes (déconseillé)")
    args = ap.parse_args()
    cfg = load_config(*args.configs)

    status = ensure_processed(cfg)
    print("data/processed :", status)
    if status == "absent" or args.no_noisy:
        return
    script = Path(__file__).with_name("build_test_sets.py")
    for which in NOISY_SETS:
        noisy = Path(spec(cfg, which)["path"])
        if noisy.exists():
            print(f"{noisy} : local")
            continue
        subprocess.run([sys.executable, str(script), "--configs", *args.configs,
                        "--only", which], check=True)
        print(f"{noisy} : reconstruit")

    if args.no_verify:
        print("Empreintes : NON vérifiées (--no-verify)")
        return
    try:
        etat = verify_manifests(eval_sets(cfg), cfg["paths"]["manifests"])
    except ManifestMismatch as e:
        sys.exit(f"ERREUR : {e}")
    if etat == "absent":
        print(f"Empreintes : aucune encore dans {cfg['paths']['manifests']}/ "
              "(à créer une fois avec scripts/data/build_manifests.py)")
    else:
        print("Empreintes : OK, les jeux d'évaluation sont identiques aux manifestes")


if __name__ == "__main__":
    main()
