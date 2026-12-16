"""Écrit les empreintes des jeux d'évaluation dans eval/manifests/ (fichiers versionnés).

À lancer UNE fois, quand les jeux sont figés (puis seulement après une décision
écrite dans docs/decisions/DECISIONS.md). Ensuite, scripts/data/fetch_data.py vérifie à chaque
session que les jeux reconstruits ont exactement les mêmes empreintes.

  python scripts/data/build_manifests.py
"""
import argparse

from sawti_asr.config import load_config
from sawti_asr.evaluate.manifests import eval_sets, write_manifests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["configs/base.yaml", "configs/data.yaml"])
    args = ap.parse_args()
    cfg = load_config(*args.configs)
    resume = write_manifests(eval_sets(cfg), cfg["paths"]["manifests"])
    print("jeu | extraits | heures | empreinte globale")
    for r in resume:
        print(f"{r['jeu']} | {r['n']} | {r['heures']} | {r['sha256'][:16]}…")
    print(f"Écrit dans {cfg['paths']['manifests']}/ : à commiter.")


if __name__ == "__main__":
    main()
