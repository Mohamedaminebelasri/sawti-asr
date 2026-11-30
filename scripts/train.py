"""Entraînement d'une expérience (E1-E5), puis choix du checkpoint et test unique.

  python scripts/train.py --exp configs/experiments/e1_fullft.yaml
  python scripts/train.py --exp configs/experiments/e1_fullft.yaml --output-dir /kaggle/working/e1
  python scripts/train.py --exp configs/experiments/e1_fullft.yaml --trial \
      --output-dir /kaggle/working/e1-essai --max-steps 60 --eval-steps 20 \
      --max-eval-samples 100 [--stop-after 40]                             # essai court

--trial : run MLflow « e1-essai » ; ni test, ni Model Registry, ni termine.json.

Reprise : relancer la même commande ; l'entraînement repart du dernier checkpoint de
--output-dir (à mettre dans un dossier conservé, ex. /kaggle/working) et rouvre le
même run MLflow. --no-resume repart de zéro.
"""
import os

# Un seul GPU (D037) : à fixer AVANT tout import de torch, sinon le Trainer répartit
# le modèle sur les deux T4 de Kaggle (DataParallel) et les mesures changent.
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import argparse  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402

from sawti_asr.config import load_config  # noqa: E402
from sawti_asr.train.runner import run_experiment  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

BASE = ["configs/base.yaml", "configs/data.yaml", "configs/augment.yaml"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, help="YAML de l'expérience (configs/experiments/...)")
    ap.add_argument("--output-dir", help="dossier des checkpoints (remplace train.output_dir)")
    ap.add_argument("--max-steps", type=int, help="nombre de pas maximum (essai court)")
    ap.add_argument("--max-train-samples", type=int, help="sous-ensemble du train (essai court)")
    ap.add_argument("--max-eval-samples", type=int, help="extraits par jeu à l'évaluation finale (essai court)")
    ap.add_argument("--eval-steps", type=int, help="évaluation ET checkpoint tous les N pas")
    ap.add_argument("--trial", action="store_true",
                    help="essai : ni test, ni Model Registry, ni termine.json (run « <exp>-essai »)")
    ap.add_argument("--stop-after", type=int, help="arrêter au pas N (coupure simulée ; avec --trial)")
    ap.add_argument("--learning-rate", type=float,
                    help="lr provisoire, seulement avec --trial (le lr définitif se fixe dans la config)")
    ap.add_argument("--no-resume", action="store_true", help="ne pas reprendre le dernier checkpoint")
    ap.add_argument("--no-tracking", action="store_true", help="sans MLflow (essai local)")
    args = ap.parse_args()

    cfg = load_config(*BASE, args.exp)
    if args.max_steps:
        cfg["train"]["max_steps"] = args.max_steps
    if args.max_train_samples:
        cfg["train"]["max_train_samples"] = args.max_train_samples
    if args.stop_after and not args.trial:
        ap.error("--stop-after n'est permis qu'avec --trial")
    if args.learning_rate is not None:
        if not args.trial:
            ap.error("--learning-rate n'est permis qu'avec --trial : le lr définitif se fixe dans la config")
        cfg["train"]["learning_rate"] = args.learning_rate
    if cfg["train"].get("learning_rate") is None:  # E4 : lr à fixer (D052)
        ap.error("learning_rate est à fixer dans la config (D052) ; un essai exige --trial --learning-rate")
    if args.eval_steps:
        cfg["train"]["eval_steps"] = cfg["train"]["save_steps"] = args.eval_steps
    if args.max_eval_samples:
        cfg["eval"]["max_samples"] = args.max_eval_samples
    summary = run_experiment(cfg, output_dir=args.output_dir, resume=not args.no_resume,
                             tracking=not args.no_tracking, trial=args.trial,
                             stop_after=args.stop_after)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
