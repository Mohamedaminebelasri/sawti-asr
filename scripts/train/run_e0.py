"""Étape 3 : E0 — Whisper zero-shot sur tous les jeux de test, suivi dans MLflow.

Exemples :
  python scripts/train/run_e0.py
  python scripts/train/run_e0.py --model openai/whisper-tiny --max-samples 50   # test rapide
"""
import argparse
import logging
from pathlib import Path

import mlflow
import pandas as pd
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from sawti_asr.config import load_config, set_seed
from sawti_asr.evaluate.runner import evaluate_sets, load_test_sets
from sawti_asr.tracking.mlflow_utils import flatten, log_cost, reset_gpu_peak_memory, setup_mlflow

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=[
        "configs/base.yaml", "configs/data.yaml", "configs/experiments/e0_zeroshot.yaml"])
    ap.add_argument("--model", help="remplace model.name")
    ap.add_argument("--max-samples", type=int, help="remplace eval.max_samples")
    args = ap.parse_args()

    cfg = load_config(*args.configs)
    if args.model:
        cfg["model"]["name"] = args.model
    if args.max_samples:
        cfg["eval"]["max_samples"] = args.max_samples
    set_seed(cfg["seed"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    name = cfg["model"]["name"]
    processor = WhisperProcessor.from_pretrained(name)
    model = WhisperForConditionalGeneration.from_pretrained(name, torch_dtype=dtype).to(device)
    model.eval()

    # Jeux de test : propres/CS depuis data/processed, bruités depuis data/test_noisy
    test_sets = load_test_sets(cfg)

    setup_mlflow(cfg["mlflow"]["experiment"])
    out_dir = Path(cfg["paths"]["results"]) / "e0"
    out_dir.mkdir(parents=True, exist_ok=True)
    short = name.split("/")[-1]

    with mlflow.start_run(run_name=f"E0_{short}"):
        mlflow.set_tags({"experiment_id": "E0", "model": name, "device": device})
        mlflow.log_params(flatten(cfg))
        reset_gpu_peak_memory()
        rows, eval_total = evaluate_sets(
            test_sets, model, processor, cfg, device, dtype, out_dir=out_dir,
            file_prefix=f"{short}_", log_metrics=lambda d, step: mlflow.log_metrics(d, step=step),
            log_artifact=mlflow.log_artifact)

        # Tableau qualité/coût : E0 n'entraîne rien (0 paramètre entraîné, 0 s d'entraînement).
        log_cost(model, trained=False, train_seconds=0.0, eval_seconds=eval_total)
        table = out_dir / f"{short}_metrics.csv"
        pd.DataFrame(rows).to_csv(table, index=False)
        mlflow.log_artifact(str(table))
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
