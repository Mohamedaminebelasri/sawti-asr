"""Connexion à MLflow (serveur DagsHub) via des variables d'environnement.

À définir avant de lancer un script (par ex. dans les « Secrets » Kaggle/Colab) :
  MLFLOW_TRACKING_URI      = https://dagshub.com/<utilisateur>/<depot>.mlflow
  MLFLOW_TRACKING_USERNAME = <utilisateur DagsHub>
  MLFLOW_TRACKING_PASSWORD = <jeton d'accès DagsHub>
Sans ces variables, MLflow enregistre en local (./mlruns), perdu à la fin de session.
"""
from __future__ import annotations

import logging
import os

log = logging.getLogger(__name__)


def setup_mlflow(experiment: str) -> None:
    import mlflow  # importé ici : le reste du module (coûts) marche sans mlflow

    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if uri:
        mlflow.set_tracking_uri(uri)
        log.info("MLflow -> %s", uri)
    else:
        log.warning("MLFLOW_TRACKING_URI absent : enregistrement LOCAL dans ./mlruns")
    mlflow.set_experiment(experiment)


def flatten(d: dict, prefix: str = "") -> dict[str, str]:
    """Aplatit une config imbriquée pour mlflow.log_params."""
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = str(v)[:250]  # limite de taille d'un paramètre MLflow
    return out


# ---------------------------------------------------------------- qualité / coût
def count_parameters(model) -> tuple[int, int]:
    """(paramètres entraînables, paramètres au total) d'un modèle PyTorch."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def gpu_peak_memory_gb() -> float:
    """Mémoire GPU maximale allouée depuis le dernier reset (0 sans GPU)."""
    try:
        import torch
    except ImportError:
        return 0.0
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / 1024 ** 3


def reset_gpu_peak_memory() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def cost_metrics(model, trained: bool, train_seconds: float = 0.0,
                 eval_seconds: float = 0.0, gpu_peak_gb: float | None = None,
                 params: tuple[int, int] | None = None) -> dict[str, float]:
    """Colonnes « coût » du tableau qualité/coût d'un run.

    `trained=False` (E0, zero-shot) : aucun paramètre n'a été entraîné, même si
    PyTorch les marque entraînables par défaut.
    `params` : (entraînés, total) comptés sur le modèle PENDANT l'entraînement
    (avec LoRA, le modèle évalué est fusionné et ne dit plus ce qui a été entraîné).
    """
    trainable, total = params if params is not None else count_parameters(model)
    if not trained:
        trainable = 0
    return {
        "cost/params_trained": float(trainable),
        "cost/params_total": float(total),
        "cost/params_trained_pct": 100.0 * trainable / total if total else 0.0,
        "cost/train_seconds": float(train_seconds),
        "cost/eval_seconds": float(eval_seconds),
        "cost/gpu_peak_gb": float(gpu_peak_memory_gb() if gpu_peak_gb is None else gpu_peak_gb),
    }


def log_cost(model, trained: bool, train_seconds: float = 0.0, eval_seconds: float = 0.0,
             log_metrics=None, params: tuple[int, int] | None = None) -> dict[str, float]:
    """Enregistre les colonnes « coût » dans le run MLflow actif et les renvoie."""
    m = cost_metrics(model, trained, train_seconds, eval_seconds, params=params)
    if log_metrics is None:
        import mlflow
        log_metrics = mlflow.log_metrics
    log_metrics(m)
    return m
