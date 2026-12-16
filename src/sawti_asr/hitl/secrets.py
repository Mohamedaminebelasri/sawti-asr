"""Jetons de la démo HITL : lus dans l'environnement ou dans secrets.env HORS du dépôt ; jamais affichés."""
from __future__ import annotations

import os
from pathlib import Path

SECRETS = Path.home() / ".kaggle" / "sawti-secrets" / "secrets.env"


def load_secrets(path: Path = SECRETS, prefixes=("MLFLOW_", "HF_")) -> None:
    """Met les jetons dans l'environnement s'ils n'y sont pas déjà."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = (x.strip() for x in line.split("=", 1))
            if k.startswith(prefixes) and k not in os.environ:
                os.environ[k] = v
