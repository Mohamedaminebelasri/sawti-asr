"""Chargement et fusion de fichiers de configuration YAML."""
from __future__ import annotations

import copy
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(*paths: str | Path) -> dict[str, Any]:
    """Charge plusieurs YAML ; les suivants écrasent les précédents."""
    cfg: dict[str, Any] = {}
    for p in paths:
        with open(p, encoding="utf-8") as f:
            cfg = _deep_merge(cfg, yaml.safe_load(f) or {})
    return cfg


BASE_CONFIGS = ("configs/base.yaml", "configs/data.yaml")
DEFAULT_AUGMENT = "configs/augment/forte.yaml"


def load_experiment(exp: str | Path) -> dict[str, Any]:
    """Config complète d'une expérience : base + data + augmentation + expérience.

    L'expérience peut choisir un autre fichier d'augmentation par `augment_config` (D055) ;
    il REMPLACE configs/augment/forte.yaml (pas de fusion des deux).
    """
    aug = load_config(exp).get("augment_config") or DEFAULT_AUGMENT
    return load_config(*BASE_CONFIGS, aug, exp)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
