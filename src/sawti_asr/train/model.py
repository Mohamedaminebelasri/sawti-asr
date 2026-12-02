"""Chargement du modèle Whisper : full fine-tuning (E1, E2) ou LoRA (E3, E4, E5)."""
from __future__ import annotations

import glob
import hashlib
import json
import logging
from pathlib import Path

log = logging.getLogger(__name__)


def set_language(model, processor, cfg: dict) -> None:
    """Langue forcée (D007) pour l'entraînement ET pour la génération."""
    lang, task = cfg["model"]["language"], cfg["model"]["task"]
    processor.tokenizer.set_prefix_tokens(language=lang, task=task)
    model.generation_config.language = lang
    model.generation_config.task = task
    model.generation_config.forced_decoder_ids = None
    model.config.forced_decoder_ids = None


def find_init_adapter(spec: dict) -> Path:
    """Dossier du checkpoint LoRA de départ (E5, D055), après vérification de son identité.

    Cherche `<experiment>/termine.json` sous les racines `search` (sortie du notebook source
    montée par Kaggle), vérifie run MLflow, version du registre et checkpoint retenu, puis
    l'empreinte SHA-256 de l'adaptateur. Toute différence arrête avant l'entraînement.
    """
    for root in spec["search"]:
        # glob.glob suit les liens symboliques (comme pour sawti-secrets), pas Path.glob (Python 3.13)
        for f in sorted(glob.glob(f"{root}/**/{spec['experiment'].lower()}/termine.json", recursive=True)):
            done = Path(f)
            info = json.loads(done.read_text(encoding="utf-8"))
            for key in ("run_id", "registry_version", "checkpoint"):
                if str(info.get(key)) != str(spec[key]):
                    raise RuntimeError(f"{done} : {key} = {info.get(key)}, attendu {spec[key]}")
            path = done.parent / spec["checkpoint"]
            got = hashlib.sha256((path / "adapter_model.safetensors").read_bytes()).hexdigest()
            if got != spec["sha256"]:
                raise RuntimeError(f"{path} : empreinte de l'adaptateur {got}, attendue {spec['sha256']}")
            return path
    raise FileNotFoundError(f"Poids LoRA de départ introuvables ({spec['experiment']}) sous {spec['search']}")


def _check_adapter_loaded(model, path: Path) -> None:
    """Chaque poids LoRA du modèle est exactement celui du fichier (pas d'adaptateur vide)."""
    import torch
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file

    want, have = load_file(str(path / "adapter_model.safetensors")), get_peft_model_state_dict(model)
    if set(want) != set(have) or not all(torch.equal(want[k], have[k].cpu().to(want[k].dtype)) for k in want):
        raise RuntimeError(f"Les poids LoRA chargés ne sont pas ceux de {path}")
    log.info("Poids LoRA de départ chargés et vérifiés : %s (%d tenseurs)", path, len(want))


def load_for_training(cfg: dict):
    """(modèle à entraîner, processor). Le modèle reste en float32 : fp16 passe par
    l'autocast du Trainer (poids en float16 = entraînement instable)."""
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    name = cfg["model"]["name"]
    processor = WhisperProcessor.from_pretrained(name)
    model = WhisperForConditionalGeneration.from_pretrained(name)
    set_language(model, processor, cfg)
    model.config.use_cache = False  # incompatible avec le gradient checkpointing

    lora = cfg.get("lora")
    if lora:
        from peft import LoraConfig, get_peft_model

        if cfg["train"].get("gradient_checkpointing"):
            model.enable_input_require_grads()  # sinon pas de gradient vers LoRA
        init = cfg["train"].get("init_adapter")
        if init:  # E5 : repart des poids LoRA d'une autre expérience (D055)
            from peft import PeftModel

            path = find_init_adapter(init)
            model = PeftModel.from_pretrained(model, str(path), is_trainable=True)
            got = model.peft_config["default"]
            want = (int(lora["r"]), int(lora["alpha"]), float(lora["dropout"]), set(lora["target_modules"]))
            if (got.r, got.lora_alpha, got.lora_dropout, set(got.target_modules)) != want:
                raise RuntimeError(f"L'adaptateur {path} n'a pas les réglages LoRA de la config")
            _check_adapter_loaded(model, path)
        else:
            model = get_peft_model(model, LoraConfig(
                r=int(lora["r"]), lora_alpha=int(lora["alpha"]), lora_dropout=float(lora["dropout"]),
                target_modules=list(lora["target_modules"]), bias="none"))
    return model, processor


def load_checkpoint(path: str | Path, cfg: dict, device: str = "cpu", dtype=None):
    """Recharge un checkpoint pour l'évaluer : modèle complet, ou base + adaptateur
    LoRA fusionné. Renvoie (modèle en mode eval, processor)."""
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    path = Path(path)
    dtype = dtype or torch.float32
    processor = WhisperProcessor.from_pretrained(cfg["model"]["name"])
    if (path / "adapter_config.json").exists():
        from peft import PeftModel

        base = WhisperForConditionalGeneration.from_pretrained(cfg["model"]["name"])
        model = PeftModel.from_pretrained(base, str(path)).merge_and_unload()
    else:
        model = WhisperForConditionalGeneration.from_pretrained(str(path))
    set_language(model, processor, cfg)
    model.config.use_cache = True
    return model.to(device, dtype).eval(), processor
