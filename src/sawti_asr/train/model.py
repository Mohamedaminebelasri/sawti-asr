"""Chargement du modèle Whisper : full fine-tuning (E1, E2) ou LoRA (E3, E4, E5)."""
from __future__ import annotations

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
