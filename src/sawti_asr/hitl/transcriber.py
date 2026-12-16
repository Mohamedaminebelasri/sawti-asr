"""E4c en glouton sur CPU, avec la probabilité de chaque jeton choisi (D058).

Le modèle vient de models/e4c-v<version>/ (téléchargé du Model Registry par scripts/hitl/fetch_e4c.py :
poids LoRA fusionnés + tokenizer et extracteur de features). Décodage glouton uniquement
(pas de faisceau), langue forcée « ar » (D007), plafond de 225 jetons comme le glouton d'E4c.
Les probabilités sont calculées sur les logits BRUTS du jeton choisi (output_logits).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def load(hcfg: dict, device: str = "cpu"):
    """(modèle, processor) depuis model.local_dir, en fp32, langue et tâche forcées."""
    from transformers import (WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperProcessor,
                              WhisperTokenizer)

    from sawti_asr.train.model import set_language

    m = hcfg["model"]
    root = Path(m["local_dir"])
    if not (root / "model").exists():
        raise FileNotFoundError(f"Modèle absent : {root} (lancer python scripts/hitl/fetch_e4c.py)")
    model = WhisperForConditionalGeneration.from_pretrained(str(root / "model"))
    comp = root / "components"
    if (comp / "tokenizer").exists():
        processor = WhisperProcessor(feature_extractor=WhisperFeatureExtractor.from_pretrained(str(comp / "feature_extractor")),
                                     tokenizer=WhisperTokenizer.from_pretrained(str(comp / "tokenizer")))
    else:
        processor = WhisperProcessor.from_pretrained(m["base_processor"])
    set_language(model, processor, {"model": {"language": m["language"], "task": m["task"]}})
    model.config.use_cache = True
    return model.to(device).eval(), processor


class Transcriber:
    def __init__(self, hcfg: dict, temperature: float | None = None, device: str = "cpu"):
        self.cfg = hcfg
        self.model, self.processor = load(hcfg, device)
        self.tok = self.processor.tokenizer
        self.device = device
        self.max_new_tokens = int(hcfg["model"]["max_new_tokens"])
        t = temperature if temperature is not None else hcfg["calibration"].get("temperature")
        self.temperature = float(t) if t else 1.0
        self.special = set(self.tok.all_special_ids)

    def features(self, arrays: list[np.ndarray], sr: int = 16000):
        import torch

        f = self.processor.feature_extractor(arrays, sampling_rate=sr, return_tensors="pt").input_features
        return f.to(self.device, torch.float32)

    def greedy(self, feats) -> list[dict]:
        """Glouton par lot : pour chaque extrait, jetons générés (sans les jetons spéciaux),
        logits bruts de ces jetons (n, V) et « hit_cap » (plafond atteint sans fin de phrase)."""
        import torch

        m = self.cfg["model"]
        with torch.no_grad():
            out = self.model.generate(feats, language=m["language"], task=m["task"], do_sample=False,
                                      num_beams=1, max_new_tokens=self.max_new_tokens,
                                      return_dict_in_generate=True, output_logits=True)
        logits = torch.stack(out.logits, dim=1)  # (lot, pas, V)
        seq = out.sequences[:, -logits.shape[1]:]  # jetons générés, alignés sur les pas
        eos = self.tok.eos_token_id
        res = []
        for b in range(seq.shape[0]):
            ids, rows, ended = [], [], False
            for t in range(seq.shape[1]):
                i = int(seq[b, t])
                if i == eos:
                    ended = True
                    break
                if i in self.special:
                    continue
                ids.append(i)
                rows.append(t)
            res.append({"ids": ids, "logits": logits[b, rows] if rows else logits[b, :0],
                        "hit_cap": not ended and seq.shape[1] >= self.max_new_tokens})
        return res

    def teacher_forced(self, feats, texts: list[str]) -> list[dict]:
        """Passage forcé sur la référence : logits (n, V) et jetons cibles du texte (sans le
        préfixe <|startoftranscript|><|ar|><|transcribe|><|notimestamps|> ni la fin de phrase)."""
        import torch
        from transformers.modeling_outputs import BaseModelOutput

        with torch.no_grad():
            enc = self.model.get_encoder()(feats).last_hidden_state  # une fois par lot
        res = []
        for b, text in enumerate(texts):
            ids = self.tok(text).input_ids  # préfixe + texte + <|endoftext|> (set_prefix_tokens)
            body = [k for k, i in enumerate(ids) if i not in self.special]
            if not body:
                res.append(None)
                continue
            dec = torch.tensor([ids[:-1]], device=self.device)
            with torch.no_grad():
                lg = self.model(encoder_outputs=BaseModelOutput(last_hidden_state=enc[b:b + 1]),
                                decoder_input_ids=dec).logits[0]
            pos = [k - 1 for k in body]  # la position k-1 prédit le jeton k
            res.append({"logits": lg[pos], "targets": [ids[k] for k in body]})
        return res

    def words(self, ids: list[int], probs: list[float]) -> list[dict]:
        from .confidence import words_with_confidence

        return words_with_confidence(ids, probs, self.tok.convert_ids_to_tokens(ids),
                                     lambda x: self.tok.decode(x, skip_special_tokens=True))

    def probs_for(self, logits, ids: list[int], temperature: float | None = None) -> list[float]:
        """Probabilité calibrée (softmax des logits / T) de chaque jeton choisi."""
        import torch

        if not ids:
            return []
        t = self.temperature if temperature is None else float(temperature)
        lp = torch.log_softmax(logits / t, dim=-1)
        return lp[torch.arange(len(ids)), torch.tensor(ids)].exp().tolist()
