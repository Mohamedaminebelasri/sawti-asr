"""Entraînement commun à E1-E5, piloté par un YAML d'expérience (D023, D025, D037).

Déroulé :
  1. Entraînement sur le split train. Évaluation tous les eval_steps sur la
     validation propre (ou son sous-ensemble fixe si elle dépasse 1 000 extraits,
     D037). JAMAIS le test pendant l'entraînement (D025).
  2. Au plus num_train_epochs époques ; arrêt anticipé après `early_stopping_patience`
     évaluations sans progrès du WER (D023). Seuls les k meilleurs checkpoints
     (+ le dernier, pour la reprise) restent sur le disque.
  3. Reprise automatique depuis le dernier checkpoint (coupure Kaggle), même run MLflow.
  4. Les k meilleurs checkpoints sont réévalués sur la validation propre COMPLÈTE et
     sur la validation bruitée ; le checkpoint retenu = meilleur WER sur la
     validation propre complète (D025).
  5. Le modèle retenu va dans le Model Registry, puis est évalué UNE fois sur les
     jeux de test (même code qu'E0). Un fichier `termine.json` empêche une 2e mesure.

Mode essai (`trial=True`) : run MLflow « <exp>-essai », étapes 1 à 4 seulement. Ni
test, ni Model Registry, ni `termine.json` (un `essai.json` à la place, qui ne bloque
rien). `stop_after` arrête l'entraînement à ce pas, comme une coupure de session.
"""
from __future__ import annotations

import gc
import json
import logging
import time
from pathlib import Path

import numpy as np

from ..config import set_seed
from ..data.subset import validation_for_training
from ..evaluate.metrics import compute_metrics
from ..evaluate.runner import evaluate_sets, load_test_sets, load_validation_sets
from ..tracking.mlflow_utils import count_parameters, gpu_peak_memory_gb, reset_gpu_peak_memory
from ..tracking.tracker import Tracker, make_mlflow_callback
from .checkpoints import candidates, last_checkpoint, make_keep_best_callback, select
from .data import SpeechCollator, make_transform, read_augment_stats
from .model import load_checkpoint, load_for_training
from .stopping import stopping_callbacks

log = logging.getLogger(__name__)

DONE_FILE = "termine.json"
TRIAL_FILE = "essai.json"
COST_FILE = "cout.json"


def make_compute_metrics(tokenizer, references: list[str], text_cfg: dict):
    """WER/CER du Trainer, calculés contre les textes d'origine (même normalisation qu'E0)."""

    def compute(pred):
        ids = np.asarray(pred.predictions)
        ids = np.where(ids < 0, tokenizer.pad_token_id, ids)  # -100 ajouté entre les lots
        hyps = tokenizer.batch_decode(ids, skip_special_tokens=True)
        if len(hyps) != len(references):
            raise ValueError(f"{len(hyps)} prédictions pour {len(references)} références")
        m = compute_metrics(references, hyps, text_cfg)
        return {"wer": m["wer"], "cer": m["cer"]}

    return compute


def make_timing_callback(tracker):
    """Durée de chaque pas d'entraînement (sans les évaluations) et de chaque évaluation.

    Les durées restent en mémoire ; MLflow ne reçoit que leur moyenne tous les
    `logging_steps` pas. Un envoi à DagsHub à chaque pas attend la réponse du réseau
    et faisait passer un pas de 0,65 s à environ 2 s (D048).
    """
    from transformers import TrainerCallback

    class Timing(TrainerCallback):
        def __init__(self):
            self.steps: list[float] = []
            self.evals: list[float] = []
            self._t = None
            self._sent = 0

        def on_step_begin(self, args, state, control, **kw):
            self._t = time.time()

        def on_step_end(self, args, state, control, **kw):
            if self._t is not None:
                self.steps.append(time.time() - self._t)
                self._t = None
            every = max(int(getattr(args, "logging_steps", 1) or 1), 1)
            if state.global_step % every == 0 and len(self.steps) > self._sent:
                window = self.steps[self._sent:]
                tracker.log_metrics({"time/step_seconds": float(np.mean(window))}, step=state.global_step)
                self._sent = len(self.steps)

        def on_evaluate(self, args, state, control, metrics=None, **kw):
            if metrics and "eval_runtime" in metrics:
                self.evals.append(float(metrics["eval_runtime"]))

        def summary(self) -> dict:
            s = np.asarray(self.steps[1:] or self.steps)  # le 1er pas inclut le démarrage
            return {"n_steps": len(self.steps),
                    "step_seconds_mean": float(s.mean()) if len(s) else None,
                    "step_seconds_median": float(np.median(s)) if len(s) else None,
                    "eval_seconds": self.evals}

    return Timing()


def make_stop_callback(step: int):
    """Arrête l'entraînement (avec sauvegarde) au pas `step` : simule une coupure."""
    from transformers import TrainerCallback

    class StopAt(TrainerCallback):
        def on_step_end(self, args, state, control, **kw):
            if state.global_step >= step:
                control.should_save = True
                control.should_training_stop = True
            return control

    return StopAt()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def training_arguments(cfg: dict, output_dir: Path, cuda: bool, **overrides):
    """Arguments du Trainer tirés de la config ; `overrides` remplace un argument
    (mesure de vitesse : scripts/eval/bench_speed.py)."""
    from transformers import Seq2SeqTrainingArguments

    tc = cfg["train"]
    workers = int(tc.get("dataloader_num_workers", 0))
    kw = dict(
        output_dir=str(output_dir),
        per_device_train_batch_size=int(tc["per_device_train_batch_size"]),
        per_device_eval_batch_size=int(cfg["eval"]["batch_size"]),
        gradient_accumulation_steps=int(tc["gradient_accumulation_steps"]),
        learning_rate=float(tc["learning_rate"]),
        warmup_steps=int(tc.get("warmup_steps", 0)),
        num_train_epochs=float(tc["num_train_epochs"]),
        max_steps=int(tc.get("max_steps") or -1),
        fp16=bool(tc.get("fp16")) and cuda,
        gradient_checkpointing=bool(tc.get("gradient_checkpointing")),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="steps",
        eval_steps=int(tc["eval_steps"]),
        save_strategy="steps",
        save_steps=int(tc["save_steps"]),
        logging_steps=int(tc.get("logging_steps", 25)),
        load_best_model_at_end=True,       # requis par l'arrêt anticipé
        metric_for_best_model="wer",
        greater_is_better=False,
        save_total_limit=None,             # remplacé par make_keep_best_callback (k meilleurs + dernier)
        predict_with_generate=True,
        generation_max_length=None,        # -> generation_config.max_new_tokens (comme E0)
        remove_unused_columns=False,       # with_transform a besoin des colonnes audio/text
        label_names=["labels"],
        report_to="none",                  # MLflow : notre propre callback
        seed=int(cfg["seed"]),
        dataloader_num_workers=workers,
        # Garder les processus de lecture entre les époques et les évaluations (D048).
        dataloader_persistent_workers=bool(tc.get("dataloader_persistent_workers")) and workers > 0,
        dataloader_pin_memory=bool(tc.get("dataloader_pin_memory", True)) and cuda,
        use_cpu=not cuda,
    )
    kw.update(overrides)
    return Seq2SeqTrainingArguments(**kw)


def run_experiment(cfg: dict, output_dir: str | Path | None = None, resume: bool = True,
                   tracking: bool = True, trial: bool = False, stop_after: int | None = None) -> dict:
    """Entraîne, choisit le checkpoint, l'enregistre et l'évalue sur les tests. Renvoie un résumé."""
    import torch
    from datasets import load_from_disk
    from transformers import Seq2SeqTrainer

    tc = cfg["train"]
    exp = cfg["experiment_id"]
    out = Path(output_dir or tc["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    done = out / DONE_FILE
    if trial and done.exists():
        raise RuntimeError(f"{out} contient l'expérience réelle ({DONE_FILE}) : autre dossier pour l'essai.")
    if done.exists():
        log.warning("%s existe : expérience déjà terminée et testée, rien n'est relancé "
                    "(le test ne se mesure qu'une fois, D025).", done)
        return _read_json(done)

    if torch.cuda.device_count() > 1:
        raise RuntimeError("Plusieurs GPU visibles : lancer par scripts/train/train.py, qui force "
                           "CUDA_VISIBLE_DEVICES=0 avant d'importer torch (D037).")
    cuda = torch.cuda.is_available()
    device = "cuda" if cuda else "cpu"
    set_seed(int(cfg["seed"]))

    # ---------------------------------------------------------------- données
    data = load_from_disk(cfg["paths"]["processed"])
    train = data["train"]
    n_max = tc.get("max_train_samples")
    if n_max:
        train = train.shuffle(seed=int(cfg["seed"])).select(range(min(int(n_max), len(train))))
    val_eval, kind = validation_for_training(data["validation"], cfg)
    log.info("Train : %d extraits. Validation pendant l'entraînement : %d extraits (%s, "
             "validation propre complète : %d).", len(train), len(val_eval), kind, len(data["validation"]))

    model, processor = load_for_training(cfg)
    model.generation_config.max_new_tokens = int(cfg["eval"]["max_new_tokens"])
    augmenter = None
    if (cfg.get("augment") or {}).get("enabled"):
        from ..augment.augmenter import build_augmenter

        augmenter = build_augmenter(cfg, split="train")
    max_lab = int(tc.get("max_label_length", 448))
    aug_stats_dir = out / "augment_stats" if augmenter is not None else None  # D053
    train_ds = train.with_transform(make_transform(processor, augmenter, max_lab, int(cfg["seed"]),
                                                   stats_dir=aug_stats_dir))
    eval_ds = val_eval.with_transform(make_transform(processor, None, max_lab))
    params = count_parameters(model)

    short = cfg["model"]["name"].rstrip("/").split("/")[-1]
    run_name = f"{exp.lower()}-essai" if trial else f"{exp}_{short}"
    tracker = Tracker(tracking, cfg["mlflow"]["experiment"], run_name, out)
    with tracker:
        tracker.set_tags({"experiment_id": exp, "model": cfg["model"]["name"], "device": device,
                          "validation_pendant_entrainement": kind, "essai": trial})
        tracker.log_params(cfg)
        tracker.log_metrics({"data/train_n": len(train), "data/val_train_n": len(val_eval),
                             "data/val_full_n": len(data["validation"])})
        reset_gpu_peak_memory()

        # ------------------------------------------------------------ entraînement
        timing = make_timing_callback(tracker)
        extra = [make_stop_callback(int(stop_after))] if stop_after else []
        keep = tc.get("keep_best_checkpoints")
        trainer = Seq2SeqTrainer(
            model=model, args=training_arguments(cfg, out, cuda),
            train_dataset=train_ds, eval_dataset=eval_ds,
            data_collator=SpeechCollator(processor, model.config.decoder_start_token_id),
            compute_metrics=make_compute_metrics(processor.tokenizer, list(val_eval["text"]), cfg["text"]),
            callbacks=[*stopping_callbacks(tc),
                       *([make_keep_best_callback(int(keep))] if keep else []),  # vide : tout garder (E5)
                       make_mlflow_callback(tracker), timing, *extra],
        )
        last = last_checkpoint(out) if resume else None
        if last:
            log.info("Reprise depuis %s", last)
        t0 = time.time()
        trainer.train(resume_from_checkpoint=str(last) if last else None)
        cost = _read_json(out / COST_FILE)
        cost["train_seconds"] = cost.get("train_seconds", 0.0) + (time.time() - t0)
        cost["gpu_peak_gb"] = max(cost.get("gpu_peak_gb", 0.0), gpu_peak_memory_gb())
        _write_json(out / COST_FILE, cost)
        history = trainer.state.log_history
        final_step = trainer.state.global_step
        times = timing.summary()
        tracker.log_metrics({"time/step_seconds_mean": times["step_seconds_mean"] or 0.0,
                             "time/gpu_peak_gb_session": gpu_peak_memory_gb()})
        aug_stats = read_augment_stats(aug_stats_dir) if aug_stats_dir is not None else {}
        if aug_stats:  # E2, E4 : extraits dont le pic dépassait 1 après vitesse/pitch (D053)
            log.info("Augmentation : %s", aug_stats)
            tracker.log_metrics({f"augment/{k}": float(v) for k, v in aug_stats.items()})
        if stop_after and int(stop_after) <= final_step < trainer.state.max_steps:
            log.warning("Arrêt volontaire au pas %d (coupure simulée) : relancer pour reprendre.", final_step)
            return {"experiment_id": exp, "run_id": tracker.run_id, "stopped_at": final_step,
                    "resumed_from": str(last) if last else None, "timing": times, "cost": cost}
        top = candidates(out, history, keep)
        if not top:
            raise RuntimeError(f"Aucun checkpoint évalué dans {out} : rien à choisir.")
        del trainer, model
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()

        # ------------------------------------------------------------ choix (D025)
        dtype = torch.float16 if cuda else torch.float32
        val_sets = load_validation_sets(cfg)
        res_dir = Path(cfg["paths"]["results"]) / exp.lower()
        res_dir.mkdir(parents=True, exist_ok=True)
        table, t_val = [], 0.0
        for step, wer_sub, path in top:
            m, proc = load_checkpoint(path, cfg, device, dtype)
            rows, t = evaluate_sets(val_sets, m, proc, cfg, device, dtype, with_ci=False,
                                    log_metrics=tracker.log_metrics, step=step)
            t_val += t
            row = {"step": step, "checkpoint": path.name, "val_train_wer": wer_sub}
            row.update({f"{r['split']}_wer": r["wer"] for r in rows})
            noisy = [r["wer"] for r in rows if r["split"].startswith("validation_noisy_")]
            if noisy:
                row["validation_noisy_mean_wer"] = float(np.mean(noisy))
                tracker.log_metrics({"validation_noisy_mean/wer": row["validation_noisy_mean_wer"]}, step)
            table.append(row)
            del m
        rule = cfg.get("selection")
        best = select(table, rule)
        import pandas as pd

        sel_file = res_dir / "checkpoints_validation.csv"
        pd.DataFrame(table).to_csv(sel_file, index=False)
        tracker.log_artifact(str(sel_file))
        if best is None:  # E5 : aucun checkpoint ne respecte la condition sur le propre (D055)
            log.warning("Aucun checkpoint avec un WER propre <= %s : %s est gardé ; ni registre ni test.",
                        rule["max_clean_wer"], rule["fallback"])
            tracker.set_tags({"checkpoint_retenu": f"aucun ({rule['fallback']} gardé)"})
            tracker.log_metrics({"cost/train_seconds": cost["train_seconds"],
                                 "cost/val_final_seconds": t_val,
                                 "cost/gpu_peak_gb": max(cost["gpu_peak_gb"], gpu_peak_memory_gb())})
            summary = {"experiment_id": exp, "run_id": tracker.run_id, "final_step": final_step,
                       "resumed_from": str(last) if last else None, "checkpoint": None,
                       "garde": rule["fallback"], "selection": None, "candidats": table, "cost": cost,
                       "augment_stats": aug_stats}
            _write_json(out / (TRIAL_FILE if trial else DONE_FILE), summary)
            return summary
        sel_path = out / best["checkpoint"]
        tracker.set_tags({"checkpoint_retenu": best["checkpoint"]})
        tracker.log_metrics({"selection/step": best["step"],
                             **{f"selection/{k}": v for k, v in best.items() if k.endswith("_wer")}})
        log.info("Checkpoint retenu (%s) : %s", "meilleur WER bruité sous condition, D055" if rule else
                 "meilleur WER sur la validation propre complète", best)

        if trial:  # essai : ni Model Registry, ni test, ni termine.json
            cost["gpu_peak_gb"] = max(cost["gpu_peak_gb"], gpu_peak_memory_gb())
            tracker.log_metrics({"cost/train_seconds": cost["train_seconds"],
                                 "cost/val_final_seconds": t_val, "cost/gpu_peak_gb": cost["gpu_peak_gb"]})
            summary = {"experiment_id": exp, "essai": True, "run_id": tracker.run_id,
                       "final_step": final_step, "resumed_from": str(last) if last else None,
                       "checkpoint": best["checkpoint"], "selection": best, "timing": times,
                       "val_final_seconds": t_val, "cost": cost, "augment_stats": aug_stats,
                       "eval_history": [h for h in history if "eval_wer" in h]}
            _write_json(out / TRIAL_FILE, summary)
            return summary

        # ------------------------------------------------------------ registre
        version = None
        reg = cfg.get("registry") or {}
        if reg.get("enabled"):
            m32, proc = load_checkpoint(sel_path, cfg, "cpu")
            version = tracker.register_model(m32, proc, reg["name"])
            del m32

        # ------------------------------------------------------------ test (une seule fois)
        model, proc = load_checkpoint(sel_path, cfg, device, dtype)
        rows, t_test = evaluate_sets(
            load_test_sets(cfg), model, proc, cfg, device, dtype, out_dir=res_dir,
            file_prefix=f"{short}_", log_metrics=tracker.log_metrics,
            log_artifact=tracker.log_artifact)
        metrics_file = res_dir / f"{short}_metrics.csv"
        pd.DataFrame(rows).to_csv(metrics_file, index=False)
        tracker.log_artifact(str(metrics_file))

        # ------------------------------------------------------------ coûts
        cost["gpu_peak_gb"] = max(cost["gpu_peak_gb"], gpu_peak_memory_gb())
        trainable, total = params
        tracker.log_metrics({
            "cost/params_trained": float(trainable), "cost/params_total": float(total),
            "cost/params_trained_pct": 100.0 * trainable / total if total else 0.0,
            "cost/train_seconds": cost["train_seconds"],
            "cost/eval_seconds": t_test,              # même définition qu'E0 : transcription des tests
            "cost/val_final_seconds": t_val,
            "cost/gpu_peak_gb": cost["gpu_peak_gb"],
        })
        summary = {"experiment_id": exp, "run_id": tracker.run_id, "final_step": final_step,
                   "resumed_from": str(last) if last else None, "checkpoint": best["checkpoint"],
                   "selection": best, "registry_version": version,
                   "test": {r["split"]: r["wer"] for r in rows}, "cost": cost,
                   "augment_stats": aug_stats}
        _write_json(done, summary)
    return summary
