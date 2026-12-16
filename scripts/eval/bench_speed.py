"""Mesure de vitesse de l'entraînement (D048) : où passe le temps d'un pas ?

  python scripts/eval/bench_speed.py --exp configs/experiments/e1_fullft.yaml --label diagnostic

Ne touche ni aux données ni aux jeux de test, n'écrit rien dans le Model Registry.
Quatre mesures, sur le train seulement :
  A. CPU, un extrait à la fois : lecture de l'audio, features log-Mel, étiquettes ;
  B. lecture seule (DataLoader, sans GPU) avec 0, 2 ou 4 processus de lecture ;
  C. écriture d'une métrique dans MLflow (DagsHub) : durée d'un appel ;
  D. vrais pas d'entraînement (Trainer, sans évaluation ni checkpoint) : temps réel
     par pas (entre deux fins de pas) et temps de calcul seul (début -> fin du pas).
Configurations D : « w<N>[p]-<mlflow|off> » : N processus de lecture, p = processus
gardés (persistent_workers), mlflow = journal MLflow à chaque pas comme dans E1 v1.
Résultat : results/bench/vitesse_<label>.json.
"""
import os

# Un seul GPU, comme scripts/train/train.py (D037).
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import argparse  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from sawti_asr.config import load_config, set_seed  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("bench")
BASE = ["configs/base.yaml", "configs/data.yaml", "configs/augment/forte.yaml"]
SR = 16000


def stats(values) -> dict:
    v = np.asarray(values, float)
    if not len(v):
        return {"n": 0}
    return {"n": int(len(v)), "mean": round(float(v.mean()), 4), "median": round(float(np.median(v)), 4),
            "p90": round(float(np.quantile(v, 0.9)), 4), "max": round(float(v.max()), 4)}


def bench_cpu(train, processor, n: int, seed: int) -> dict:
    """A. Temps CPU par extrait, dans le processus principal."""
    fe, tok = processor.feature_extractor, processor.tokenizer
    idx = np.random.default_rng(seed).choice(len(train), n, replace=False)
    t_read, t_feat, t_tok, dur = [], [], [], []
    for i in idx:
        t0 = time.perf_counter()
        ex = train[int(i)]
        y = np.asarray(ex["audio"]["array"], dtype=np.float32)
        t1 = time.perf_counter()
        fe(y, sampling_rate=SR, return_tensors="np")
        t2 = time.perf_counter()
        tok(ex["text"], truncation=True, max_length=448)
        t3 = time.perf_counter()
        t_read.append(t1 - t0), t_feat.append(t2 - t1), t_tok.append(t3 - t2)
        dur.append(len(y) / SR)
    return {"lecture_audio_s": stats(t_read), "features_logmel_s": stats(t_feat),
            "etiquettes_s": stats(t_tok), "duree_audio_s": stats(dur),
            "sampling_rate": int(train[int(idx[0])]["audio"]["sampling_rate"])}


def bench_loader(train_ds, collator, workers: int, persistent: bool, batch: int, n_batches: int) -> dict:
    """B. Débit de la lecture seule (lots de `batch` extraits, ordre aléatoire)."""
    import torch
    from torch.utils.data import DataLoader

    g = torch.Generator().manual_seed(0)
    dl = DataLoader(train_ds, batch_size=batch, shuffle=True, generator=g, collate_fn=collator,
                    num_workers=workers, persistent_workers=persistent and workers > 0,
                    pin_memory=torch.cuda.is_available())
    times, t = [], time.perf_counter()
    t_start = t
    for k, _ in enumerate(dl):
        now = time.perf_counter()
        times.append(now - t)
        t = now
        if k + 1 >= n_batches:
            break
    return {"workers": workers, "persistent": persistent, "premier_lot_s": round(times[0], 3),
            "par_lot_s": stats(times[2:]), "total_s": round(time.perf_counter() - t_start, 2)}


def bench_mlflow(cfg: dict, out: Path, n: int) -> dict:
    """C. Durée d'un appel mlflow.log_metrics vers DagsHub (run « e1-bench-vitesse »)."""
    from sawti_asr.tracking.tracker import Tracker

    tracker = Tracker(True, cfg["mlflow"]["experiment"], "e1-bench-vitesse", out / "mlflow")
    times = []
    with tracker:
        tracker.set_tags({"essai": True, "bench": "vitesse"})
        for k in range(n):
            t0 = time.perf_counter()
            tracker.log_metrics({"bench/latence": float(k)}, step=k)
            times.append(time.perf_counter() - t0)
    return {"appel_log_metrics_s": stats(times), "run_id": tracker.run_id}


def bench_trainer(cfg: dict, spec: str, steps: int, out: Path) -> dict:
    """D. Vrais pas d'entraînement, sans évaluation ni checkpoint."""
    import torch
    from datasets import load_from_disk
    from transformers import Seq2SeqTrainer, TrainerCallback

    from sawti_asr.tracking.tracker import Tracker, make_mlflow_callback
    from sawti_asr.train.data import SpeechCollator, make_transform
    from sawti_asr.train.model import load_for_training
    from sawti_asr.train.runner import make_timing_callback, training_arguments

    head, mode = spec.split("-")
    persistent = head.endswith("p")
    workers = int(head[1:].rstrip("p"))
    set_seed(int(cfg["seed"]))
    train = load_from_disk(cfg["paths"]["processed"])["train"]
    model, processor = load_for_training(cfg)
    augmenter = None
    if (cfg.get("augment") or {}).get("enabled"):  # E2, E4 : comme train/runner.py
        from sawti_asr.augment.augmenter import build_augmenter

        augmenter = build_augmenter(cfg, split="train")
    train_ds = train.with_transform(make_transform(processor, augmenter, int(cfg["train"].get("max_label_length", 448)),
                                                   int(cfg["seed"])))

    class Wall(TrainerCallback):
        def __init__(self):
            self.ends: list[float] = []

        def on_step_end(self, args, state, control, **kw):
            self.ends.append(time.perf_counter())

    wall = Wall()
    tracker = Tracker(mode == "mlflow", cfg["mlflow"]["experiment"], "e1-bench-vitesse", out / "mlflow")
    timing = make_timing_callback(tracker)
    args = training_arguments(cfg, out / spec, torch.cuda.is_available(), max_steps=steps,
                              eval_strategy="no", save_strategy="no", load_best_model_at_end=False,
                              dataloader_num_workers=workers,
                              dataloader_persistent_workers=persistent and workers > 0)
    with tracker:
        trainer = Seq2SeqTrainer(
            model=model, args=args, train_dataset=train_ds,
            data_collator=SpeechCollator(processor, model.config.decoder_start_token_id),
            callbacks=[make_mlflow_callback(tracker), timing, wall])
        t0 = time.perf_counter()
        trainer.train()
        total = time.perf_counter() - t0
    gaps = np.diff(wall.ends)[2:]  # sans les premiers pas (démarrage des processus)
    compute = timing.steps[3:]
    res = {"config": spec, "workers": workers, "persistent": persistent, "mlflow_par_pas": mode == "mlflow",
           "pas": steps, "total_s": round(total, 1), "pas_reel_s": stats(gaps), "calcul_seul_s": stats(compute),
           "attente_hors_calcul_s": round(float(np.mean(gaps) - np.mean(compute)), 4) if len(gaps) else None,
           "gpu_pic_go": round(torch.cuda.max_memory_allocated() / 1e9, 2) if torch.cuda.is_available() else None}
    del trainer, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--label", default="diagnostic")
    ap.add_argument("--out", default="/kaggle/working/bench" if os.path.isdir("/kaggle") else "checkpoints/bench")
    ap.add_argument("--cpu-samples", type=int, default=64)
    ap.add_argument("--loader", default="0,2,4", help="processus de lecture à mesurer (B) ; vide = pas de B")
    ap.add_argument("--loader-batches", type=int, default=25)
    ap.add_argument("--mlflow-calls", type=int, default=20, help="0 = pas de C")
    ap.add_argument("--trainer", default="w2-mlflow,w2-off,w4p-off", help="configurations D ; vide = pas de D")
    ap.add_argument("--steps", type=int, default=30)
    args = ap.parse_args()

    import torch
    from datasets import load_from_disk

    from sawti_asr.train.data import SpeechCollator, make_transform
    from sawti_asr.train.model import load_for_training

    cfg = load_config(*BASE, args.exp)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tc = cfg["train"]
    res = {"label": args.label, "cpu_count": os.cpu_count(), "torch_threads": torch.get_num_threads(),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "config_train": {k: tc.get(k) for k in ("per_device_train_batch_size", "dataloader_num_workers",
                                                   "dataloader_persistent_workers", "gradient_checkpointing",
                                                   "fp16", "logging_steps")}}
    train = load_from_disk(cfg["paths"]["processed"])["train"]
    _, processor = load_for_training(cfg)
    if args.cpu_samples:
        res["A_cpu"] = bench_cpu(train, processor, args.cpu_samples, int(cfg["seed"]))
        log.info("A : %s", res["A_cpu"])
    if args.loader:
        collator = SpeechCollator(processor, processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>"))
        ds = train.with_transform(make_transform(processor, None, int(tc.get("max_label_length", 448))))
        bsz = int(tc["per_device_train_batch_size"])
        res["B_lecture"] = []
        for w in args.loader.split(","):
            r = bench_loader(ds, collator, int(w.rstrip("p")), w.endswith("p"), bsz, args.loader_batches)
            res["B_lecture"].append(r)
            log.info("B : %s", r)
    if args.mlflow_calls:
        res["C_mlflow"] = bench_mlflow(cfg, out, args.mlflow_calls)
        log.info("C : %s", res["C_mlflow"])
    if args.trainer:
        res["D_entrainement"] = []
        for spec in args.trainer.split(","):
            r = bench_trainer(cfg, spec, args.steps, out)
            res["D_entrainement"].append(r)
            log.info("D : %s", r)
    dest = Path(cfg["paths"]["results"]) / "bench" / f"vitesse_{args.label}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
