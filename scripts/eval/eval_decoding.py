"""Évalue E4c (modèle « production ») avec un décodage amélioré, sans entraînement (D056).

  python scripts/eval/eval_decoding.py --exp configs/experiments/e4c_beam5.yaml --output-dir /kaggle/working/beam5
  python scripts/eval/eval_decoding.py --exp ... --max-eval-samples 50 --no-tracking   # essai rapide

1. Charge le modèle depuis le Model Registry (version et run vérifiés ; registre inchangé).
2. Glouton sur la validation propre complète : doit redonner le WER d'E4c (± tolerance), sinon arrêt.
3. Glouton sur la validation bruitée, puis nouveau décodage sur la validation propre et bruitée.
4. Règle D025 : retenu seulement s'il améliore le WER bruité moyen sans dégrader le WER propre.
5. Seulement s'il est retenu : les 8 jeux de test, une seule fois, avec le nouveau décodage.
Run MLflow séparé « E4c-beam5 ». Résumé dans <output-dir>/termine.json (pas de relance s'il existe).
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # un seul GPU (D037), avant d'importer torch

import argparse  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

from sawti_asr.config import load_config, set_seed  # noqa: E402
from sawti_asr.evaluate.decoding import retained  # noqa: E402
from sawti_asr.evaluate.runner import evaluate_sets, load_test_sets, load_validation_sets  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("eval_decoding")
DONE = "termine.json"
ESSAI = "essai.json"


def load_registry_model(cfg, device, dtype):
    """Modèle E4c du registre (fichiers « model/ » du log mlflow.transformers), après vérification."""
    import mlflow
    from mlflow.tracking import MlflowClient
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    from sawti_asr.train.model import set_language

    src = cfg["source_model"]
    mv = MlflowClient().get_model_version(src["registry"], str(src["version"]))
    if mv.run_id != src["run_id"]:
        raise RuntimeError(f"{src['registry']} v{src['version']} vient du run {mv.run_id}, attendu {src['run_id']}")
    path = mlflow.artifacts.download_artifacts(
        artifact_uri=f"models:/{src['registry']}/{src['version']}/model", dst_path=tempfile.mkdtemp())
    model = WhisperForConditionalGeneration.from_pretrained(path)
    processor = WhisperProcessor.from_pretrained(cfg["model"]["name"])
    set_language(model, processor, cfg)
    model.config.use_cache = True
    log.info("Modèle chargé du registre : %s version %s (run %s)", src["registry"], src["version"], mv.run_id)
    return model.to(device, dtype).eval(), processor


def summary_of(rows):
    out = {f"{r['split']}_wer": r["wer"] for r in rows}
    noisy = [r["wer"] for r in rows if r["split"].startswith("validation_noisy_")]
    if noisy:
        out["validation_noisy_mean_wer"] = sum(noisy) / len(noisy)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--max-eval-samples", type=int, help="extraits par jeu (essai : pas de contrôle, pas de test)")
    ap.add_argument("--no-tracking", action="store_true")
    a = ap.parse_args()

    import pandas as pd
    import torch

    cfg = load_config("configs/base.yaml", "configs/data.yaml", a.exp)
    trial = bool(a.max_eval_samples)
    if trial:
        cfg["eval"]["max_samples"] = a.max_eval_samples
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / DONE).exists():
        log.warning("%s existe : rien n'est relancé (le test ne se mesure qu'une fois, D025).", out / DONE)
        return
    if torch.cuda.device_count() > 1:
        raise RuntimeError("Plusieurs GPU visibles (D037).")
    set_seed(int(cfg["seed"]))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    exp, dec, ref = cfg["experiment_id"], cfg["decoding"], cfg["reference"]
    res = Path(cfg["paths"]["results"]) / exp.lower()
    res.mkdir(parents=True, exist_ok=True)

    import mlflow

    from sawti_asr.tracking.mlflow_utils import flatten, gpu_peak_memory_gb, reset_gpu_peak_memory, setup_mlflow

    if a.no_tracking:
        mlflow.set_tracking_uri((Path(tempfile.mkdtemp()) / "mlflow.db").as_uri().replace("file:", "sqlite:", 1))  # jeté
    else:
        setup_mlflow(cfg["mlflow"]["experiment"])
    t_all = time.time()
    with mlflow.start_run(run_name=exp + ("-essai" if trial else "")) as run:
        mlflow.set_tags({"experiment_id": exp, "source_model": f"{cfg['source_model']['registry']} "
                         f"v{cfg['source_model']['version']}", "entrainement": "aucun"})
        mlflow.log_params(flatten(cfg))
        reset_gpu_peak_memory()
        model, proc = load_registry_model(cfg, device, dtype)

        def ev(sets, tag, decoding, out_dir=None, prefix="", with_ci=False):
            def lm(d, step):
                mlflow.log_metrics({f"{tag}/{k}": v for k, v in d.items()}, step=step)
            return evaluate_sets(sets, model, proc, cfg, device, dtype, out_dir=out_dir or res,
                                 file_prefix=prefix or f"{tag}_", log_metrics=lm,
                                 log_artifact=mlflow.log_artifact, with_ci=with_ci, decoding=decoding)

        val = load_validation_sets(cfg)
        clean = {"validation": val.pop("validation")}
        times = {}
        # 1) contrôle de départ : glouton sur la validation propre complète
        rows_g, times["glouton_validation_propre"] = ev(clean, "glouton", None)
        g = summary_of(rows_g)
        ecart = g["validation_wer"] - float(ref["validation_wer"])
        log.info("Contrôle : WER glouton %.4f, attendu %.4f (écart %+.4f)", g["validation_wer"],
                 ref["validation_wer"], ecart)
        summary = {"experiment_id": exp, "run_id": run.info.run_id, "essai": trial, "decoding": dec,
                   "controle": {"validation_wer": g["validation_wer"], "attendu": ref["validation_wer"],
                                "ecart": ecart}}
        if not trial and abs(ecart) > float(ref["tolerance"]):
            summary["verdict"] = "arret : le modèle du registre ne redonne pas le WER d'E4c"
            mlflow.set_tags({"verdict": "arret_controle"})
            (out / DONE).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            raise SystemExit(summary["verdict"])
        # 2) glouton sur la validation bruitée ; 3) nouveau décodage sur toute la validation
        rows, t = ev(val, "glouton", None)
        rows_g += rows
        times["glouton_validation_bruitee"] = t
        rows_b, times["faisceau_validation"] = ev({**clean, **val}, "beam5", dec)
        g, b = summary_of(rows_g), summary_of(rows_b)
        table = pd.DataFrame([{"decodage": "glouton", **g}, {"decodage": "beam5", **b}])
        table.to_csv(res / "decodage_validation.csv", index=False)
        mlflow.log_artifact(str(res / "decodage_validation.csv"), "analyses")
        mlflow.log_metrics({f"validation_noisy_mean/{k}": v["validation_noisy_mean_wer"]
                            for k, v in (("glouton", g), ("beam5", b))})
        ok = retained(g, b)
        summary.update(validation={"glouton": g, "beam5": b}, retenu=ok)
        mlflow.set_tags({"decodage_retenu": "oui" if ok else "non"})
        log.info("Validation : glouton %.4f / %.4f ; beam5 %.4f / %.4f -> %s", g["validation_wer"],
                 g["validation_noisy_mean_wer"], b["validation_wer"], b["validation_noisy_mean_wer"],
                 "RETENU" if ok else "non retenu : pas de test")
        # 4) test, une seule fois, seulement si retenu (et jamais pour un essai)
        if ok and not trial:
            short = cfg["model"]["name"].split("/")[-1]
            rows_t, times["faisceau_test"] = ev(load_test_sets(cfg), "test", dec, prefix=f"{short}_",
                                                with_ci=True)
            pd.DataFrame(rows_t).to_csv(res / f"{short}_metrics.csv", index=False)
            mlflow.log_artifact(str(res / f"{short}_metrics.csv"))
            summary["test"] = {r["split"]: r["wer"] for r in rows_t}
            mlflow.log_metrics({"cost/eval_seconds": times["faisceau_test"]})
        summary["secondes"] = {**times, "total": time.time() - t_all}
        summary["gpu_peak_gb"] = gpu_peak_memory_gb()
        mlflow.log_metrics({f"time/{k}": v for k, v in times.items()} | {"cost/gpu_peak_gb": summary["gpu_peak_gb"]})
    texte = json.dumps(summary, indent=2, ensure_ascii=False)
    name = ESSAI if trial else DONE  # un essai ne bloque jamais le vrai run
    (out / name).write_text(texte, encoding="utf-8")
    (res / name).write_text(texte, encoding="utf-8")  # copié dans la sortie du notebook
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
