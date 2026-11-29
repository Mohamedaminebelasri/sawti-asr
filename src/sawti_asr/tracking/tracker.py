"""Suivi d'un run : MLflow (DagsHub), ou en mémoire pour les tests (enabled=False).

À la reprise après une coupure, le même run MLflow est rouvert : son identifiant
est écrit dans `<output_dir>/mlflow_run_id.txt`.
"""
from __future__ import annotations

import logging
from pathlib import Path

from .mlflow_utils import flatten, setup_mlflow

log = logging.getLogger(__name__)

RUN_ID_FILE = "mlflow_run_id.txt"


class Tracker:
    def __init__(self, enabled: bool, experiment: str, run_name: str, output_dir: str | Path):
        self.enabled = enabled
        self.experiment, self.run_name = experiment, run_name
        self.run_id_file = Path(output_dir) / RUN_ID_FILE
        self.metrics: list[tuple[str, float, int | None]] = []  # aussi rempli avec MLflow
        self.params: dict[str, str] = {}
        self.tags: dict[str, str] = {}
        self.run_id: str | None = None

    # ------------------------------------------------------------------ run
    def __enter__(self):
        if not self.enabled:
            return self
        import mlflow

        setup_mlflow(self.experiment)
        old = self.run_id_file.read_text().strip() if self.run_id_file.exists() else None
        run = mlflow.start_run(run_id=old) if old else mlflow.start_run(run_name=self.run_name)
        self.run_id = run.info.run_id
        self.run_id_file.parent.mkdir(parents=True, exist_ok=True)
        self.run_id_file.write_text(self.run_id)
        log.info("Run MLflow %s (%s)", self.run_id, "repris" if old else "nouveau")
        return self

    def __exit__(self, *exc):
        if self.enabled:
            import mlflow

            mlflow.end_run(status="FAILED" if exc[0] else "FINISHED")
        return False

    # ------------------------------------------------------------------ logs
    def log_params(self, cfg: dict) -> None:
        p = flatten(cfg)
        self.params.update(p)
        if self.enabled:
            import mlflow

            try:
                mlflow.log_params(p)
            except Exception as e:  # reprise avec un paramètre changé (ex. max_steps)
                log.warning("Paramètres MLflow non réécrits : %s", e)

    def set_tags(self, tags: dict) -> None:
        self.tags.update({k: str(v) for k, v in tags.items()})
        if self.enabled:
            import mlflow

            mlflow.set_tags(tags)

    def log_metrics(self, metrics: dict, step: int | None = None) -> None:
        clean = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}
        self.metrics += [(k, v, step) for k, v in clean.items()]
        if self.enabled and clean:
            import mlflow

            mlflow.log_metrics(clean, step=step)

    def log_artifact(self, path: str, artifact_path: str | None = None) -> None:
        if self.enabled:
            import mlflow

            mlflow.log_artifact(path, artifact_path)

    def last(self, key: str):
        """Dernière valeur enregistrée d'une métrique (tests)."""
        vals = [v for k, v, _ in self.metrics if k == key]
        return vals[-1] if vals else None

    # ------------------------------------------------------------------ modèle
    def register_model(self, model, processor, registered_name: str) -> str | None:
        """Enregistre le modèle choisi dans le Model Registry MLflow ; renvoie sa version."""
        if not self.enabled or not registered_name:
            return None
        import mlflow

        info = mlflow.transformers.log_model(
            transformers_model={"model": model, "tokenizer": processor.tokenizer,
                                "feature_extractor": processor.feature_extractor},
            name="model", task="automatic-speech-recognition",
            registered_model_name=registered_name)
        version = getattr(info, "registered_model_version", None)
        log.info("Modèle enregistré : %s, version %s", registered_name, version)
        return None if version is None else str(version)


def make_mlflow_callback(tracker: Tracker):
    """Callback du Trainer : perte, taux d'apprentissage et WER de validation, par pas.

    Noms : train/<clé> pour l'entraînement, val_train/<clé> pour l'évaluation faite
    pendant l'entraînement (validation propre ou son sous-ensemble fixe, D037).
    """
    from transformers import TrainerCallback

    class MlflowLogger(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if not state.is_world_process_zero or not logs:
                return control
            out = {}
            for k, v in logs.items():
                if not isinstance(v, (int, float)):
                    continue
                out[f"val_train/{k[5:]}" if k.startswith("eval_") else f"train/{k}"] = v
            tracker.log_metrics(out, step=state.global_step)
            return control

    return MlflowLogger()
