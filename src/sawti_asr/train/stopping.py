"""Règles d'arrêt de l'entraînement.

- classique (E1 à E4b, D047) : `train.early_stopping_patience` évaluations sans progrès du WER ;
- lissée (E4c, D055) : section `train.smoothed_stopping` ; WER lissé = moyenne des `window`
  dernières évaluations, pas d'arrêt avant `min_epochs`, patience en époques ;
- aucune (E5, D055) : ni l'une ni l'autre.
La règle lissée ne décide que de l'ARRÊT : les checkpoints restent classés par WER brut.
"""
from __future__ import annotations


def smoothed_scores(scores: dict[int, float], window: int) -> dict[int, float]:
    """{pas: moyenne des `window` dernières évaluations} ; rien avant `window` évaluations."""
    steps = sorted(scores)
    return {s: sum(scores[x] for x in steps[i - window + 1:i + 1]) / window
            for i, s in enumerate(steps) if i + 1 >= window}


def should_stop(scores: dict[int, float], steps_per_epoch: float, window: int,
                min_epochs: float, patience_epochs: float) -> bool:
    """Vrai si, après `min_epochs`, le meilleur WER lissé date d'au moins `patience_epochs`."""
    sm = smoothed_scores(scores, window)
    if not sm:
        return False
    now = max(sm)
    if now < min_epochs * steps_per_epoch:
        return False
    best = min(sm, key=lambda s: (sm[s], s))
    return now - best >= patience_epochs * steps_per_epoch


def make_smoothed_stopping_callback(window: int, min_epochs: float, patience_epochs: float):
    """Callback du Trainer. Sans état propre : tout est relu dans l'historique, donc la règle
    donne la même décision après une reprise."""
    from transformers import TrainerCallback

    from .checkpoints import METRIC
    from .checkpoints import scores as read_scores

    class SmoothedStopping(TrainerCallback):
        def on_evaluate(self, args, state, control, metrics=None, **kw):
            sc = read_scores(state.log_history)
            if metrics and METRIC in metrics:
                sc[state.global_step] = float(metrics[METRIC])
            if state.epoch and should_stop(sc, state.global_step / state.epoch, window,
                                           min_epochs, patience_epochs):
                control.should_training_stop = True
            return control

    return SmoothedStopping()


def stopping_callbacks(tc: dict) -> list:
    """Callbacks d'arrêt pour la section `train` de la config."""
    sm = tc.get("smoothed_stopping")
    patience = tc.get("early_stopping_patience")
    if sm and patience:
        raise ValueError("Une seule règle d'arrêt : smoothed_stopping OU early_stopping_patience")
    if sm:
        return [make_smoothed_stopping_callback(int(sm["window"]), float(sm["min_epochs"]),
                                                float(sm["patience_epochs"]))]
    if patience:
        from transformers import EarlyStoppingCallback

        return [EarlyStoppingCallback(early_stopping_patience=int(patience))]
    return []
