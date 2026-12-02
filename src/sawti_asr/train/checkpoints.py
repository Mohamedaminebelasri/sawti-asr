"""Checkpoints : WER de chacun, garder les meilleurs, retrouver le dernier (reprise)."""
from __future__ import annotations

import logging
import re
import shutil
from pathlib import Path

log = logging.getLogger(__name__)

_PATTERN = re.compile(r"^checkpoint-(\d+)$")
METRIC = "eval_wer"


def list_checkpoints(output_dir: str | Path) -> dict[int, Path]:
    """{pas: dossier} des checkpoints présents."""
    out = {}
    d = Path(output_dir)
    if d.exists():
        for p in d.iterdir():
            m = _PATTERN.match(p.name)
            if m and p.is_dir():
                out[int(m.group(1))] = p
    return out


def last_checkpoint(output_dir: str | Path) -> Path | None:
    ck = list_checkpoints(output_dir)
    return ck[max(ck)] if ck else None


def scores(log_history: list[dict], metric: str = METRIC) -> dict[int, float]:
    """{pas: WER de validation} lus dans l'historique du Trainer."""
    return {int(h["step"]): float(h[metric]) for h in log_history if metric in h and "step" in h}


def best_checkpoints(output_dir: str | Path, log_history: list[dict], k: int) -> list[tuple[int, float, Path]]:
    """Les k checkpoints présents de plus petit WER : [(pas, WER, dossier)], du meilleur au moins bon."""
    sc = scores(log_history)
    ck = [(step, sc[step], p) for step, p in list_checkpoints(output_dir).items() if step in sc]
    return sorted(ck, key=lambda x: (x[1], x[0]))[:k]


def prune(output_dir: str | Path, log_history: list[dict], k: int, protect: list[str | Path] = ()) -> list[Path]:
    """Supprime les checkpoints hors des k meilleurs, sauf le dernier (reprise) et `protect`.

    Au plus k + 1 checkpoints restent sur le disque. Renvoie les dossiers supprimés.
    """
    ck = list_checkpoints(output_dir)
    if not ck:
        return []
    keep = {p.resolve() for _, _, p in best_checkpoints(output_dir, log_history, k)}
    keep.add(ck[max(ck)].resolve())
    keep |= {Path(p).resolve() for p in protect if p}
    removed = []
    for p in ck.values():
        if p.resolve() not in keep:
            shutil.rmtree(p, ignore_errors=True)
            removed.append(p)
    if removed:
        log.info("Checkpoints supprimés (hors des %d meilleurs) : %s", k, [p.name for p in removed])
    return removed


def candidates(output_dir: str | Path, log_history: list[dict], k: int | None) -> list[tuple]:
    """Checkpoints à réévaluer : les k meilleurs, ou TOUS si k est vide (E5, D055), y compris
    le dernier, qui peut ne pas avoir été évalué pendant l'entraînement (WER = NaN)."""
    if k:
        return best_checkpoints(output_dir, log_history, int(k))
    sc = scores(log_history)
    return [(s, sc.get(s, float("nan")), p) for s, p in sorted(list_checkpoints(output_dir).items())]


def select(table: list[dict], rule: dict | None) -> dict | None:
    """Checkpoint retenu, sur la validation complète seulement (jamais le test, D025).

    Sans règle : meilleur WER propre (D025). Avec `max_clean_wer` (E5, D055) : meilleur WER
    bruité moyen parmi ceux dont le WER propre ne dépasse pas ce seuil ; None si aucun.
    """
    if not rule:
        return min(table, key=lambda r: (r["validation_wer"], r["val_train_wer"], r["step"]))
    ok = [r for r in table if r["validation_wer"] <= float(rule["max_clean_wer"])]
    return min(ok, key=lambda r: (r["validation_noisy_mean_wer"], r["validation_wer"], r["step"])) if ok else None


def make_keep_best_callback(k: int):
    """Callback du Trainer : après chaque sauvegarde, ne garde que les k meilleurs + le dernier.

    Remplace `save_total_limit` du Trainer, qui garde les plus RÉCENTS (et le meilleur),
    pas les k meilleurs dont on a besoin pour la réévaluation finale (D037).
    """
    from transformers import TrainerCallback

    class KeepBestCheckpoints(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            if state.is_world_process_zero:
                prune(args.output_dir, state.log_history, k, protect=[state.best_model_checkpoint])
            return control

    return KeepBestCheckpoints()
