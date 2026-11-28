"""Empreintes des jeux d'évaluation, IC par bootstrap, coûts (sans GPU)."""
import numpy as np
import pytest

from sawti_asr.evaluate.metrics import bootstrap_ci, compute_metrics, paired_gain_ci, utterance_counts
from sawti_asr.tracking.mlflow_utils import cost_metrics, log_cost

REFS = ["غادي نمشي للدار", "كيداير لاباس", "واش خاصنا ندورو", "شكرا بزاف"] * 10


def test_ic_contient_le_wer_et_graine_fixe():
    hyps = ["غادي نمشي", "كيداير لاباس", "واش ندورو", "شكرا"] * 10
    m = compute_metrics(REFS, hyps, with_ci=True)
    assert m["wer_ci_low"] <= m["wer"] <= m["wer_ci_high"]
    assert m["cer_ci_low"] <= m["cer"] <= m["cer_ci_high"]
    assert m == compute_metrics(REFS, hyps, with_ci=True)  # graine fixe


def test_ic_parfait_et_largeur():
    m = compute_metrics(REFS, REFS, with_ci=True)
    assert m["wer"] == m["wer_ci_low"] == m["wer_ci_high"] == 0
    e, t = np.array([1, 0] * 10), np.ones(20)
    petit = bootstrap_ci(e, t)
    grand = bootstrap_ci(np.tile(e, 20), np.ones(400))
    assert (grand[1] - grand[0]) < (petit[1] - petit[0])  # plus d'extraits, IC plus étroit


def test_gain_apparie():
    base = utterance_counts(REFS, ["غادي", "كيداير", "واش", "شكرا"] * 10)
    meilleur = utterance_counts(REFS, ["غادي نمشي", "كيداير لاباس", "واش خاصنا", "شكرا بزاف"] * 10)
    g = paired_gain_ci(base, meilleur)
    assert g["gain"] > 0 and g["gain_ci_low"] > 0
    pareil = paired_gain_ci(base, base)
    assert pareil["gain"] == pareil["gain_ci_low"] == pareil["gain_ci_high"] == 0
    with pytest.raises(ValueError):
        paired_gain_ci(base, utterance_counts(REFS[:4], REFS[:4]))


def test_couts():
    torch = pytest.importorskip("torch")
    model = torch.nn.Sequential(torch.nn.Linear(10, 10), torch.nn.Linear(10, 2))
    for p in model[0].parameters():
        p.requires_grad = False
    m = cost_metrics(model, trained=True, train_seconds=12, eval_seconds=3, gpu_peak_gb=0.0)
    assert m["cost/params_total"] == 132 and m["cost/params_trained"] == 22
    assert cost_metrics(model, trained=False)["cost/params_trained"] == 0  # E0
    recu = {}
    log_cost(model, trained=True, log_metrics=recu.update)
    assert set(recu) == {"cost/params_trained", "cost/params_total", "cost/params_trained_pct",
                         "cost/train_seconds", "cost/eval_seconds", "cost/gpu_peak_gb"}


def test_manifestes(tmp_path):
    datasets = pytest.importorskip("datasets")
    pytest.importorskip("soundfile")
    from sawti_asr.evaluate.manifests import ManifestMismatch, verify_manifests, write_manifests

    def jeu(decal=0.0):
        arr = [(0.1 * np.sin(np.arange(16000) / (5 + i)) + (decal if i == 1 else 0)).astype(np.float32) for i in range(3)]
        return datasets.Dataset.from_dict({"audio": [{"array": a, "sampling_rate": 16000} for a in arr],
                                           "text": ["ا", "ب", "ج"]}).cast_column("audio", datasets.Audio(sampling_rate=16000))
    assert verify_manifests({"test_x": jeu()}, tmp_path) == "absent"
    write_manifests({"test_x": jeu()}, tmp_path)
    assert verify_manifests({"test_x": jeu()}, tmp_path) == "ok"
    with pytest.raises(ManifestMismatch, match="1 extraits différents"):
        verify_manifests({"test_x": jeu(decal=0.01)}, tmp_path)
    with pytest.raises(ManifestMismatch, match="absent du disque"):
        verify_manifests({}, tmp_path)
