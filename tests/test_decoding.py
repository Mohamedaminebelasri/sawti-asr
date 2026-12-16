"""Décodage amélioré (D056) : plafond de jetons, règle de choix, ordre des prédictions, script."""
import importlib.util
import json
import os
from pathlib import Path

import pytest

from sawti_asr.evaluate.decoding import (MAX_NEW_TOKENS_CAP, durations_of, generate_kwargs,
                                         max_new_tokens_for, retained)

DEC = {"num_beams": 5, "no_repeat_ngram_size": 4, "tokens_per_second": 5, "extra_tokens": 10}


def test_plafond_de_jetons():
    assert max_new_tokens_for([2.0], DEC) == 20           # 5 × 2 + 10
    assert max_new_tokens_for([1.0, 3.01, 2.5], DEC) == 26  # le plus long du lot, arrondi au-dessus
    assert max_new_tokens_for([30.0], DEC) == 160
    assert max_new_tokens_for([1000.0], DEC) == MAX_NEW_TOKENS_CAP
    kw = generate_kwargs(DEC, [4.0])
    assert kw == {"num_beams": 5, "no_repeat_ngram_size": 4, "do_sample": False, "max_new_tokens": 30}


def test_plafond_fixe_du_glouton():
    fixe = {"num_beams": 5, "no_repeat_ngram_size": 4, "max_new_tokens": 225}  # 2e essai (D056)
    assert max_new_tokens_for([2.0], fixe) == 225
    assert max_new_tokens_for([1000.0], fixe) == 225
    assert max_new_tokens_for([2.0], {**fixe, "max_new_tokens": 9999}) == MAX_NEW_TOKENS_CAP
    assert generate_kwargs(fixe, [4.0])["max_new_tokens"] == 225


def test_regle_d025_du_decodage():
    g = {"validation_wer": 0.504, "validation_noisy_mean_wer": 0.690}
    assert retained(g, {"validation_wer": 0.504, "validation_noisy_mean_wer": 0.689})
    assert retained(g, {"validation_wer": 0.500, "validation_noisy_mean_wer": 0.680})
    assert not retained(g, {"validation_wer": 0.505, "validation_noisy_mean_wer": 0.600})  # propre dégradé
    assert not retained(g, {"validation_wer": 0.400, "validation_noisy_mean_wer": 0.690})  # bruité égal


def test_durees():
    from datasets import Dataset

    ds = Dataset.from_dict({"audio": [{"array": [0.0] * 8000, "sampling_rate": 16000}], "text": ["a"]})
    assert durations_of(ds) == [0.5]
    assert durations_of(ds.add_column("duration", [1.25])) == [1.25]


class _Proc:
    class feature_extractor:  # noqa: N801
        def __new__(cls, arrays, sampling_rate, return_tensors):
            import torch

            class F:
                input_features = torch.tensor([[a[0]] for a in arrays])
            return F

    @staticmethod
    def batch_decode(ids, skip_special_tokens=True):
        return [str(int(i[0])) for i in ids]


class _Model:
    def __init__(self):
        self.calls = []

    def generate(self, feats, **kw):
        self.calls.append(kw)
        return feats.round().long()


def test_ordre_des_predictions_et_arguments():
    from datasets import Dataset

    from sawti_asr.evaluate.runner import transcribe

    lens = [3.0, 1.0, 2.0, 0.5, 4.0]
    ds = Dataset.from_dict({"audio": [{"array": [float(i)] * 10, "sampling_rate": 16000} for i in range(5)],
                            "duration": lens, "text": list("abcde")})
    cfg = {"eval": {"batch_size": 2, "max_new_tokens": 225}, "model": {"language": "ar", "task": "transcribe"}}
    m = _Model()
    preds = transcribe(ds, m, _Proc, cfg, "cpu", None, decoding=DEC)
    assert preds == ["0", "1", "2", "3", "4"]                # ordre du jeu retrouvé
    assert [c["max_new_tokens"] for c in m.calls] == [15, 25, 30]  # lots triés par durée
    assert all(c["num_beams"] == 5 and c["no_repeat_ngram_size"] == 4 and c["language"] == "ar" for c in m.calls)
    g = _Model()
    assert transcribe(ds, g, _Proc, cfg, "cpu", None) == ["0", "1", "2", "3", "4"]
    assert g.calls[0] == {"language": "ar", "task": "transcribe", "max_new_tokens": 225}  # glouton inchangé


# ---------------------------------------------------------------- scripts/eval/eval_decoding.py
def _script():
    old = os.environ.get("CUDA_VISIBLE_DEVICES")
    spec = importlib.util.spec_from_file_location("eval_decoding", Path("scripts/eval/eval_decoding.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    os.environ["CUDA_VISIBLE_DEVICES"] = old if old is not None else ""  # garder les GPU masqués (conftest)
    return mod


def _run(tmp_path, monkeypatch, wer, argv=()):
    """Lance main() avec un faux modèle : `wer[(tag, split)]` donne le WER de chaque évaluation."""
    mod = _script()
    calls = []

    def fake_eval(sets, model, proc, cfg, device, dtype, out_dir=None, file_prefix="", log_metrics=None,
                  log_artifact=None, with_ci=True, step=None, decoding=None):
        tag = "test" if file_prefix.startswith("whisper") else ("beam5" if decoding else "glouton")
        calls.append((tag, list(sets)))
        return [{"split": s, "wer": wer.get((tag, s), 0.5), "cer": 0.2, "n": 1} for s in sets], 1.0

    monkeypatch.setattr(mod, "evaluate_sets", fake_eval)
    monkeypatch.setattr(mod, "load_registry_model", lambda cfg, d, t: (None, None))
    noisy = [f"validation_noisy_snr_{s}" for s in (20, 10, 5, 0)]
    monkeypatch.setattr(mod, "load_validation_sets", lambda cfg: {k: [1] for k in ["validation", *noisy]})
    monkeypatch.setattr(mod, "load_test_sets", lambda cfg: {"test_clean_doda": [1]})
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    from sawti_asr.config import load_config

    cfg = load_config("configs/base.yaml", "configs/data.yaml", "configs/experiments/e4c_beam5.yaml")
    cfg["paths"]["results"] = str(tmp_path / "results")
    monkeypatch.setattr(mod, "load_config", lambda *a: cfg)
    monkeypatch.setattr("sys.argv", ["x", "--exp", "e", "--output-dir", str(tmp_path / "out"), "--no-tracking", *argv])
    return mod, calls


def _greedy(clean=0.50405731413115, noisy=0.69):
    w = {("glouton", "validation"): clean}
    w.update({("glouton", f"validation_noisy_snr_{s}"): noisy for s in (20, 10, 5, 0)})
    return w


def test_script_retenu_alors_test(tmp_path, monkeypatch):
    w = _greedy()
    w.update({("beam5", "validation"): 0.50})
    w.update({("beam5", f"validation_noisy_snr_{s}"): 0.68 for s in (20, 10, 5, 0)})
    mod, calls = _run(tmp_path, monkeypatch, w)
    mod.main()
    done = json.loads((tmp_path / "out" / "termine.json").read_text(encoding="utf-8"))
    assert done["retenu"] is True and "test" in done
    assert [c[0] for c in calls] == ["glouton", "glouton", "beam5", "test"]
    assert calls[0][1] == ["validation"]                        # contrôle de départ d'abord
    assert (tmp_path / "results" / "e4c-beam5" / "termine.json").exists()


def test_script_non_retenu_pas_de_test(tmp_path, monkeypatch):
    w = _greedy()
    w.update({("beam5", "validation"): 0.51})                    # propre dégradé
    w.update({("beam5", f"validation_noisy_snr_{s}"): 0.60 for s in (20, 10, 5, 0)})
    mod, calls = _run(tmp_path, monkeypatch, w)
    mod.main()
    done = json.loads((tmp_path / "out" / "termine.json").read_text(encoding="utf-8"))
    assert done["retenu"] is False and "test" not in done
    assert "test" not in [c[0] for c in calls]
    mod.main()                                                   # termine.json existe : rien n'est relancé
    assert len(calls) == 3


def test_script_controle_echoue(tmp_path, monkeypatch):
    mod, calls = _run(tmp_path, monkeypatch, _greedy(clean=0.52))
    with pytest.raises(SystemExit):
        mod.main()
    assert [c[0] for c in calls] == ["glouton"]
    assert "arret" in json.loads((tmp_path / "out" / "termine.json").read_text(encoding="utf-8"))["verdict"]


def test_notebook_kaggle_sans_entrainement(tmp_path):
    spec = importlib.util.spec_from_file_location("mk", Path("scripts/kaggle/make_kernel.py"))
    mk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mk)
    d = mk.make_kernel("sawti-eval-beam5", "configs/experiments/e4c_beam5.yaml", dest_root=tmp_path,
                       script="scripts/eval/eval_decoding.py")
    meta = json.loads((d / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"].endswith("/sawti-eval-beam5") and meta["enable_gpu"] is True
    src = (d / "sawti_run.ipynb").read_text(encoding="utf-8")
    assert "scripts/eval/eval_decoding.py --exp configs/experiments/e4c_beam5.yaml --output-dir /kaggle/working/beam5" in src
    assert "scripts/train/train.py" not in src and "checkpoint-*" not in src
