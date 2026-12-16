"""Entraînement (E1-E5) : quelques pas sur CPU avec un Whisper minuscule, et reprise.

Aucun téléchargement : le modèle (2 couches, d_model 16) et le tokenizer (octets +
jetons spéciaux de Whisper) sont construits localement ; l'audio est synthétique.
"""
import json

import numpy as np
import pytest

from sawti_asr.config import load_config
from sawti_asr.data.subset import proportional_counts, subset_indices, validation_for_training
from sawti_asr.train.checkpoints import best_checkpoints, prune

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

TEXTES = ["غادي نمشي للدار", "كيداير لاباس", "واش خاصنا ندورو", "شكرا بزاف", "مرحبا بيك", "فين ساكن"]


# ------------------------------------------------------------------ sous-ensemble (D037)
def test_sous_ensemble_proportionnel_et_fixe():
    sources = ["doda"] * 731 + ["moulsot"] * 630          # validation réelle (Hub, 29/11/2026)
    assert proportional_counts({"doda": 731, "moulsot": 630}, 600) == {"doda": 322, "moulsot": 278}
    idx = subset_indices(sources, 600, seed=42)
    assert len(idx) == 600 == len(set(idx)) and idx == sorted(idx)
    assert sum(i < 731 for i in idx) == 322
    assert idx == subset_indices(sources, 600, seed=42)    # graine fixe
    assert idx != subset_indices(sources, 600, seed=43)


def test_validation_entiere_si_petite():
    class Fake(list):
        def __getitem__(self, k):
            return [s for s in self] if k == "source" else list.__getitem__(self, k)

        def select(self, idx):
            return Fake(self[i] for i in idx)

    cfg = {"validation_eval": {"max_full": 1000, "subset_size": 600, "seed": 42}}
    petit = Fake(["doda"] * 1000)
    assert validation_for_training(petit, cfg) == (petit, "full")
    grand, kind = validation_for_training(Fake(["doda"] * 700 + ["moulsot"] * 400), cfg)
    assert kind == "subset" and len(grand) == 600


# ------------------------------------------------------------------ checkpoints
def test_garde_les_k_meilleurs_et_le_dernier(tmp_path):
    wer = {200: 0.9, 400: 0.5, 600: 0.7, 800: 0.6, 1000: 0.8}
    for s in wer:
        (tmp_path / f"checkpoint-{s}").mkdir()
    hist = [{"step": s, "eval_wer": w} for s, w in wer.items()] + [{"step": 1000, "loss": 1.0}]
    prune(tmp_path, hist, k=3)
    restants = sorted(int(p.name.split("-")[1]) for p in tmp_path.iterdir())
    assert restants == [400, 600, 800, 1000]               # 3 meilleurs + le dernier
    assert [s for s, _, _ in best_checkpoints(tmp_path, hist, 3)] == [400, 800, 600]


# ------------------------------------------------------------------ Whisper minuscule
def _tiny_whisper(dossier):
    from transformers import (GenerationConfig, WhisperConfig, WhisperFeatureExtractor,
                              WhisperForConditionalGeneration, WhisperProcessor, WhisperTokenizer)
    from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
    from transformers.models.whisper.tokenization_whisper import LANGUAGES

    vocab = {c: i for i, c in enumerate(bytes_to_unicode().values())}
    vocab["<|endoftext|>"] = len(vocab)
    (dossier / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (dossier / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    tok = WhisperTokenizer(str(dossier / "vocab.json"), str(dossier / "merges.txt"),
                           pad_token="<|endoftext|>")  # comme Whisper
    # Même ordre que Whisper : <|ar|> = <|startoftranscript|> + 1 + rang de "ar"
    speciaux = (["<|startoftranscript|>"] + [f"<|{c}|>" for c in LANGUAGES] +
                ["<|translate|>", "<|transcribe|>", "<|startoflm|>", "<|startofprev|>",
                 "<|nocaptions|>", "<|notimestamps|>"])
    tok.add_special_tokens({"additional_special_tokens": speciaux})
    ids = {t: tok.convert_tokens_to_ids(t) for t in speciaux + ["<|endoftext|>"]}
    processor = WhisperProcessor(feature_extractor=WhisperFeatureExtractor(), tokenizer=tok)

    eot, sot = ids["<|endoftext|>"], ids["<|startoftranscript|>"]
    cfg = WhisperConfig(vocab_size=len(tok), num_mel_bins=80, d_model=16,
                        encoder_layers=1, encoder_attention_heads=2, encoder_ffn_dim=32,
                        decoder_layers=1, decoder_attention_heads=2, decoder_ffn_dim=32,
                        max_source_positions=1500, max_target_positions=64,
                        pad_token_id=eot, bos_token_id=eot, eos_token_id=eot,
                        decoder_start_token_id=sot)
    torch.manual_seed(0)
    model = WhisperForConditionalGeneration(cfg)
    # Pas from_model_config : from_pretrained la recalculerait et perdrait lang_to_id.
    gc = GenerationConfig(decoder_start_token_id=sot, bos_token_id=eot, eos_token_id=eot,
                          pad_token_id=eot)
    gc.lang_to_id = {f"<|{c}|>": ids[f"<|{c}|>"] for c in LANGUAGES}
    gc.task_to_id = {"transcribe": ids["<|transcribe|>"], "translate": ids["<|translate|>"]}
    gc.no_timestamps_token_id = ids["<|notimestamps|>"]
    gc.is_multilingual = True
    gc.suppress_tokens, gc.begin_suppress_tokens = [], []
    gc.max_length = 64
    model.generation_config = gc
    model.save_pretrained(dossier)
    processor.save_pretrained(dossier)
    return dossier


def _audio_ds(n, source, seed):
    from datasets import Dataset

    from sawti_asr.data.prepare import features

    rng = np.random.default_rng(seed)
    rows = {"audio": [], "text": [], "source": [], "speaker": [], "duration": []}
    for i in range(n):
        rows["audio"].append({"array": (0.1 * rng.standard_normal(8000)).astype(np.float32),
                              "sampling_rate": 16000})
        rows["text"].append(TEXTES[i % len(TEXTES)])
        rows["source"].append(source if isinstance(source, str) else source[i % len(source)])
        rows["speaker"].append("x")
        rows["duration"].append(0.5)
    return Dataset.from_dict(rows, features=features(16000))


@pytest.fixture(scope="module")
def petit_projet(tmp_path_factory):
    from datasets import DatasetDict

    racine = tmp_path_factory.mktemp("projet")
    (racine / "whisper-minuscule").mkdir()
    model_dir = _tiny_whisper(racine / "whisper-minuscule")
    DatasetDict({
        "train": _audio_ds(8, "doda", 0),
        "validation": _audio_ds(6, ["doda", "moulsot"], 1),
        "test_clean_doda": _audio_ds(2, "doda", 2),
        "test_cs_moulsot": _audio_ds(2, "moulsot", 3),
    }).save_to_disk(str(racine / "processed"))
    DatasetDict({"snr_20": _audio_ds(2, "doda", 4)}).save_to_disk(str(racine / "test_noisy"))
    DatasetDict({"snr_20": _audio_ds(2, "doda", 5)}).save_to_disk(str(racine / "validation_noisy"))

    def cfg(**train):
        c = load_config("configs/base.yaml", "configs/data.yaml", "configs/augment/forte.yaml",
                        "configs/experiments/e1_fullft.yaml")
        c["model"]["name"] = str(model_dir)
        c["paths"].update(processed=str(racine / "processed"), noisy_test=str(racine / "test_noisy"),
                          noisy_validation=str(racine / "validation_noisy"),
                          results=str(racine / "results"))
        c["validation_eval"] = {"max_full": 4, "subset_size": 3, "seed": 42}  # 6 > 4 : sous-ensemble
        c["train"].update({"per_device_train_batch_size": 2, "gradient_accumulation_steps": 1,
                           "max_steps": 2, "eval_steps": 1, "save_steps": 1, "logging_steps": 1,
                           "fp16": False, "dataloader_num_workers": 0, "keep_best_checkpoints": 2,
                           "max_label_length": 32, **train})
        c["eval"].update(batch_size=2, max_new_tokens=5)
        c["registry"]["enabled"] = False
        return c

    return racine, cfg


def test_quelques_pas_puis_choix_et_test(petit_projet):
    from sawti_asr.train.runner import DONE_FILE, run_experiment

    racine, cfg = petit_projet
    out = racine / "run_court"
    s = run_experiment(cfg(), output_dir=out, tracking=False)
    assert s["final_step"] == 2 and s["resumed_from"] is None
    assert s["checkpoint"] in {"checkpoint-1", "checkpoint-2"}
    assert set(s["test"]) == {"test_clean_doda", "test_cs_moulsot", "test_noisy_snr_20"}
    assert "validation_wer" in s["selection"] and "validation_noisy_snr_20_wer" in s["selection"]
    assert len(list(out.glob("checkpoint-*"))) <= 3              # k = 2 meilleurs + le dernier
    assert (out / DONE_FILE).exists()
    assert (racine / "results" / "e1" / "checkpoints_validation.csv").exists()
    # Le test ne se mesure qu'une fois : un 2e appel renvoie le résumé sans rien relancer
    assert run_experiment(cfg(), output_dir=out, tracking=False) == json.loads(
        (out / DONE_FILE).read_text(encoding="utf-8"))


def test_reprise_depuis_le_dernier_checkpoint(petit_projet):
    from sawti_asr.train.runner import DONE_FILE, run_experiment

    racine, cfg = petit_projet
    out = racine / "run_reprise"
    run_experiment(cfg(max_steps=2), output_dir=out, tracking=False)
    (out / DONE_FILE).unlink()                                   # comme une session coupée
    s = run_experiment(cfg(max_steps=4), output_dir=out, tracking=False)
    assert s["resumed_from"] is not None and s["resumed_from"].endswith("checkpoint-2")
    assert s["final_step"] == 4
    etat = json.loads((out / "checkpoint-4" / "trainer_state.json").read_text(encoding="utf-8")) \
        if (out / "checkpoint-4").exists() else None
    assert etat is None or etat["global_step"] == 4


def test_lora_n_entraine_que_les_adaptateurs(petit_projet):
    pytest.importorskip("peft")
    from sawti_asr.tracking.mlflow_utils import count_parameters
    from sawti_asr.train.model import load_for_training

    _, cfg = petit_projet
    c = cfg()
    c["lora"] = {"r": 4, "alpha": 8, "dropout": 0.0, "target_modules": ["q_proj", "v_proj"]}
    model, _ = load_for_training(c)
    entraines, total = count_parameters(model)
    assert 0 < entraines < total
    assert all("lora_" in n for n, p in model.named_parameters() if p.requires_grad)


def test_essai_coupe_puis_repris_sans_test_ni_termine(petit_projet):
    from sawti_asr.train.runner import DONE_FILE, TRIAL_FILE, run_experiment

    racine, cfg = petit_projet
    out = racine / "run_essai"
    c = cfg(max_steps=4, eval_steps=2, save_steps=2)
    s1 = run_experiment(c, output_dir=out, tracking=False, trial=True, stop_after=2)
    assert s1["stopped_at"] == 2 and (out / "checkpoint-2").exists()
    assert not (out / TRIAL_FILE).exists()                      # coupé avant la fin
    s2 = run_experiment(cfg(max_steps=4, eval_steps=2, save_steps=2), output_dir=out,
                        tracking=False, trial=True)
    assert s2["resumed_from"].endswith("checkpoint-2") and s2["final_step"] == 4
    assert s2["essai"] and "test" not in s2 and s2["timing"]["n_steps"] == 2
    assert (out / TRIAL_FILE).exists() and not (out / DONE_FILE).exists()


# ------------------------------------------------------------------ vitesse (D048)
def test_mesure_de_vitesse_et_options_de_lecture(petit_projet, tmp_path):
    import importlib.util
    from pathlib import Path

    from datasets import load_from_disk

    from sawti_asr.train.model import load_for_training
    from sawti_asr.train.runner import training_arguments

    racine, cfg = petit_projet
    c = cfg(dataloader_num_workers=2, dataloader_persistent_workers=True)
    args = training_arguments(c, tmp_path, cuda=False)
    assert args.dataloader_num_workers == 2 and args.dataloader_persistent_workers
    assert training_arguments(cfg(), tmp_path, cuda=False).dataloader_persistent_workers is False
    assert training_arguments(c, tmp_path, cuda=False, max_steps=3).max_steps == 3

    spec = importlib.util.spec_from_file_location("bench_speed", Path("scripts/eval/bench_speed.py"))
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    c = cfg()
    train = load_from_disk(c["paths"]["processed"])["train"]
    _, processor = load_for_training(c)
    a = bench.bench_cpu(train, processor, 3, 0)
    assert a["lecture_audio_s"]["n"] == 3 and a["sampling_rate"] == 16000
    from sawti_asr.train.data import SpeechCollator, make_transform
    ds = train.with_transform(make_transform(processor, None, 32))
    b = bench.bench_loader(ds, SpeechCollator(processor, 0), 0, False, 2, 4)
    assert b["par_lot_s"]["n"] == 2
    d = bench.bench_trainer(c, "w0-off", 4, tmp_path)
    assert d["pas"] == 4 and d["mlflow_par_pas"] is False and d["pas_reel_s"]["n"] == 1


def test_temps_par_pas_envoye_tous_les_logging_steps(tmp_path):
    from types import SimpleNamespace

    from sawti_asr.tracking.tracker import Tracker
    from sawti_asr.train.runner import make_timing_callback

    tracker = Tracker(False, "x", "x", tmp_path)
    cb = make_timing_callback(tracker)
    args = SimpleNamespace(logging_steps=25)
    for step in range(1, 51):
        state = SimpleNamespace(global_step=step)
        cb.on_step_begin(args, state, None)
        cb.on_step_end(args, state, None)
    envois = [s for k, _, s in tracker.metrics if k == "time/step_seconds"]
    assert envois == [25, 50] and len(cb.steps) == 50     # 2 envois, 50 durées gardées


# ------------------------------------------------------------------ E3 : LoRA (D051)
E3_MODULES = ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]


def test_e3_parametres_entraines_whisper_base():
    """Architecture exacte de whisper-base (sans téléchargement) + LoRA d'E3."""
    pytest.importorskip("peft")
    from peft import LoraConfig, get_peft_model
    from transformers import WhisperConfig, WhisperForConditionalGeneration

    from sawti_asr.tracking.mlflow_utils import count_parameters

    c = load_config("configs/base.yaml", "configs/data.yaml", "configs/augment/forte.yaml",
                    "configs/experiments/e3_lora.yaml")
    lora = c["lora"]
    assert lora["target_modules"] == E3_MODULES and (lora["r"], lora["alpha"]) == (16, 32)
    assert float(c["train"]["learning_rate"]) == 1e-3 and c["train"]["early_stopping_patience"] == 4
    assert c["registry"]["name"] == "sawti-whisper-base-e3" and not c["augment"]["enabled"]
    base = WhisperForConditionalGeneration(WhisperConfig(
        vocab_size=51865, num_mel_bins=80, d_model=512, encoder_layers=6, decoder_layers=6,
        encoder_attention_heads=8, decoder_attention_heads=8, encoder_ffn_dim=2048,
        decoder_ffn_dim=2048, max_source_positions=1500, max_target_positions=448))
    assert count_parameters(base)[1] == 72_593_920              # = E0 et E1 (MLflow)
    model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                            target_modules=E3_MODULES, bias="none"))
    entraines, total = count_parameters(model)
    # par couche linéaire : r x (entrée + sortie) ; encodeur 6 x (4 attention + fc1 + fc2),
    # décodeur 6 x (8 attention : auto + croisée, + fc1 + fc2)
    att, mlp = 16 * (512 + 512), 16 * (512 + 2048)
    assert entraines == 6 * (4 * att + 2 * mlp) + 6 * (8 * att + 2 * mlp) == 2_162_688
    assert total == 72_593_920 + 2_162_688
    assert round(100 * entraines / total, 2) == 2.89


def _pas_lora(cfg, gradient_checkpointing: bool, pas: int = 10):
    """Quelques pas d'Adam sur un lot fixe ; renvoie (pertes, modèle, poids gelés au départ)."""
    from datasets import load_from_disk

    from sawti_asr.train.data import SpeechCollator, make_transform
    from sawti_asr.train.model import load_for_training

    c = cfg(gradient_checkpointing=gradient_checkpointing)
    c["lora"] = {"r": 4, "alpha": 8, "dropout": 0.0, "target_modules": E3_MODULES}
    torch.manual_seed(0)
    model, proc = load_for_training(c)
    if gradient_checkpointing:  # comme le Trainer (training_arguments : use_reentrant=False)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        assert model.base_model.model.model.encoder.gradient_checkpointing
    geles = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
    ds = load_from_disk(c["paths"]["processed"])["train"].with_transform(make_transform(proc, None, 32))
    batch = SpeechCollator(proc, model.config.decoder_start_token_id)([ds[i] for i in range(4)])
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-2)
    model.train()
    pertes = []
    for _ in range(pas):
        opt.zero_grad()
        loss = model(**batch).loss
        loss.backward()
        if not pertes:  # encodeur ET décodeur reçoivent des gradients
            for partie in ("encoder", "decoder"):
                g = [p.grad for n, p in model.named_parameters() if p.requires_grad and partie in n]
                assert g and all(x is not None for x in g) and any(x.abs().sum() > 0 for x in g), partie
        opt.step()
        pertes.append(loss.item())
    return pertes, model, geles


def test_e3_lora_apprend_avec_gradient_checkpointing(petit_projet, tmp_path):
    """Le gradient checkpointing peut couper les gradients vers LoRA SANS erreur : on
    vérifie que la perte baisse, que l'encodeur et le décodeur reçoivent des gradients,
    et que les pertes sont identiques avec et sans checkpointing (même calcul)."""
    pytest.importorskip("peft")
    from sawti_asr.train.runner import training_arguments

    _, cfg = petit_projet
    args = training_arguments(cfg(gradient_checkpointing=True), tmp_path, cuda=False)
    assert args.gradient_checkpointing and args.gradient_checkpointing_kwargs == {"use_reentrant": False}
    avec, model, geles = _pas_lora(cfg, True)
    sans, _, _ = _pas_lora(cfg, False)
    assert avec == pytest.approx(sans, rel=1e-4)                 # le checkpointing ne coupe rien
    assert all(b < a for a, b in zip(avec, avec[1:])), avec      # la perte baisse à chaque pas
    assert avec[-1] < avec[0] - 0.05
    assert all(torch.equal(p, geles[n]) for n, p in model.named_parameters() if n in geles)


# ------------------------------------------------------------------ E3b, E3c : lr de LoRA (D052)
@pytest.mark.parametrize("fichier,lr,ident", [("e3b_lora_lr5e-4.yaml", 5e-4, "E3b"),
                                             ("e3c_lora_lr2e-4.yaml", 2e-4, "E3c")])
def test_e3b_e3c_seul_le_lr_change(fichier, lr, ident):
    base = ["configs/base.yaml", "configs/data.yaml", "configs/augment/forte.yaml"]
    e3 = load_config(*base, "configs/experiments/e3_lora.yaml")
    ex = load_config(*base, f"configs/experiments/{fichier}")
    assert float(ex["train"]["learning_rate"]) == lr and float(e3["train"]["learning_rate"]) == 1e-3
    assert ex["experiment_id"] == ident and ex["registry"]["name"] == f"sawti-whisper-base-{ident.lower()}"
    for c in (e3, ex):  # champs qui nomment l'expérience, pas des réglages
        for k in ("experiment_id", "description"):
            c.pop(k)
        c["train"].pop("learning_rate"), c["train"].pop("output_dir"), c["registry"].pop("name")
    assert ex == e3                                               # tout le reste est identique


def test_notebook_kaggle_separe(tmp_path):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("mk", Path("scripts/kaggle/make_kernel.py"))
    mk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mk)
    d = mk.make_kernel("sawti-run-e3b", "configs/experiments/e3b_lora_lr5e-4.yaml", dest_root=tmp_path)
    meta = json.loads((d / "kernel-metadata.json").read_text(encoding="utf-8"))
    src = json.loads(Path("kaggle/kernel-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"].endswith("/sawti-run-e3b") and meta["id"] != src["id"]
    for k in ("enable_gpu", "dataset_sources", "is_private", "enable_internet"):
        assert meta[k] == src[k]                                  # même GPU, mêmes secrets
    a = json.loads(Path("kaggle/sawti_run.ipynb").read_text(encoding="utf-8"))["cells"]
    b = json.loads((d / "sawti_run.ipynb").read_text(encoding="utf-8"))["cells"]
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if x["source"] != y["source"]]
    assert len(a) == len(b) and len(diff) == 1                   # seule la cellule COMMANDES change
    cmd = "".join(b[diff[0]]["source"])
    assert "configs/experiments/e3b_lora_lr5e-4.yaml --output-dir /kaggle/working/e3b" in cmd


# ------------------------------------------------------------------ E2, E4 : augmentation (D053)
def _sans(c, *cles):
    for k in cles:
        sec, _, champ = k.rpartition(".")
        (c[sec] if sec else c).pop(champ)
    return c


@pytest.mark.parametrize("sans_aug,avec_aug,ident", [("e1_fullft.yaml", "e2_fullft_aug.yaml", "E2"),
                                                    ("e3_lora.yaml", "e4_lora_aug.yaml", "E4")])
def test_e2_e4_seule_l_augmentation_change(sans_aug, avec_aug, ident):
    base = ["configs/base.yaml", "configs/data.yaml", "configs/augment/forte.yaml"]
    a = load_config(*base, f"configs/experiments/{sans_aug}")
    b = load_config(*base, f"configs/experiments/{avec_aug}")
    assert not a["augment"]["enabled"] and b["augment"]["enabled"]
    assert b["experiment_id"] == ident and b["registry"]["name"] == f"sawti-whisper-base-{ident.lower()}"
    cles = ["experiment_id", "description", "augment.enabled", "train.output_dir", "registry.name"]
    if ident == "E4":
        assert float(b["train"]["learning_rate"]) == 5e-4           # meilleur lr de LoRA (E3b, D052)
        cles.append("train.learning_rate")
    else:
        assert float(b["train"]["learning_rate"]) == 1e-5
    assert _sans(b, *cles) == _sans(a, *cles)                       # tout le reste est identique


def test_lr_a_fixer_bloque_le_lancement(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    exp = tmp_path / "lr_a_fixer.yaml"  # une config dont le lr n'est pas encore fixé (comme E4 avant D052)
    exp.write_text(Path("configs/experiments/e4_lora_aug.yaml").read_text(encoding="utf-8")
                   .replace("learning_rate: 5.0e-4", "learning_rate: null"), encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": "src"}
    run = lambda *x: subprocess.run([sys.executable, "scripts/train/train.py", "--exp",  # noqa: E731
                                     str(exp), *x],
                                    capture_output=True, text=True, env=env, timeout=120)
    r = run("--no-tracking")
    assert r.returncode == 2 and "learning_rate est à fixer" in r.stderr
    r = run("--learning-rate", "1e-3", "--no-tracking")
    assert r.returncode == 2 and "--learning-rate n'est permis qu'avec --trial" in r.stderr
    r = run("--trial", "--no-tracking")
    assert r.returncode == 2 and "learning_rate est à fixer" in r.stderr


def test_nouvelle_graine_a_chaque_epoque_et_par_processus(monkeypatch):
    from types import SimpleNamespace

    import torch.utils.data as tud

    from sawti_asr.augment.augmenter import Augmenter
    from sawti_asr.train import data as td

    aug = Augmenter({"enabled": False})
    tirages = {}
    for epoque, base in enumerate((1000, 2000)):          # torch : nouvelle base à chaque époque
        for wid in (0, 1):
            monkeypatch.setattr(tud, "get_worker_info", lambda w=wid, b=base: SimpleNamespace(id=w, seed=b + w))
            td._reseed_for_worker(aug, 42)
            tirages[(epoque, wid)] = aug.rng.random()
            td._reseed_for_worker(aug, 42)                  # même processus : pas de nouvelle graine
            assert aug._worker_seed == base + wid
    assert len(set(tirages.values())) == 4                  # différent entre époques et entre processus
    monkeypatch.setattr(tud, "get_worker_info", lambda: SimpleNamespace(id=0, seed=1000))
    td._reseed_for_worker(aug, 42)
    aug2 = Augmenter({"enabled": False})
    td._reseed_for_worker(aug2, 42)
    assert aug.rng.random() == aug2.rng.random()            # reproductible


def test_check_augment_etapes_et_eval(petit_projet):
    import importlib.util
    from pathlib import Path

    from datasets import load_from_disk

    from sawti_asr.augment.augmenter import Augmenter
    from sawti_asr.augment.noise_bank import NoiseClip
    from sawti_asr.train.model import load_for_training

    spec = importlib.util.spec_from_file_location("ca", Path("scripts/augment/check_augment.py"))
    ca = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ca)
    _, cfg = petit_projet
    c = cfg()
    c["augment"] = load_config("configs/augment/forte.yaml")["augment"]
    for k in ("speed", "pitch", "gain", "noise"):
        c["augment"][k]["prob"] = 1.0
    rng = np.random.default_rng(0)
    bruits = [NoiseClip((0.05 * rng.standard_normal(16000 * 3)).astype(np.float32), "bruit", f"{f}-1-A-0.wav")
              for f in (1, 2, 3, 4)]
    aug = Augmenter(c["augment"], noises=bruits, seed=0)
    data = load_from_disk(c["paths"]["processed"])
    _, proc = load_for_training(c)
    a = ca.check_steps(data["train"], aug, proc, 4, 0)
    assert a["n_erreurs"] == 0 and a["gain_depasse_1"] == 0 and a["final_depasse_1"] == 0
    assert a["vitesse_ou_pitch_appliques"] == 4 and a["vitesse_pitch_depasse_1_avant_correction"] >= 0
    assert all(a["part_par_etape"][k] == 1.0 for k in ("speed_rate", "pitch_semitones", "gain_db", "snr_db", "spec_masks"))
    assert set(a["plis_de_bruit"]) <= {1, 2, 3, 4}
    e = ca.check_eval_untouched(c, data, proc, n=3)
    assert e["validation_features_identiques"] == "3/3" and all(e["augmenteur_inactif_hors_train"].values())


def test_e2_compteurs_d_augmentation_dans_le_resume(petit_projet):
    """Entraînement avec augmentation (sans bruit : pas d'ESC-50 en test) : les compteurs
    sont additionnés et rangés dans le résumé de l'essai (D053)."""
    from sawti_asr.train.runner import TRIAL_FILE, run_experiment

    racine, cfg = petit_projet
    out = racine / "run_aug"
    c = cfg(max_steps=2, eval_steps=2, save_steps=2)
    c["augment"] = load_config("configs/augment/forte.yaml")["augment"]
    c["augment"]["noise"]["prob"] = 0.0
    c["augment"]["pitch"]["prob"] = 1.0
    s = run_experiment(c, output_dir=out, tracking=False, trial=True)
    st = s["augment_stats"]
    assert st["extraits"] >= 4 and st["vitesse_ou_pitch"] == st["extraits"]   # 2 pas x lots de 2
    assert 0 <= st["vitesse_pitch_depasse_1"] <= st["vitesse_ou_pitch"]
    assert json.loads((out / TRIAL_FILE).read_text(encoding="utf-8"))["augment_stats"] == st


def test_e4b_seul_le_lr_change():
    """E4b = E4 avec lr 2e-4 (D054) : seuls le lr et les champs qui nomment l'expérience diffèrent."""
    base = ["configs/base.yaml", "configs/data.yaml", "configs/augment/forte.yaml"]
    e4 = load_config(*base, "configs/experiments/e4_lora_aug.yaml")
    e4b = load_config(*base, "configs/experiments/e4b_lora_aug_lr2e-4.yaml")
    assert float(e4b["train"]["learning_rate"]) == 2e-4 and float(e4["train"]["learning_rate"]) == 5e-4
    assert e4b["experiment_id"] == "E4b" and e4b["registry"]["name"] == "sawti-whisper-base-e4b"
    assert e4b["augment"]["enabled"] and e4b["train"]["output_dir"] == "checkpoints/e4b"
    cles = ["experiment_id", "description", "train.learning_rate", "train.output_dir", "registry.name"]
    assert _sans(e4b, *cles) == _sans(e4, *cles)


# ------------------------------------------------------------------ E4c et E5 (D055)
def _exp(nom):
    from sawti_asr.config import load_experiment

    return load_experiment(f"configs/experiments/{nom}.yaml")


def test_e4c_et_e5_seuls_les_champs_prevus_different_d_e3b():
    nom = ["experiment_id", "description", "augment", "train.output_dir", "registry.name"]
    for exp, ident, train in [
        ("e4c_lora_augdouce", "e4c", {"early_stopping_patience", "smoothed_stopping"}),
        ("e5_phase2", "e5", {"early_stopping_patience", "init_adapter", "learning_rate", "warmup_steps",
                             "num_train_epochs", "eval_steps", "save_steps", "keep_best_checkpoints"})]:
        a, b = _exp("e3b_lora_lr5e-4"), _exp(exp)
        assert b.pop("augment_config") == "configs/augment/douce.yaml"
        assert b["augment"] == load_config("configs/augment/douce.yaml")["augment"]  # remplacé, pas fusionné
        assert b["registry"]["name"] == f"sawti-whisper-base-{ident}"
        sel = b.pop("selection", None)
        assert (sel is not None) == (ident == "e5")
        a, b = _sans(a, *nom), _sans(b, *nom)
        ta, tb = a.pop("train"), b.pop("train")
        assert {k for k in set(ta) | set(tb) if ta.get(k) != tb.get(k)} == train
        assert a == b                                                   # tout le reste identique
    c = _exp("e4c_lora_augdouce")["train"]
    assert c["smoothed_stopping"] == {"window": 3, "min_epochs": 3, "patience_epochs": 1.5}
    e = _exp("e5_phase2")
    assert float(e["train"]["learning_rate"]) == 1e-4 and e["train"]["num_train_epochs"] == 2
    assert e["train"]["save_steps"] == e["train"]["eval_steps"] == 400
    assert e["train"]["warmup_steps"] == round(0.05 * 2 * 1593, -1)
    assert e["selection"] == {"max_clean_wer": 0.529, "fallback": "E3b"}


def test_les_anciennes_experiences_gardent_leur_augmentation():
    for exp in ("e2_fullft_aug", "e4_lora_aug", "e4b_lora_aug_lr2e-4"):
        assert _exp(exp) == load_config("configs/base.yaml", "configs/data.yaml", "configs/augment/forte.yaml",
                                        f"configs/experiments/{exp}.yaml")


def test_arret_lisse_jamais_avant_trois_epoques():
    from sawti_asr.train.stopping import should_stop, smoothed_scores

    reg = dict(window=3, min_epochs=3, patience_epochs=1.5)
    spe = 1593
    sc = {200 * (i + 1): 0.5 + 0.01 * i for i in range(40)}              # le WER ne fait que remonter
    stops = [s for s in sc if should_stop({k: v for k, v in sc.items() if k <= s}, spe, **reg)]
    assert min(stops) == 4800                                             # 1re évaluation après 3 x 1593 = 4779
    bon = {200 * (i + 1): 0.9 - 0.01 * i for i in range(40)}              # progrès continu : jamais d'arrêt
    assert not any(should_stop({k: v for k, v in bon.items() if k <= s}, spe, **reg) for s in bon)
    tard = {s: (0.9 - s / 1e5 if s <= 5000 else 0.99) for s in bon}       # dernier progrès lissé au pas 5000
    stops = [s for s in tard if should_stop({k: v for k, v in tard.items() if k <= s}, spe, **reg)]
    assert min(stops) == 7400                                             # 5000 + 1,5 x 1593 = 7389,5
    assert smoothed_scores({1: 1.0, 2: 2.0, 3: 6.0, 4: 1.0}, 3) == {3: 3.0, 4: 3.0}


def test_une_seule_regle_d_arret():
    from sawti_asr.train.stopping import stopping_callbacks

    assert stopping_callbacks({"early_stopping_patience": None}) == []    # E5
    assert type(stopping_callbacks({"early_stopping_patience": 4})[0]).__name__ == "EarlyStoppingCallback"
    sm = {"window": 3, "min_epochs": 3, "patience_epochs": 1.5}
    assert type(stopping_callbacks({"smoothed_stopping": sm})[0]).__name__ == "SmoothedStopping"
    with pytest.raises(ValueError):
        stopping_callbacks({"smoothed_stopping": sm, "early_stopping_patience": 4})


def test_choix_e5_meilleur_bruite_sous_condition():
    from sawti_asr.train.checkpoints import select

    t = [{"step": 400, "validation_wer": 0.520, "validation_noisy_mean_wer": 0.72, "val_train_wer": 0.5},
         {"step": 800, "validation_wer": 0.529, "validation_noisy_mean_wer": 0.70, "val_train_wer": float("nan")},
         {"step": 1200, "validation_wer": 0.530, "validation_noisy_mean_wer": 0.60, "val_train_wer": 0.5}]
    assert select(t, {"max_clean_wer": 0.529})["step"] == 800
    assert select(t, {"max_clean_wer": 0.51}) is None
    assert select(t, None)["step"] == 400                                 # règle D025 inchangée


def _faux_e3b(racine, cfg, petit=True):
    """Entraîne un petit LoRA et le range comme la sortie du notebook d'E3b."""
    import hashlib

    from sawti_asr.train.runner import run_experiment

    lora = {"r": 4, "alpha": 8, "dropout": 0.0, "target_modules": E3_MODULES}
    out = racine / "entree" / "sawti-run-e3b" / "e3b"
    c = cfg(learning_rate=1e-2, gradient_checkpointing=True)
    c["lora"] = lora
    run_experiment(c, output_dir=out, tracking=False, trial=True)
    ck = out / "checkpoint-2"
    (out / "termine.json").write_text(json.dumps({"run_id": "abc", "registry_version": "1",
                                                  "checkpoint": ck.name}), encoding="utf-8")
    sha = hashlib.sha256((ck / "adapter_model.safetensors").read_bytes()).hexdigest()
    return lora, ck, {"experiment": "E3b", "run_id": "abc", "registry_version": "1", "checkpoint": ck.name,
                      "sha256": sha, "search": [str(racine / "entree")]}


def test_e5_charge_les_poids_lora_d_e3b_et_apprend(petit_projet):
    pytest.importorskip("peft")
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file

    from sawti_asr.train.model import load_for_training
    from sawti_asr.train.runner import DONE_FILE, run_experiment

    racine, cfg = petit_projet
    lora, ck, init = _faux_e3b(racine, cfg)
    c = cfg(init_adapter=init, gradient_checkpointing=True)
    c["lora"] = lora
    model, _ = load_for_training(c)
    poids, fichier = get_peft_model_state_dict(model), load_file(str(ck / "adapter_model.safetensors"))
    assert set(poids) == set(fichier) and all(torch.equal(poids[k], fichier[k]) for k in fichier)
    assert any(v.abs().sum() > 0 for k, v in fichier.items() if "lora_B" in k)   # pas un adaptateur neuf
    ent = [n for n, p in model.named_parameters() if p.requires_grad]
    assert ent and all("lora_" in n for n in ent)                                # LoRA reste entraînable
    for cle, faux in (("sha256", "0" * 64), ("run_id", "autre"), ("registry_version", "2")):
        with pytest.raises(RuntimeError):
            load_for_training({**c, "train": {**c["train"], "init_adapter": {**init, cle: faux}}})
    with pytest.raises(FileNotFoundError):
        load_for_training({**c, "train": {**c["train"], "init_adapter": {**init, "search": [str(racine / "vide")]}}})

    # tous les checkpoints réévalués, y compris le dernier (pas 5, sans évaluation), sans arrêt
    def e5(max_clean):
        x = cfg(init_adapter=init, gradient_checkpointing=True, max_steps=5, eval_steps=2, save_steps=2,
                early_stopping_patience=None, keep_best_checkpoints=None)
        x["lora"], x["selection"] = lora, {"max_clean_wer": max_clean, "fallback": "E3b"}
        return x

    s = run_experiment(e5(99.0), output_dir=racine / "e5_ok", tracking=False)
    import pandas as pd

    tab = pd.read_csv(racine / "results" / "e1" / "checkpoints_validation.csv")
    assert s["final_step"] == 5 and tab.step.tolist() == [2, 4, 5] and s["checkpoint"].startswith("checkpoint-")
    s = run_experiment(e5(-1.0), output_dir=racine / "e5_aucun", tracking=False)  # condition impossible
    assert s["checkpoint"] is None and s["garde"] == "E3b" and "test" not in s
    assert (racine / "e5_aucun" / DONE_FILE).exists()


def test_notebook_e5_monte_la_sortie_d_e3b(tmp_path):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("mk", Path("scripts/kaggle/make_kernel.py"))
    mk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mk)
    d = mk.make_kernel("sawti-run-e5", "configs/experiments/e5_phase2.yaml", dest_root=tmp_path,
                       kernel_sources=["sawti-run-e3b"])
    m = json.loads((d / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert m["kernel_sources"] == [m["id"].split("/")[0] + "/sawti-run-e3b"]
    d = mk.make_kernel("sawti-run-e4c", "configs/experiments/e4c_lora_augdouce.yaml", dest_root=tmp_path)
    assert json.loads((d / "kernel-metadata.json").read_text(encoding="utf-8"))["kernel_sources"] == []


def test_arret_lisse_dans_un_vrai_trainer(petit_projet):
    """La règle lissée arrête vraiment le Trainer, mais jamais avant `min_epochs` (D055)."""
    from sawti_asr.train.runner import run_experiment

    racine, cfg = petit_projet                                            # 8 extraits, lots de 2 : 4 pas par époque

    def pas_final(nom, min_epochs):
        c = cfg(max_steps=12, eval_steps=1, save_steps=1, early_stopping_patience=None, learning_rate=0.0,
                smoothed_stopping={"window": 3, "min_epochs": min_epochs, "patience_epochs": 0.5})
        return run_experiment(c, output_dir=racine / nom, tracking=False, trial=True)["final_step"]

    assert pas_final("lisse_tot", 0) == 5                                 # lr nul : 3 évaluations + 0,5 époque
    assert pas_final("lisse_min", 2) == 8                                 # pas avant 2 époques
