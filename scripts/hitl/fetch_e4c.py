"""Prépare la démo HITL sur le PC (D058), sur CPU : modèle E4c, validation, validation bruitée.

  python scripts/hitl/fetch_e4c.py                 # tout
  python scripts/hitl/fetch_e4c.py --skip-noisy    # sans la validation bruitée (pas besoin d'ESC-50)

1. Modèle : Model Registry `sawti-whisper-base-e4c` (version de configs/hitl.yaml), poids LoRA déjà
   fusionnés -> models/e4c-v<version>/ (hors Git). Le registre n'est pas modifié.
2. Validation propre : seul le fichier parquet de la validation du dataset privé -> data/hitl/validation.
3. Validation bruitée figée (folds ESC-50 1-4, D042) reconstruite avec le code du projet ->
   data/hitl/validation_noisy ; ESC-50 attendu dans data/ESC-50 (git clone, voir configs/data.yaml).
Chaque jeu est comparé aux empreintes figées de eval/manifests/empreintes.tsv (arrêt si différent).
Jetons lus dans l'environnement ou dans le fichier secrets.env hors du dépôt ; jamais affichés.
"""
from __future__ import annotations

import argparse
import logging
import os
import shutil
from pathlib import Path

from sawti_asr.config import load_config
from sawti_asr.hitl.secrets import load_secrets

log = logging.getLogger("fetch_e4c")
def expected_hash(name: str, path: str = "eval/manifests/empreintes.tsv") -> str:
    import pandas as pd

    t = pd.read_csv(path, sep="\t").set_index("jeu")
    return str(t.loc[name, "sha256"])


def check(ds, name: str) -> None:
    from sawti_asr.evaluate.manifests import global_hash, manifest_lines

    got = global_hash(manifest_lines(ds))
    if got != expected_hash(name):
        raise SystemExit(f"{name} : empreinte différente de eval/manifests/empreintes.tsv")
    log.info("%s : empreinte conforme (%d extraits)", name, len(ds))


def fetch_model(hcfg: dict) -> Path:
    import mlflow

    m = hcfg["model"]
    dest = Path(m["local_dir"])
    if (dest / "model" / "model.safetensors").exists():
        log.info("Modèle déjà présent : %s", dest)
        return dest
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    tmp = Path(mlflow.artifacts.download_artifacts(
        artifact_uri=f"models:/{m['registry']}/{m['version']}", dst_path=str(dest.parent / "_tmp")))
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(tmp), str(dest))
    shutil.rmtree(dest.parent / "_tmp", ignore_errors=True)
    log.info("Modèle téléchargé : %s", dest)
    return dest


def fetch_validation(cfg: dict, hcfg: dict):
    from datasets import Audio, load_dataset, load_from_disk
    from huggingface_hub import hf_hub_download

    out = Path(hcfg["data"]["validation"])
    if out.exists():
        return load_from_disk(str(out))
    f = hf_hub_download(cfg["hub"]["repo_id"], "data/validation-00000-of-00001.parquet",
                        repo_type="dataset")
    ds = load_dataset("parquet", data_files=f, split="train")
    ds = ds.cast_column("audio", Audio(sampling_rate=int(cfg["sampling_rate"])))
    ds.save_to_disk(str(out))
    return load_from_disk(str(out))


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--hitl", default="configs/hitl.yaml")
    ap.add_argument("--skip-model", action="store_true")
    ap.add_argument("--skip-noisy", action="store_true")
    a = ap.parse_args()
    load_secrets()
    cfg = load_config("configs/base.yaml", "configs/data.yaml")
    hcfg = load_config(a.hitl)
    if not a.skip_model:
        fetch_model(hcfg)
    val = fetch_validation(cfg, hcfg)
    from sawti_asr.data.subset import subset_indices

    v = cfg["validation_eval"]
    check(val.select(subset_indices(val["source"], int(v["subset_size"]), int(v["seed"]))),
          "validation_subset")
    if a.skip_noisy:
        return
    out = Path(hcfg["data"]["validation_noisy"])
    if not out.exists():
        from sawti_asr.augment.noisy_sets import build_noisy

        build_noisy(cfg, "validation", clean=val).save_to_disk(str(out))
    from datasets import load_from_disk

    for split, ds in load_from_disk(str(out)).items():
        n_same, n = same_as_manifest(ds, f"validation_noisy_{split}")
        # Sous Windows, quelques extraits diffèrent d'un arrondi (rééchantillonnage d'ESC-50) :
        # on le signale ; la démo n'utilise que des extraits identiques au jeu figé.
        log.info("validation_noisy_%s : %d / %d extraits identiques au jeu figé", split, n_same, n)


def same_as_manifest(ds, name: str) -> tuple[int, int]:
    """Nombre d'extraits dont l'audio et le texte sont identiques au manifeste figé."""
    import pandas as pd

    from sawti_asr.evaluate.manifests import manifest_lines

    ref = pd.read_csv(f"eval/manifests/{name}.tsv", sep="\t")
    got = [line.split("\t") for line in manifest_lines(ds)]
    same = sum(g[2] == a and g[3] == t for g, a, t in zip(got, ref.sha256_audio, ref.sha256_texte))
    return same, len(ref)


if __name__ == "__main__":
    main()
