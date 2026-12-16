"""Empreintes des jeux d'évaluation : un jeu de test ne doit jamais changer en silence.

Pour chaque jeu (tests propres, tests bruités, validation bruitée), un manifeste
`eval/manifests/<jeu>.tsv` liste chaque extrait : index, durée, empreinte SHA-256
de l'audio et empreinte SHA-256 du texte. Le fichier `eval/manifests/empreintes.tsv`
donne, par jeu, le nombre d'extraits, les heures et une empreinte GLOBALE (SHA-256
des lignes du manifeste, dans l'ordre).

Le texte n'est pas écrit en clair : le dépôt GitHub est public et les licences de
Casablanca (CC BY-NC-ND) et de MoulSot (non déclarée) interdisent de republier
les transcriptions. Son empreinte suffit à détecter un changement.

L'audio est empreinté sur ses échantillons PCM 16 bits décodés (pas sur les
octets du fichier) : un simple changement d'en-tête ou de conteneur ne compte pas,
un seul échantillon modifié, si.
"""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np

ENTETE = "idx\tduree_s\tsha256_audio\tsha256_texte"
INDEX = "empreintes.tsv"


class ManifestMismatch(RuntimeError):
    """Un jeu d'évaluation ne correspond plus à son empreinte enregistrée."""


def sha256_texte(texte: str) -> str:
    return hashlib.sha256((texte or "").encode("utf-8")).hexdigest()


def sha256_audio(audio: dict) -> tuple[str, int, int]:
    """Empreinte de l'audio + (nombre d'échantillons, fréquence).

    `audio` vient d'une colonne Audio : {"bytes": ...} (decode=False) ou {"array": ...}.
    """
    if audio.get("bytes"):
        import soundfile as sf
        pcm, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="int16")
    else:
        x = np.asarray(audio["array"], dtype=np.float64)
        pcm, sr = np.round(np.clip(x, -1, 1) * 32767).astype(np.int16), audio["sampling_rate"]
    if pcm.ndim > 1:
        pcm = pcm.mean(axis=1).astype(np.int16)
    return hashlib.sha256(np.ascontiguousarray(pcm).tobytes()).hexdigest(), len(pcm), int(sr)


def manifest_lines(ds) -> list[str]:
    """Lignes du manifeste d'un Dataset (colonnes audio et text), dans l'ordre."""
    from datasets import Audio

    brut = ds.cast_column("audio", Audio(decode=False)) if ds.features["audio"].decode else ds
    lignes = []
    for i, ex in enumerate(brut.select_columns(["audio", "text"])):
        h, n, sr = sha256_audio(ex["audio"])
        lignes.append(f"{i}\t{n / sr:.3f}\t{h}\t{sha256_texte(ex['text'])}")
    return lignes


def global_hash(lignes: list[str]) -> str:
    return hashlib.sha256("\n".join(lignes).encode("utf-8")).hexdigest()


def eval_sets(cfg: dict) -> dict:
    """Tous les jeux d'évaluation figés : {nom: Dataset}. Chargés depuis le disque."""
    from datasets import load_from_disk

    from ..augment.noisy_sets import NOISY_SETS, spec
    from ..data.subset import SUBSET_NAME, validation_for_training

    proc = load_from_disk(cfg["paths"]["processed"])
    jeux = {k: proc[k] for k in proc if k.startswith("test_")}
    # Sous-ensemble fixe de la validation évalué pendant l'entraînement (D037)
    if cfg.get("validation_eval") and "validation" in proc:
        val, kind = validation_for_training(proc["validation"], cfg)
        if kind == "subset":
            jeux[SUBSET_NAME] = val
    for which in NOISY_SETS:
        prefixe = "test_noisy" if which == "test" else "validation_noisy"
        for k, ds in load_from_disk(spec(cfg, which)["path"]).items():
            jeux[f"{prefixe}_{k}"] = ds
    return dict(sorted(jeux.items()))


def write_manifests(jeux: dict, dossier: str | Path, merge: bool = False) -> list[dict]:
    """Écrit un manifeste par jeu et l'index des empreintes globales.

    `merge=True` : garde dans l'index les jeux déjà enregistrés et non fournis
    (ajout d'un seul jeu sans reconstruire les autres).
    """
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    resume = []
    for nom, ds in jeux.items():
        lignes = manifest_lines(ds)
        (dossier / f"{nom}.tsv").write_text("\n".join([ENTETE, *lignes]) + "\n", encoding="utf-8")
        heures = sum(float(l.split("\t")[1]) for l in lignes) / 3600
        resume.append({"jeu": nom, "n": len(lignes), "heures": round(heures, 3), "sha256": global_hash(lignes)})
    lignes_index = {r["jeu"]: f"{r['jeu']}\t{r['n']}\t{r['heures']}\t{r['sha256']}" for r in resume}
    if merge and (dossier / INDEX).exists():
        for l in (dossier / INDEX).read_text(encoding="utf-8").strip().splitlines()[1:]:
            lignes_index.setdefault(l.split("\t")[0], l)
    texte = ["jeu\tn\theures\tsha256"] + [lignes_index[k] for k in sorted(lignes_index)]
    (dossier / INDEX).write_text("\n".join(texte) + "\n", encoding="utf-8")
    return resume


def read_index(dossier: str | Path) -> dict[str, dict]:
    chemin = Path(dossier) / INDEX
    if not chemin.exists():
        return {}
    lignes = chemin.read_text(encoding="utf-8").strip().splitlines()[1:]
    return {nom: {"n": int(n), "sha256": h} for nom, n, _, h in (l.split("\t") for l in lignes)}


def verify_manifests(jeux: dict, dossier: str | Path) -> str:
    """Compare chaque jeu à son empreinte enregistrée.

    Renvoie "ok" si tout correspond, "absent" s'il n'y a encore aucun manifeste.
    Lève ManifestMismatch (message clair) si un jeu a changé, manque ou est en trop.
    """
    ref = read_index(dossier)
    if not ref:
        return "absent"
    erreurs = []
    for nom in sorted(set(ref) - set(jeux)):
        erreurs.append(f"- {nom} : jeu attendu mais absent du disque")
    for nom in sorted(set(jeux) - set(ref)):
        erreurs.append(f"- {nom} : jeu présent sur le disque mais sans empreinte enregistrée")
    for nom in sorted(set(ref) & set(jeux)):
        lignes = manifest_lines(jeux[nom])
        if global_hash(lignes) == ref[nom]["sha256"]:
            continue
        detail = f"{len(lignes)} extraits au lieu de {ref[nom]['n']}"
        chemin = Path(dossier) / f"{nom}.tsv"
        if chemin.exists() and len(lignes) == ref[nom]["n"]:
            anciennes = chemin.read_text(encoding="utf-8").strip().splitlines()[1:]
            diff = [i for i, (a, b) in enumerate(zip(anciennes, lignes)) if a != b]
            detail = f"{len(diff)} extraits différents (premiers index : {diff[:5]})"
        erreurs.append(f"- {nom} : empreinte différente, {detail}")
    if erreurs:
        raise ManifestMismatch(
            "Les jeux d'évaluation ne correspondent plus à leurs empreintes "
            f"({Path(dossier) / INDEX}) :\n" + "\n".join(erreurs) +
            "\nArrêt : un jeu de test ne change pas sans décision écrite (consignes de l'agent, règle 4). "
            "Si le changement est voulu, régénérer les manifestes avec "
            "scripts/data/build_manifests.py et l'écrire dans docs/decisions/DECISIONS.md.")
    return "ok"
