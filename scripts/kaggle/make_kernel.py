"""Prépare un notebook Kaggle SÉPARÉ pour une expérience (sans rien pousser).

  python scripts/kaggle/make_kernel.py --slug sawti-run-e3b --exp configs/experiments/e3b_lora_lr5e-4.yaml
  python scripts/kaggle/make_kernel.py --slug sawti-eval-beam5 --exp configs/experiments/e4c_beam5.yaml \
      --script scripts/eval/eval_decoding.py      # évaluation sans entraînement (D056)

Copie de `kaggle/sawti_run.ipynb` et `kaggle/kernel-metadata.json` (même dataset sawti-secrets,
même GPU T4, mêmes cellules) ; seuls changent l'identifiant du notebook et la cellule COMMANDES
(entraînement de l'expérience, un seul GPU par scripts/train/train.py). Dossier de sortie :
kaggle/output/<slug>/ (hors Git). Lancement ensuite avec la règle 13 (D049) :
  python scripts/kaggle/kaggle_watch.py lancer --kernel <owner>/<slug> --kernel-dir kaggle/output/<slug> \
      --state-dir kaggle/output/attente-<slug>
Plusieurs notebooks séparés peuvent tourner en même temps (2 sessions GPU acceptées, 30/11/2026).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

SOURCE = Path("kaggle")
NOTEBOOK = "sawti_run.ipynb"  # même nom de fichier : attendu par scripts/kaggle/kaggle_watch.py
METADATA = "kernel-metadata.json"


def commands(exp: str, slug: str, script: str = "scripts/train/train.py") -> list[str]:
    out = f"/kaggle/working/{slug.rsplit('-', 1)[-1]}"
    if script.endswith("train.py"):
        last = f"ls -la {out} && du -sh {out}/checkpoint-* && ls -R results"
    else:  # évaluation sans entraînement (D056) : pas de checkpoint
        last = f"ls -la {out} && ls -R results"
    return ["nvidia-smi --query-gpu=name,memory.total --format=csv",
            f"python {script} --exp {exp} --output-dir {out}", last]


def make_kernel(slug: str, exp: str, source: Path = SOURCE, dest_root: Path = Path("kaggle/output"),
                kernel_sources: list[str] | None = None, script: str = "scripts/train/train.py") -> Path:
    if not Path(exp).exists():
        raise SystemExit(f"Config introuvable : {exp}")
    meta = json.loads((source / METADATA).read_text(encoding="utf-8"))
    owner = meta["id"].split("/")[0]
    meta.update(id=f"{owner}/{slug}", title=slug, code_file=NOTEBOOK)
    if kernel_sources:  # sortie d'un autre notebook montée en lecture (E5 : poids LoRA d'E3b, D055)
        meta["kernel_sources"] = [f"{owner}/{k}" for k in kernel_sources]
    nb = json.loads((source / NOTEBOOK).read_text(encoding="utf-8"))
    cell = next(c for c in nb["cells"] if "COMMANDES = [" in "".join(c["source"]))
    src = "".join(cell["source"])
    s = src.index("COMMANDES = [")
    e = src.index("]\n", s) + 2
    new = "COMMANDES = [\n" + "".join(f"    {json.dumps(c, ensure_ascii=False)},\n"
                                      for c in commands(exp, slug, script)) + "]\n"
    cell["source"] = (src[:s] + new + src[e:]).splitlines(True)
    dest = dest_root / slug
    dest.mkdir(parents=True, exist_ok=True)
    (dest / METADATA).write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    (dest / NOTEBOOK).write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True, help="nom du notebook Kaggle, ex. sawti-run-e3b")
    ap.add_argument("--exp", required=True, help="config de l'expérience")
    ap.add_argument("--kernel-source", action="append",
                    help="notebook dont la sortie est montée, ex. sawti-run-e3b (répétable)")
    ap.add_argument("--script", default="scripts/train/train.py",
                    help="script lancé, ex. scripts/eval/eval_decoding.py (évaluation sans entraînement, D056)")
    a = ap.parse_args()
    dest = make_kernel(a.slug, a.exp, kernel_sources=a.kernel_source, script=a.script)
    print(f"Notebook prêt (non poussé) : {dest}")
    print("\n".join(commands(a.exp, a.slug, a.script)))


if __name__ == "__main__":
    main()
