"""Analyse du code-switching (D040) sur des prédictions déjà calculées, sur CPU.

  python scripts/eval/cs_switch_analysis.py kaggle/output/run15/results/e0 kaggle/output/run19/results/e1 \
      --labels E0 E1-v1 --out results/cs_analysis.csv

Pour chaque dossier : lit <prefix><jeu>_predictions.csv (jeu : test_cs_moulsot par défaut)
et calcule PIER sur les mots latins, l'erreur aux bascules arabe <-> latin et le latin
produit, avec IC à 95 % (src/sawti_asr/evaluate/codeswitch.py). Réutilisable pour E2-E4.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from sawti_asr.config import load_config
from sawti_asr.evaluate.codeswitch import analyse

BASE = ["configs/base.yaml", "configs/data.yaml"]


def run(pred_dirs, labels, split="test_cs_moulsot", prefix="whisper-base_", text_cfg=None) -> pd.DataFrame:
    rows = []
    for d, lab in zip(pred_dirs, labels):
        df = pd.read_csv(Path(d) / f"{prefix}{split}_predictions.csv", keep_default_na=False)
        res = analyse(list(df.reference), list(df.prediction), text_cfg)
        row = {"modele": lab, "jeu": split}
        for k, v in res.items():
            if isinstance(v, tuple):
                row[f"{k[:-3]}_ic_bas"], row[f"{k[:-3]}_ic_haut"] = v
            else:
                row[k] = v
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pred_dirs", nargs="+", help="dossiers de prédictions (results/<exp>)")
    ap.add_argument("--labels", nargs="+", help="noms des modèles (défaut : nom du dossier)")
    ap.add_argument("--split", default="test_cs_moulsot")
    ap.add_argument("--prefix", default="whisper-base_")
    ap.add_argument("--out", help="CSV de sortie")
    args = ap.parse_args()
    labels = args.labels or [Path(d).name for d in args.pred_dirs]
    if len(labels) != len(args.pred_dirs):
        ap.error("autant de --labels que de dossiers")
    text_cfg = load_config(*BASE)["text"]
    table = run(args.pred_dirs, labels, args.split, args.prefix, text_cfg)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.out, index=False)
    print(json.dumps(table.to_dict(orient="records"), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
