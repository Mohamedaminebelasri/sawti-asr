"""WER et CER « leaderboard » (D042) à partir de prédictions déjà calculées, sur CPU.

  python scripts/eval/leaderboard_wer.py --pred-dir kaggle/output/run19/results/e1 --out results/e1/leaderboard_metrics.csv

Lit les fichiers <prefix><jeu>_predictions.csv (colonnes reference, prediction) écrits par
l'évaluation (E0, E1-E5). Notre WER (normalisation D002) reste la métrique principale.
"""
import argparse
from pathlib import Path

import pandas as pd

from sawti_asr.evaluate.leaderboard import leaderboard_metrics

SETS = ["test_clean_doda", "test_moulsot", "test_cs_moulsot", "test_casablanca_all",
        "test_noisy_snr_20", "test_noisy_snr_10", "test_noisy_snr_5", "test_noisy_snr_0"]


def run(pred_dir: Path, prefix: str = "whisper-base_", sets=SETS) -> pd.DataFrame:
    rows = []
    for s in sets:
        f = pred_dir / f"{prefix}{s}_predictions.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f, keep_default_na=False)
        m = leaderboard_metrics(list(df.reference), list(df.prediction))
        rows.append({"split": s, **m})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--prefix", default="whisper-base_")
    ap.add_argument("--out", help="CSV de sortie (défaut : <pred-dir>/leaderboard_metrics.csv)")
    args = ap.parse_args()
    d = Path(args.pred_dir)
    table = run(d, args.prefix)
    out = Path(args.out) if args.out else d / "leaderboard_metrics.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
