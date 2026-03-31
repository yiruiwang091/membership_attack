#!/usr/bin/env python3
"""
Generic evaluation script for Milestone 5 methods.

Usage examples
--------------
1) Evaluate one dev prediction file that already contains labels:
   python evaluate.py \
       --pred milestone5/results/baseline_dev_predictions.csv \
       --output-dir milestone5/results

2) Evaluate one or more dev prediction files by merging with labels from the HF dataset:
   python evaluate.py \
       --pred milestone5/results/baseline_dev_predictions.csv \
       --pred milestone5/results/method2_dev_predictions.csv \
       --dataset-id UBC-SLIME/colx585_group_project_data \
       --split dev \
       --output-dir milestone5/results

3) Compare all matching files:
   python evaluate.py \
       --pred-glob "milestone5/results/*_dev_predictions.csv" \
       --dataset-id UBC-SLIME/colx585_group_project_data \
       --split dev \
       --output-dir milestone5/results

Expected prediction format
--------------------------
At minimum:
    id,score

For dev predictions, you may also include:
    id,score,label

This script computes:
- ROC-AUC
- TPR@FPR=0.1

It writes:
- per-method metrics JSON
- per-method evaluated CSV (after label merge / cleanup)
- one comparison CSV for all methods
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

try:
    from datasets import load_dataset
except ImportError:
    load_dataset = None


DEFAULT_ID_COL = "id"
DEFAULT_SCORE_COL = "score"
DEFAULT_LABEL_COL = "label"
DEFAULT_TARGET_FPR = 0.1


def compute_tpr_at_fpr(
    y_true: np.ndarray,
    y_score: np.ndarray,
    target_fpr: float = DEFAULT_TARGET_FPR,
) -> float:
    """
    Return the largest TPR achieved at any threshold with FPR <= target_fpr.

    This intentionally matches the common shared-task implementation pattern:
    compute roc_curve, then take the last valid operating point whose FPR does
    not exceed the target.
    """
    fpr, tpr, _ = roc_curve(y_true, y_score)
    valid_idx = np.where(fpr <= target_fpr)[0]
    if len(valid_idx) == 0:
        return 0.0
    return float(tpr[valid_idx[-1]])


def infer_method_name(pred_path: Path) -> str:
    name = pred_path.stem
    for suffix in [
        "_predictions",
        "_dev_predictions",
        "_val_predictions",
        "_validation_predictions",
        "_scores",
        "_dev_scores",
        "_val_scores",
    ]:
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return name


def expand_prediction_paths(pred_paths: list[str], pred_glob: Optional[str]) -> list[Path]:
    paths = [Path(p) for p in pred_paths]
    if pred_glob:
        paths.extend(sorted(Path().glob(pred_glob)))

    deduped = []
    seen = set()
    for path in paths:
        resolved = str(path)
        if resolved not in seen:
            seen.add(resolved)
            deduped.append(path)

    if not deduped:
        raise ValueError("No prediction files were provided. Use --pred and/or --pred-glob.")

    missing = [str(p) for p in deduped if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Prediction file(s) not found: {missing}")

    return deduped


def load_labels_from_dataset(
    dataset_id: str,
    split: str,
    id_col: str,
    label_col: str,
) -> pd.DataFrame:
    if load_dataset is None:
        raise ImportError(
            "The 'datasets' package is not installed. Either install it or pass labels in the prediction CSV."
        )

    ds = load_dataset(dataset_id, split=split)
    if id_col not in ds.column_names:
        raise ValueError(f"ID column '{id_col}' not found in dataset split '{split}'. Available: {ds.column_names}")
    if label_col not in ds.column_names:
        raise ValueError(
            f"Label column '{label_col}' not found in dataset split '{split}'. Available: {ds.column_names}"
        )

    labels_df = ds.to_pandas()[[id_col, label_col]].copy()
    labels_df = labels_df.rename(columns={id_col: DEFAULT_ID_COL, label_col: DEFAULT_LABEL_COL})
    if labels_df[DEFAULT_ID_COL].duplicated().any():
        dup_count = int(labels_df[DEFAULT_ID_COL].duplicated().sum())
        raise ValueError(f"Dataset labels contain duplicate ids ({dup_count} duplicates).")
    return labels_df


def normalize_prediction_df(
    df: pd.DataFrame,
    id_col: str,
    score_col: str,
    label_col: Optional[str],
) -> pd.DataFrame:
    rename_map = {id_col: DEFAULT_ID_COL, score_col: DEFAULT_SCORE_COL}
    if label_col and label_col in df.columns:
        rename_map[label_col] = DEFAULT_LABEL_COL

    missing = [col for col in [id_col, score_col] if col not in df.columns]
    if missing:
        raise ValueError(f"Prediction file is missing required column(s): {missing}. Found columns: {list(df.columns)}")

    out = df.rename(columns=rename_map).copy()
    out = out[[c for c in [DEFAULT_ID_COL, DEFAULT_SCORE_COL, DEFAULT_LABEL_COL] if c in out.columns]]

    if out[DEFAULT_ID_COL].duplicated().any():
        dup_count = int(out[DEFAULT_ID_COL].duplicated().sum())
        raise ValueError(f"Prediction file contains duplicate ids ({dup_count} duplicates).")

    out[DEFAULT_SCORE_COL] = pd.to_numeric(out[DEFAULT_SCORE_COL], errors="coerce")
    if DEFAULT_LABEL_COL in out.columns:
        out[DEFAULT_LABEL_COL] = pd.to_numeric(out[DEFAULT_LABEL_COL], errors="coerce")

    return out


def evaluate_prediction_df(
    pred_df: pd.DataFrame,
    labels_df: Optional[pd.DataFrame],
    target_fpr: float,
) -> tuple[dict, pd.DataFrame]:
    eval_df = pred_df.copy()

    if DEFAULT_LABEL_COL not in eval_df.columns:
        if labels_df is None:
            raise ValueError(
                "No label column found in prediction file, and no dataset labels were provided. "
                "Either include labels in the CSV or use --dataset-id and --split."
            )
        eval_df = eval_df.merge(labels_df, on=DEFAULT_ID_COL, how="left", validate="one_to_one")

    n_total = len(eval_df)
    n_missing_score = int(eval_df[DEFAULT_SCORE_COL].isna().sum())
    n_missing_label = int(eval_df[DEFAULT_LABEL_COL].isna().sum())

    clean_df = eval_df.dropna(subset=[DEFAULT_SCORE_COL, DEFAULT_LABEL_COL]).copy()
    clean_df[DEFAULT_LABEL_COL] = clean_df[DEFAULT_LABEL_COL].astype(int)
    clean_df[DEFAULT_SCORE_COL] = clean_df[DEFAULT_SCORE_COL].astype(float)

    if clean_df.empty:
        raise ValueError("No valid rows remain after dropping rows with missing score/label.")

    unique_labels = sorted(clean_df[DEFAULT_LABEL_COL].unique().tolist())
    if unique_labels != [0, 1]:
        raise ValueError(f"Labels must be binary {{0,1}}. Got {unique_labels}.")

    y_true = clean_df[DEFAULT_LABEL_COL].to_numpy()
    y_score = clean_df[DEFAULT_SCORE_COL].to_numpy()

    metrics = {
        "auc": float(roc_auc_score(y_true, y_score)),
        "tpr@fpr=0.1": float(compute_tpr_at_fpr(y_true, y_score, target_fpr=target_fpr)),
        "n_total_rows": int(n_total),
        "n_eval_rows": int(len(clean_df)),
        "n_missing_score": int(n_missing_score),
        "n_missing_label": int(n_missing_label),
        "positive_rate": float(clean_df[DEFAULT_LABEL_COL].mean()),
        "target_fpr": float(target_fpr),
    }
    return metrics, clean_df


def save_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def evaluate_files(
    pred_files: Iterable[Path],
    output_dir: Path,
    id_col: str,
    score_col: str,
    label_col: str,
    labels_df: Optional[pd.DataFrame],
    target_fpr: float,
) -> pd.DataFrame:
    rows = []
    output_dir.mkdir(parents=True, exist_ok=True)

    for pred_file in pred_files:
        method_name = infer_method_name(pred_file)
        raw_df = pd.read_csv(pred_file)
        pred_df = normalize_prediction_df(raw_df, id_col=id_col, score_col=score_col, label_col=label_col)
        metrics, clean_df = evaluate_prediction_df(pred_df, labels_df=labels_df, target_fpr=target_fpr)

        metrics["method"] = method_name
        metrics["prediction_file"] = str(pred_file)
        rows.append(metrics)

        eval_csv_path = output_dir / f"{method_name}_evaluated.csv"
        metrics_json_path = output_dir / f"{method_name}_metrics.json"
        clean_df.to_csv(eval_csv_path, index=False)
        save_json(metrics, metrics_json_path)

        print(f"\n[{method_name}]")
        print(f"prediction_file: {pred_file}")
        print(f"auc: {metrics['auc']:.6f}")
        print(f"tpr@fpr=0.1: {metrics['tpr@fpr=0.1']:.6f}")
        print(f"n_eval_rows: {metrics['n_eval_rows']}")
        print(f"saved evaluated CSV -> {eval_csv_path}")
        print(f"saved metrics JSON -> {metrics_json_path}")

    comparison_df = pd.DataFrame(rows)
    comparison_df = comparison_df.sort_values(by=["auc", "tpr@fpr=0.1"], ascending=False).reset_index(drop=True)
    comparison_csv_path = output_dir / "comparison_metrics.csv"
    comparison_df.to_csv(comparison_csv_path, index=False)
    print(f"\nSaved comparison table -> {comparison_csv_path}")
    return comparison_df


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate one or more Milestone 5 prediction files.")
    parser.add_argument("--pred", action="append", default=[], help="Path to a prediction CSV. Repeat for multiple files.")
    parser.add_argument("--pred-glob", type=str, default=None, help="Glob pattern for prediction CSV files.")
    parser.add_argument("--dataset-id", type=str, default=None, help="HF dataset id used to load labels when prediction files do not include them.")
    parser.add_argument("--split", type=str, default=None, help="Dataset split name for labels, e.g. dev / validation.")
    parser.add_argument("--id-col", type=str, default=DEFAULT_ID_COL, help="ID column name in the prediction file / dataset.")
    parser.add_argument("--score-col", type=str, default=DEFAULT_SCORE_COL, help="Score column name in the prediction file.")
    parser.add_argument("--label-col", type=str, default=DEFAULT_LABEL_COL, help="Label column name in the prediction file / dataset.")
    parser.add_argument("--target-fpr", type=float, default=DEFAULT_TARGET_FPR, help="Target FPR for TPR@FPR metric.")
    parser.add_argument("--output-dir", type=str, default="milestone5/results", help="Directory for metrics and comparison outputs.")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    pred_files = expand_prediction_paths(args.pred, args.pred_glob)
    output_dir = Path(args.output_dir)

    labels_df = None
    if args.dataset_id or args.split:
        if not (args.dataset_id and args.split):
            raise ValueError("When using dataset labels, you must provide both --dataset-id and --split.")
        labels_df = load_labels_from_dataset(
            dataset_id=args.dataset_id,
            split=args.split,
            id_col=args.id_col,
            label_col=args.label_col,
        )

    comparison_df = evaluate_files(
        pred_files=pred_files,
        output_dir=output_dir,
        id_col=args.id_col,
        score_col=args.score_col,
        label_col=args.label_col,
        labels_df=labels_df,
        target_fpr=args.target_fpr,
    )

    print("\n=== Leaderboard-style comparison ===")
    printable_cols = [
        c for c in ["method", "auc", "tpr@fpr=0.1", "n_eval_rows", "n_missing_score", "n_missing_label"]
        if c in comparison_df.columns
    ]
    print(comparison_df[printable_cols].to_string(index=False))


if __name__ == "__main__":
    main()
