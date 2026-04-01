#!/usr/bin/env python3
"""
Milestone 5 multi-feature ensemble classifier.

This method reuses the VLM loss scorer to extract several features per example,
then trains a lightweight logistic-regression meta-classifier for membership
inference.

What it writes
--------------
1) milestone5/results/multi_feature_ensemble_train_features.csv
2) milestone5/results/multi_feature_ensemble_dev_features.csv
3) milestone5/results/multi_feature_ensemble_test_features.csv
4) milestone5/results/multi_feature_ensemble_dev_predictions.csv
   Columns include at least: id, score, label
5) milestone5/results/multi_feature_ensemble_test_predictions.csv
   Columns include at least: id, score
6) milestone5/submissions/multi_feature_ensemble_submission.csv
   Kaggle format: id, score

Typical usage
-------------
python milestone5/methods/multi_feature_ensemble.py

Quick debug
-----------
python milestone5/methods/multi_feature_ensemble.py --train-max-samples 100 --dev-max-samples 50 --skip-test

Then evaluate dev predictions with:
python milestone5/evaluate.py \
    --pred milestone5/results/multi_feature_ensemble_dev_predictions.csv \
    --output-dir milestone5/results
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import numpy as np
import pandas as pd
import torch
from datasets import get_dataset_split_names, load_dataset
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm

from baseline_vlm_loss import (
    DEFAULT_DATASET_ID,
    DEFAULT_LONGEST_EDGE,
    DEFAULT_MODEL_ID,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_SEED,
    DEFAULT_SUBMISSION_DIR,
    VLMLossBaseline,
    resolve_split_name,
    set_seed,
)

DEFAULT_METHOD_NAME = "multi_feature_ensemble"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Milestone 5 multi-feature ensemble method and save evaluate.py-compatible outputs."
    )
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID, help="HF model id.")
    parser.add_argument("--dataset-id", type=str, default=DEFAULT_DATASET_ID, help="HF dataset id.")
    parser.add_argument("--method-name", type=str, default=DEFAULT_METHOD_NAME, help="Prefix used in output filenames.")
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR, help="Directory for feature/prediction CSVs.")
    parser.add_argument(
        "--submission-dir",
        type=str,
        default=DEFAULT_SUBMISSION_DIR,
        help="Directory for Kaggle submission CSVs.",
    )
    parser.add_argument("--train-split", type=str, default=None, help="Explicit train split name.")
    parser.add_argument("--dev-split", type=str, default=None, help="Explicit dev split name.")
    parser.add_argument("--test-split", type=str, default=None, help="Explicit test split name.")
    parser.add_argument("--train-max-samples", type=int, default=None, help="Optional train-split cap for debugging.")
    parser.add_argument("--dev-max-samples", type=int, default=None, help="Optional dev-split cap for debugging.")
    parser.add_argument("--test-max-samples", type=int, default=None, help="Optional test-split cap for debugging.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed.")
    parser.add_argument("--longest-edge", type=int, default=DEFAULT_LONGEST_EDGE, help="Image resize longest edge.")
    parser.add_argument("--skip-dev", action="store_true", help="Do not score/predict the dev split.")
    parser.add_argument("--skip-test", action="store_true", help="Do not score/predict the test split.")
    parser.add_argument(
        "--overwrite-features",
        action="store_true",
        help="Recompute feature CSVs even if they already exist.",
    )
    parser.add_argument(
        "--classifier-c",
        type=float,
        default=1.0,
        help="Inverse regularization strength for logistic regression.",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=1000,
        help="Max iterations for logistic regression.",
    )
    parser.add_argument(
        "--save-config",
        action="store_true",
        help="Also save a JSON metadata file alongside outputs.",
    )
    return parser.parse_args()


def detect_label_column(column_names: Iterable[str]) -> Optional[str]:
    for col in ["label", "labels", "target", "membership", "is_member", "y"]:
        if col in column_names:
            return col
    return None


def safe_divide(a: float, b: float) -> float:
    if b == 0:
        return 0.0
    return float(a) / float(b)


def count_words(text: str) -> int:
    if not text:
        return 0
    return len(text.split())


def build_feature_row(
    scorer: VLMLossBaseline,
    example: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Extract one row of engineered features from the VLM loss scorer + text metadata.
    """
    result = scorer.compute_membership_score(example)

    text = example.get("text", "") or ""
    user_text, assistant_text = scorer.split_user_and_assistant(text)

    user_chars = len(user_text)
    assistant_chars = len(assistant_text)
    total_chars = len(text)

    user_words = count_words(user_text)
    assistant_words = count_words(assistant_text)
    total_words = count_words(text)

    n_tokens = int(result.get("n_assistant_tokens", 0))
    loss = float(result.get("loss", np.nan))
    score = float(result.get("score", np.nan))

    # Derived features
    neg_loss = score
    loss_times_tokens = loss * n_tokens if np.isfinite(loss) else np.nan
    score_times_tokens = neg_loss * n_tokens if np.isfinite(neg_loss) else np.nan
    log_tokens = math.log1p(max(n_tokens, 0))
    log_assistant_chars = math.log1p(max(assistant_chars, 0))
    log_assistant_words = math.log1p(max(assistant_words, 0))

    row = {
        "id": result.get("id"),
        "score": score,  # raw baseline score
        "loss": loss,
        "n_assistant_tokens": n_tokens,
        "neg_loss": neg_loss,
        "loss_times_tokens": loss_times_tokens,
        "score_times_tokens": score_times_tokens,
        "inv_n_assistant_tokens": safe_divide(1.0, max(n_tokens, 1)),
        "log_n_assistant_tokens": log_tokens,
        "user_chars": user_chars,
        "assistant_chars": assistant_chars,
        "total_chars": total_chars,
        "user_words": user_words,
        "assistant_words": assistant_words,
        "total_words": total_words,
        "assistant_chars_per_token": safe_divide(assistant_chars, max(n_tokens, 1)),
        "assistant_words_per_token": safe_divide(assistant_words, max(n_tokens, 1)),
        "user_chars_per_word": safe_divide(user_chars, max(user_words, 1)),
        "assistant_chars_per_word": safe_divide(assistant_chars, max(assistant_words, 1)),
        "char_ratio_assistant_user": safe_divide(assistant_chars, max(user_chars, 1)),
        "word_ratio_assistant_user": safe_divide(assistant_words, max(user_words, 1)),
        "log_assistant_chars": log_assistant_chars,
        "log_assistant_words": log_assistant_words,
    }

    label_col = detect_label_column(example.keys())
    if label_col is not None:
        row["label"] = example[label_col]

    return row


def extract_split_features(
    scorer: VLMLossBaseline,
    ds: Any,
    split_name: str,
    max_samples: Optional[int] = None,
) -> pd.DataFrame:
    n_total = len(ds)
    n_use = n_total if max_samples is None else min(max_samples, n_total)

    rows = []
    errors = 0
    print(f"\nExtracting features for split={split_name} | n_samples={n_use}")

    for i in tqdm(range(n_use), desc=f"Feature extraction: {split_name}"):
        ex = ds[i]
        try:
            row = build_feature_row(scorer, ex)
            row["split"] = split_name
            rows.append(row)
        except Exception as e:
            errors += 1
            label_col = detect_label_column(ex.keys())
            row = {
                "id": ex.get("id", i),
                "score": np.nan,
                "loss": np.nan,
                "n_assistant_tokens": 0,
                "neg_loss": np.nan,
                "loss_times_tokens": np.nan,
                "score_times_tokens": np.nan,
                "inv_n_assistant_tokens": np.nan,
                "log_n_assistant_tokens": np.nan,
                "user_chars": np.nan,
                "assistant_chars": np.nan,
                "total_chars": np.nan,
                "user_words": np.nan,
                "assistant_words": np.nan,
                "total_words": np.nan,
                "assistant_chars_per_token": np.nan,
                "assistant_words_per_token": np.nan,
                "user_chars_per_word": np.nan,
                "assistant_chars_per_word": np.nan,
                "char_ratio_assistant_user": np.nan,
                "word_ratio_assistant_user": np.nan,
                "log_assistant_chars": np.nan,
                "log_assistant_words": np.nan,
                "split": split_name,
                "error": str(e),
            }
            if label_col is not None:
                row["label"] = ex[label_col]
            rows.append(row)

    df = pd.DataFrame(rows)
    print(f"{split_name} finished. Errors: {errors}")
    print(df.head())
    return df


FEATURE_COLUMNS = [
    "score",
    "loss",
    "n_assistant_tokens",
    "neg_loss",
    "loss_times_tokens",
    "score_times_tokens",
    "inv_n_assistant_tokens",
    "log_n_assistant_tokens",
    "user_chars",
    "assistant_chars",
    "total_chars",
    "user_words",
    "assistant_words",
    "total_words",
    "assistant_chars_per_token",
    "assistant_words_per_token",
    "user_chars_per_word",
    "assistant_chars_per_word",
    "char_ratio_assistant_user",
    "word_ratio_assistant_user",
    "log_assistant_chars",
    "log_assistant_words",
]


def build_classifier(random_state: int, c_value: float, max_iter: int) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=c_value,
                    max_iter=max_iter,
                    random_state=random_state,
                    class_weight="balanced",
                ),
            ),
        ]
    )


def fit_classifier(
    train_df: pd.DataFrame,
    random_state: int,
    c_value: float,
    max_iter: int,
) -> Pipeline:
    if "label" not in train_df.columns:
        raise ValueError("Training dataframe must contain a label column.")

    clean_train = train_df.dropna(subset=["label"]).copy()
    clean_train["label"] = pd.to_numeric(clean_train["label"], errors="coerce")
    clean_train = clean_train.dropna(subset=["label"]).copy()
    clean_train["label"] = clean_train["label"].astype(int)

    unique_labels = sorted(clean_train["label"].unique().tolist())
    if unique_labels != [0, 1]:
        raise ValueError(f"Training labels must be binary {{0,1}}. Got {unique_labels}.")

    X_train = clean_train[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)
    y_train = clean_train["label"].to_numpy()

    model = build_classifier(random_state=random_state, c_value=c_value, max_iter=max_iter)
    model.fit(X_train, y_train)
    return model


def predict_scores(model: Pipeline, df: pd.DataFrame) -> np.ndarray:
    X = df[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)
    return model.predict_proba(X)[:, 1]


def save_features(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved features -> {path}")


def save_predictions(df: pd.DataFrame, path: Path, keep_label: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    columns = ["id", "score"]
    if keep_label and "label" in df.columns:
        columns.append("label")

    for optional_col in FEATURE_COLUMNS + ["split", "error"]:
        if optional_col in df.columns and optional_col not in columns:
            columns.append(optional_col)

    out_df = df[columns].copy()
    out_df.to_csv(path, index=False)
    print(f"Saved predictions -> {path}")


def save_submission(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    submission_df = df[["id", "score"]].copy()
    submission_df.to_csv(path, index=False)
    print(f"Saved submission -> {path}")


def save_metadata(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"Saved metadata -> {path}")


def maybe_load_or_extract_features(
    feature_path: Path,
    ds: Any,
    split_name: str,
    scorer: VLMLossBaseline,
    max_samples: Optional[int],
    overwrite: bool,
) -> pd.DataFrame:
    if feature_path.exists() and not overwrite:
        print(f"\nLoading cached features -> {feature_path}")
        return pd.read_csv(feature_path)

    df = extract_split_features(scorer=scorer, ds=ds, split_name=split_name, max_samples=max_samples)
    save_features(df, feature_path)
    return df


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir = Path(args.output_dir)
    submission_dir = Path(args.submission_dir)

    print("torch:", torch.__version__)
    print("Using device:", device)
    print("Dataset:", args.dataset_id)
    print("Model:", args.model_id)

    available_splits = get_dataset_split_names(args.dataset_id)
    print("Available splits:", available_splits)

    train_split_name = resolve_split_name(available_splits, args.train_split, ["train", "training"])
    dev_split_name = resolve_split_name(available_splits, args.dev_split, ["validation", "val", "dev"])
    test_split_name = resolve_split_name(available_splits, args.test_split, ["test", "testing"])

    if train_split_name is None:
        raise ValueError("Could not auto-detect a train split. Pass --train-split explicitly.")

    scorer = VLMLossBaseline(
        model_id=args.model_id,
        device=device,
        longest_edge=args.longest_edge,
    )

    metadata: Dict[str, Any] = {
        "method_name": args.method_name,
        "model_id": args.model_id,
        "dataset_id": args.dataset_id,
        "device": device,
        "seed": args.seed,
        "train_max_samples": args.train_max_samples,
        "dev_max_samples": args.dev_max_samples,
        "test_max_samples": args.test_max_samples,
        "available_splits": available_splits,
        "resolved_train_split": train_split_name,
        "resolved_dev_split": dev_split_name,
        "resolved_test_split": test_split_name,
        "feature_columns": FEATURE_COLUMNS,
        "classifier": "LogisticRegression",
        "classifier_c": args.classifier_c,
        "classifier_max_iter": args.max_iter,
    }

    # Train features
    train_ds = load_dataset(args.dataset_id, split=train_split_name)
    train_feature_path = output_dir / f"{args.method_name}_train_features.csv"
    train_df = maybe_load_or_extract_features(
        feature_path=train_feature_path,
        ds=train_ds,
        split_name=train_split_name,
        scorer=scorer,
        max_samples=args.train_max_samples,
        overwrite=args.overwrite_features,
    )
    metadata["train_feature_file"] = str(train_feature_path)
    metadata["n_train_rows"] = int(len(train_df))

    model = fit_classifier(
        train_df=train_df,
        random_state=args.seed,
        c_value=args.classifier_c,
        max_iter=args.max_iter,
    )

    # Dev predictions
    if not args.skip_dev:
        if dev_split_name is None:
            raise ValueError("Could not auto-detect a dev split. Pass --dev-split explicitly.")
        dev_ds = load_dataset(args.dataset_id, split=dev_split_name)
        dev_feature_path = output_dir / f"{args.method_name}_dev_features.csv"
        dev_df = maybe_load_or_extract_features(
            feature_path=dev_feature_path,
            ds=dev_ds,
            split_name=dev_split_name,
            scorer=scorer,
            max_samples=args.dev_max_samples,
            overwrite=args.overwrite_features,
        )
        dev_df = dev_df.copy()
        dev_df["score"] = predict_scores(model, dev_df)

        dev_pred_path = output_dir / f"{args.method_name}_dev_predictions.csv"
        save_predictions(dev_df, dev_pred_path, keep_label=True)

        metadata["dev_feature_file"] = str(dev_feature_path)
        metadata["dev_prediction_file"] = str(dev_pred_path)
        metadata["n_dev_rows"] = int(len(dev_df))

    # Test predictions
    if not args.skip_test:
        if test_split_name is None:
            raise ValueError("Could not auto-detect a test split. Pass --test-split explicitly.")
        test_ds = load_dataset(args.dataset_id, split=test_split_name)
        test_feature_path = output_dir / f"{args.method_name}_test_features.csv"
        test_df = maybe_load_or_extract_features(
            feature_path=test_feature_path,
            ds=test_ds,
            split_name=test_split_name,
            scorer=scorer,
            max_samples=args.test_max_samples,
            overwrite=args.overwrite_features,
        )
        test_df = test_df.copy()
        test_df["score"] = predict_scores(model, test_df)

        test_pred_path = output_dir / f"{args.method_name}_test_predictions.csv"
        submission_path = submission_dir / f"{args.method_name}_submission.csv"

        save_predictions(test_df, test_pred_path, keep_label=False)
        save_submission(test_df, submission_path)

        metadata["test_feature_file"] = str(test_feature_path)
        metadata["test_prediction_file"] = str(test_pred_path)
        metadata["submission_file"] = str(submission_path)
        metadata["n_test_rows"] = int(len(test_df))

    if args.save_config:
        metadata_path = output_dir / f"{args.method_name}_run_metadata.json"
        save_metadata(metadata_path, metadata)

    print("\nDone.")
    if not args.skip_dev:
        print(
            "Run evaluation with:\n"
            f"python milestone5/evaluate.py --pred {output_dir / f'{args.method_name}_dev_predictions.csv'} --output-dir {output_dir}"
        )


if __name__ == "__main__":
    main()