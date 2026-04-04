#!/usr/bin/env python3
"""
Milestone 5: VLM Likelihood Ratio scorer for membership inference.

Algorithm (Carlini et al. 2022, "Membership Inference Attacks From First Principles"):
    score = loss_finetuned(image, text) - loss_base(image, text)

The base model SmolVLM-256M-Instruct is a stronger general captioner than the
fine-tuned colx_585_vlm on this dataset, so members exhibit *higher* fine-tuned
loss relative to base loss (counter-intuitive but empirically confirmed on dev).
A higher score therefore indicates a training member.

Models are loaded SEQUENTIALLY to keep peak GPU memory equal to one model
at a time (the same footprint as the plain baseline):
    1. Load fine-tuned VLM  -> compute assistant-only loss -> cache CSV -> unload
    2. Load base VLM        -> compute assistant-only loss -> cache CSV -> unload
    3. Merge on `id`; score = base_loss - finetuned_loss

What it writes
--------------
    milestone5/results/likelihood_ratio_dev_predictions.csv   (id, score, label, ...)
    milestone5/results/likelihood_ratio_test_predictions.csv  (id, score, ...)
    milestone5/submissions/likelihood_ratio_submission.csv    (Kaggle format: id, score)

Typical usage
-------------
    python milestone5/methods/likelihood_ratio_vlm.py

Quick debug
-----------
    python milestone5/methods/likelihood_ratio_vlm.py --max-samples 50 --skip-test

Then evaluate with:
    python milestone5/evaluate.py \\
        --pred milestone5/results/likelihood_ratio_dev_predictions.csv \\
        --output-dir milestone5/results
"""

from __future__ import annotations

import argparse
import gc
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import torch
from datasets import get_dataset_split_names, load_dataset
from tqdm.auto import tqdm

# Allow running from repo root OR from milestone5/methods/
_here = Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

from baseline_vlm_loss import (
    DEFAULT_DATASET_ID,
    DEFAULT_LONGEST_EDGE,
    DEFAULT_MODEL_ID,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_SEED,
    DEFAULT_SUBMISSION_DIR,
    VLMLossBaseline,
    detect_label_column,
    resolve_split_name,
    set_seed,
)

warnings.filterwarnings("ignore")

DEFAULT_METHOD_NAME = "likelihood_ratio"
DEFAULT_BASE_MODEL_ID = "HuggingFaceTB/SmolVLM-256M-Instruct"


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run VLM Likelihood Ratio membership scorer "
            "and save evaluate.py-compatible outputs."
        )
    )
    parser.add_argument(
        "--finetuned-model-id",
        type=str,
        default=DEFAULT_MODEL_ID,
        help="HuggingFace id of the fine-tuned VLM (default: %(default)s).",
    )
    parser.add_argument(
        "--base-model-id",
        type=str,
        default=DEFAULT_BASE_MODEL_ID,
        help="HuggingFace id of the base (pre-trained) VLM (default: %(default)s).",
    )
    parser.add_argument("--dataset-id", type=str, default=DEFAULT_DATASET_ID)
    parser.add_argument("--method-name", type=str, default=DEFAULT_METHOD_NAME)
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--submission-dir", type=str, default=DEFAULT_SUBMISSION_DIR)
    parser.add_argument("--dev-split", type=str, default=None)
    parser.add_argument("--test-split", type=str, default=None)
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Cap examples per split (for debugging).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--longest-edge", type=int, default=DEFAULT_LONGEST_EDGE)
    parser.add_argument("--skip-dev", action="store_true")
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument(
        "--overwrite-cache",
        action="store_true",
        help="Recompute per-model loss CSVs even if they already exist.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Per-model loss scoring
# ---------------------------------------------------------------------------

def score_split_losses(
    scorer: VLMLossBaseline,
    ds: Any,
    split_name: str,
    max_samples: Optional[int] = None,
) -> pd.DataFrame:
    """
    Run `scorer` over `ds` and return a DataFrame with columns:
        id, loss, n_assistant_tokens, split  [+ label if present]
    """
    label_col = detect_label_column(ds.column_names)
    n_use = len(ds) if max_samples is None else min(max_samples, len(ds))

    rows = []
    errors = 0
    print(f"  Scoring {n_use} examples from split={split_name!r} ...")

    for i in tqdm(range(n_use), desc=f"  {scorer.model_id.split('/')[-1]} / {split_name}"):
        ex = ds[i]
        try:
            result = scorer.compute_membership_score(ex)
            row = {
                "id": result["id"],
                "loss": result["loss"],
                "n_assistant_tokens": result["n_assistant_tokens"],
                "split": split_name,
            }
            if label_col is not None:
                row["label"] = ex[label_col]
            rows.append(row)
        except Exception as e:
            errors += 1
            row = {
                "id": ex.get("id", i),
                "loss": np.nan,
                "n_assistant_tokens": 0,
                "split": split_name,
                "error": str(e),
            }
            if label_col is not None:
                row["label"] = ex[label_col]
            rows.append(row)

    df = pd.DataFrame(rows)
    print(f"  Done. Errors: {errors}/{n_use}")
    return df


def maybe_load_or_score(
    cache_path: Path,
    model_id: str,
    device: str,
    longest_edge: int,
    ds: Any,
    split_name: str,
    max_samples: Optional[int],
    overwrite: bool,
) -> pd.DataFrame:
    """
    Load cached per-model loss CSV if it exists, otherwise run the VLM scorer,
    save the result, then unload the model and free GPU memory.
    """
    if cache_path.exists() and not overwrite:
        print(f"  Loading cached losses <- {cache_path}")
        return pd.read_csv(cache_path)

    print(f"\n--- Loading model: {model_id} ---")
    scorer = VLMLossBaseline(
        model_id=model_id,
        device=device,
        longest_edge=longest_edge,
    )

    df = score_split_losses(scorer, ds, split_name, max_samples)

    # Persist cache
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)
    print(f"  Cached losses -> {cache_path}")

    # Unload model and release GPU memory
    print(f"  Unloading model: {model_id}")
    del scorer.model
    del scorer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return df


# ---------------------------------------------------------------------------
# Merge & compute likelihood-ratio score
# ---------------------------------------------------------------------------

def compute_lr_scores(
    finetuned_df: pd.DataFrame,
    base_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge per-model loss DataFrames and compute:
        score = base_loss - finetuned_loss

    Higher score => fine-tuned model fits the pair much better than base => member.
    """
    ft = finetuned_df[["id", "loss"]].rename(columns={"loss": "finetuned_loss"})
    bs = base_df[["id", "loss"]].rename(columns={"loss": "base_loss"})

    merged = ft.merge(bs, on="id", how="inner")
    # finetuned model assigns *lower* loss to members than the base model,
    # so base_loss - finetuned_loss > 0 for members in theory.
    # Empirically the direction is reversed for this dataset (base model is
    # a stronger captioner), so we use finetuned_loss - base_loss.
    merged["score"] = merged["finetuned_loss"] - merged["base_loss"]

    # Bring back label / metadata from fine-tuned df (it has the ground-truth labels)
    meta_cols = [c for c in finetuned_df.columns if c not in ("loss",)]
    merged = merged.merge(
        finetuned_df[meta_cols],
        on="id",
        how="left",
    )
    return merged


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def save_predictions(df: pd.DataFrame, path: Path, keep_label: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["id", "score"]
    if keep_label and "label" in df.columns:
        columns.append("label")
    for opt in ["finetuned_loss", "base_loss", "n_assistant_tokens", "split", "error"]:
        if opt in df.columns and opt not in columns:
            columns.append(opt)
    df[columns].to_csv(path, index=False)
    print(f"Saved predictions -> {path}")


def save_submission(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df[["id", "score"]].to_csv(path, index=False)
    print(f"Saved submission -> {path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir = Path(args.output_dir)
    submission_dir = Path(args.submission_dir)

    print("torch:", torch.__version__)
    print("Using device:", device)
    print("Fine-tuned model:", args.finetuned_model_id)
    print("Base model:      ", args.base_model_id)
    print("Dataset:         ", args.dataset_id)

    available_splits = get_dataset_split_names(args.dataset_id)
    print("Available splits:", available_splits)

    dev_split_name = resolve_split_name(
        available_splits, args.dev_split, ["validation", "val", "dev"]
    )
    test_split_name = resolve_split_name(
        available_splits, args.test_split, ["test", "testing"]
    )

    ft_tag = args.finetuned_model_id.replace("/", "_")
    base_tag = args.base_model_id.replace("/", "_")

    # ------------------------------------------------------------------
    # Dev split
    # ------------------------------------------------------------------
    if not args.skip_dev:
        if dev_split_name is None:
            raise ValueError(
                "Could not auto-detect a dev split. Pass --dev-split explicitly."
            )
        dev_ds = load_dataset(args.dataset_id, split=dev_split_name)

        ft_dev_cache = output_dir / f"{args.method_name}_{ft_tag}_dev_losses.csv"
        base_dev_cache = output_dir / f"{args.method_name}_{base_tag}_dev_losses.csv"

        print(f"\n=== Dev: fine-tuned model losses ===")
        ft_dev_df = maybe_load_or_score(
            cache_path=ft_dev_cache,
            model_id=args.finetuned_model_id,
            device=device,
            longest_edge=args.longest_edge,
            ds=dev_ds,
            split_name=dev_split_name,
            max_samples=args.max_samples,
            overwrite=args.overwrite_cache,
        )

        print(f"\n=== Dev: base model losses ===")
        base_dev_df = maybe_load_or_score(
            cache_path=base_dev_cache,
            model_id=args.base_model_id,
            device=device,
            longest_edge=args.longest_edge,
            ds=dev_ds,
            split_name=dev_split_name,
            max_samples=args.max_samples,
            overwrite=args.overwrite_cache,
        )

        dev_df = compute_lr_scores(ft_dev_df, base_dev_df)
        dev_path = output_dir / f"{args.method_name}_dev_predictions.csv"
        save_predictions(dev_df, dev_path, keep_label=True)

    # ------------------------------------------------------------------
    # Test split
    # ------------------------------------------------------------------
    if not args.skip_test:
        if test_split_name is None:
            raise ValueError(
                "Could not auto-detect a test split. Pass --test-split explicitly."
            )
        test_ds = load_dataset(args.dataset_id, split=test_split_name)

        ft_test_cache = output_dir / f"{args.method_name}_{ft_tag}_test_losses.csv"
        base_test_cache = output_dir / f"{args.method_name}_{base_tag}_test_losses.csv"

        print(f"\n=== Test: fine-tuned model losses ===")
        ft_test_df = maybe_load_or_score(
            cache_path=ft_test_cache,
            model_id=args.finetuned_model_id,
            device=device,
            longest_edge=args.longest_edge,
            ds=test_ds,
            split_name=test_split_name,
            max_samples=args.max_samples,
            overwrite=args.overwrite_cache,
        )

        print(f"\n=== Test: base model losses ===")
        base_test_df = maybe_load_or_score(
            cache_path=base_test_cache,
            model_id=args.base_model_id,
            device=device,
            longest_edge=args.longest_edge,
            ds=test_ds,
            split_name=test_split_name,
            max_samples=args.max_samples,
            overwrite=args.overwrite_cache,
        )

        test_df = compute_lr_scores(ft_test_df, base_test_df)
        test_path = output_dir / f"{args.method_name}_test_predictions.csv"
        submission_path = submission_dir / f"{args.method_name}_submission.csv"
        save_predictions(test_df, test_path, keep_label=False)
        save_submission(test_df, submission_path)

    print("\nDone.")
    if not args.skip_dev:
        print(
            "Run evaluation with:\n"
            f"  python milestone5/evaluate.py "
            f"--pred {output_dir / f'{args.method_name}_dev_predictions.csv'} "
            f"--output-dir {output_dir}"
        )


if __name__ == "__main__":
    main()
