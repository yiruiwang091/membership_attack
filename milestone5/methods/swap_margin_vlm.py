#!/usr/bin/env python3
"""
Milestone 5 swap-margin VLM scorer.

Idea
----
For each example (image, text), compute the normal loss-based score for the
true pair, then compare it against mismatched pairs:
- same image + random other captions
- random other images + same caption

Final score:
    final_score = base_score
                  - alpha_text  * avg_text_swap_score
                  - alpha_image * avg_image_swap_score

Higher score => more likely to be a member.

What it writes
--------------
1) milestone5/results/swap_margin_dev_predictions.csv
   Columns include at least: id, score, label

2) milestone5/results/swap_margin_test_predictions.csv
   Columns include at least: id, score

3) milestone5/submissions/swap_margin_submission.csv
   Kaggle format: id, score

Typical usage
-------------
python milestone5/methods/swap_margin_vlm.py

Quick debug
-----------
python milestone5/methods/swap_margin_vlm.py --dev-max-samples 50 --skip-test

Then evaluate dev predictions with:
python milestone5/evaluate.py \
    --pred milestone5/results/swap_margin_dev_predictions.csv \
    --dataset-id UBC-SLIME/colx585_group_project_data \
    --split validation \
    --label-col is_member \
    --output-dir milestone5/results
"""

from __future__ import annotations

import argparse
import io
import json
import random
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import numpy as np
import pandas as pd
import torch
from datasets import get_dataset_split_names, load_dataset
from PIL import Image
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

warnings.filterwarnings("ignore")

DEFAULT_METHOD_NAME = "swap_margin"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Milestone 5 swap-margin method and save evaluate.py-compatible outputs."
    )
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID, help="HF model id.")
    parser.add_argument("--dataset-id", type=str, default=DEFAULT_DATASET_ID, help="HF dataset id.")
    parser.add_argument("--method-name", type=str, default=DEFAULT_METHOD_NAME, help="Prefix used in output filenames.")
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR, help="Directory for prediction CSVs.")
    parser.add_argument(
        "--submission-dir",
        type=str,
        default=DEFAULT_SUBMISSION_DIR,
        help="Directory for Kaggle submission CSVs.",
    )
    parser.add_argument(
        "--dev-split",
        type=str,
        default=None,
        help="Explicit dev split name. If omitted, auto-detect from validation/val/dev.",
    )
    parser.add_argument(
        "--test-split",
        type=str,
        default=None,
        help="Explicit test split name. If omitted, auto-detect from test/testing.",
    )
    parser.add_argument("--dev-max-samples", type=int, default=None, help="Optional dev-split cap for debugging.")
    parser.add_argument("--test-max-samples", type=int, default=None, help="Optional test-split cap for debugging.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed.")
    parser.add_argument("--longest-edge", type=int, default=DEFAULT_LONGEST_EDGE, help="Image resize longest edge.")
    parser.add_argument("--skip-dev", action="store_true", help="Do not score the dev split.")
    parser.add_argument("--skip-test", action="store_true", help="Do not score the test split.")
    parser.add_argument(
        "--num-text-swaps",
        type=int,
        default=2,
        help="Number of random caption swaps per example.",
    )
    parser.add_argument(
        "--num-image-swaps",
        type=int,
        default=2,
        help="Number of random image swaps per example.",
    )
    parser.add_argument(
        "--alpha-text",
        type=float,
        default=0.5,
        help="Weight for average text-swap score in the final margin.",
    )
    parser.add_argument(
        "--alpha-image",
        type=float,
        default=0.5,
        help="Weight for average image-swap score in the final margin.",
    )
    parser.add_argument(
        "--save-config",
        action="store_true",
        help="Also save a small JSON config/metadata file alongside outputs.",
    )
    return parser.parse_args()


def detect_label_column(column_names: Iterable[str]) -> Optional[str]:
    for col in ["label", "labels", "target", "membership", "is_member", "y"]:
        if col in column_names:
            return col
    return None


def load_image_from_example(example: Dict[str, Any]) -> Image.Image:
    img = example["image"]

    if isinstance(img, dict) and "bytes" in img:
        return Image.open(io.BytesIO(img["bytes"])).convert("RGB")

    if isinstance(img, Image.Image):
        return img.convert("RGB")

    try:
        return img.convert("RGB")
    except Exception as e:
        raise ValueError(f"Could not decode image for example id={example.get('id')}") from e


class VLMSwapMarginScorer(VLMLossBaseline):
    def compute_score_from_image_and_text(self, image: Image.Image, text: str) -> Dict[str, Any]:
        """
        score = - assistant_only_loss
        Higher score => more likely to be a seen image-caption pair.
        """
        user_text, assistant_text = self.split_user_and_assistant(text)

        if assistant_text == "":
            return {
                "score": float("-inf"),
                "loss": float("inf"),
                "n_assistant_tokens": 0,
            }

        prompt_text, full_text = self.get_prompt_and_full_text(user_text, assistant_text)

        prompt_inputs = self.processor(
            text=prompt_text,
            images=[image],
            return_tensors="pt",
        )
        full_inputs = self.processor(
            text=full_text,
            images=[image],
            return_tensors="pt",
        )

        prompt_len = prompt_inputs["input_ids"].shape[1]
        full_inputs = self.move_inputs_to_device(full_inputs)

        labels = full_inputs["input_ids"].clone()
        pad_token_id = self.processor.tokenizer.pad_token_id
        if pad_token_id is not None:
            labels[labels == pad_token_id] = -100

        labels[:, :prompt_len] = -100
        n_assistant_tokens = int((labels != -100).sum().item())

        if n_assistant_tokens == 0:
            return {
                "score": float("-inf"),
                "loss": float("inf"),
                "n_assistant_tokens": 0,
            }

        with torch.no_grad():
            outputs = self.model(**full_inputs, labels=labels)
            loss = outputs.loss

        loss_value = float(loss.item())
        score = -loss_value

        return {
            "score": score,
            "loss": loss_value,
            "n_assistant_tokens": n_assistant_tokens,
        }


def sample_other_indices(
    rng: np.random.Generator,
    n: int,
    current_idx: int,
    k: int,
) -> list[int]:
    if k <= 0 or n <= 1:
        return []

    target = min(k, n - 1)
    chosen: set[int] = set()

    while len(chosen) < target:
        j = int(rng.integers(0, n))
        if j != current_idx:
            chosen.add(j)

    return list(chosen)


def average_or_nan(values: list[float]) -> float:
    if not values:
        return float("nan")
    return float(np.mean(values))


def score_split(
    scorer: VLMSwapMarginScorer,
    ds: Any,
    split_name: str,
    num_text_swaps: int,
    num_image_swaps: int,
    alpha_text: float,
    alpha_image: float,
    seed: int,
    max_samples: Optional[int] = None,
) -> pd.DataFrame:
    label_col = detect_label_column(ds.column_names)
    n_total = len(ds)
    n_use = n_total if max_samples is None else min(max_samples, n_total)
    rng = np.random.default_rng(seed)

    rows = []
    errors = 0
    print(f"\nScoring split={split_name} | n_samples={n_use}")

    for i in tqdm(range(n_use), desc=f"Scoring {split_name}"):
        ex = ds[i]

        try:
            original_image = load_image_from_example(ex)
            original_text = ex.get("text", "")

            base_result = scorer.compute_score_from_image_and_text(original_image, original_text)
            base_score = float(base_result["score"])

            text_swap_scores: list[float] = []
            for j in sample_other_indices(rng, n_use, i, num_text_swaps):
                swap_text = ds[j].get("text", "")
                swap_result = scorer.compute_score_from_image_and_text(original_image, swap_text)
                text_swap_scores.append(float(swap_result["score"]))

            image_swap_scores: list[float] = []
            for j in sample_other_indices(rng, n_use, i, num_image_swaps):
                swap_image = load_image_from_example(ds[j])
                swap_result = scorer.compute_score_from_image_and_text(swap_image, original_text)
                image_swap_scores.append(float(swap_result["score"]))

            avg_text_swap_score = average_or_nan(text_swap_scores)
            avg_image_swap_score = average_or_nan(image_swap_scores)

            text_margin = (
                base_score - avg_text_swap_score
                if np.isfinite(avg_text_swap_score)
                else float("nan")
            )
            image_margin = (
                base_score - avg_image_swap_score
                if np.isfinite(avg_image_swap_score)
                else float("nan")
            )

            final_score = base_score
            if np.isfinite(avg_text_swap_score):
                final_score -= alpha_text * avg_text_swap_score
            if np.isfinite(avg_image_swap_score):
                final_score -= alpha_image * avg_image_swap_score

            row = {
                "id": ex.get("id", i),
                "score": final_score,
                "base_score": base_score,
                "base_loss": float(base_result["loss"]),
                "n_assistant_tokens": int(base_result["n_assistant_tokens"]),
                "avg_text_swap_score": avg_text_swap_score,
                "avg_image_swap_score": avg_image_swap_score,
                "text_margin": text_margin,
                "image_margin": image_margin,
                "num_text_swaps": int(len(text_swap_scores)),
                "num_image_swaps": int(len(image_swap_scores)),
                "alpha_text": float(alpha_text),
                "alpha_image": float(alpha_image),
                "split": split_name,
            }
            if label_col is not None:
                row["label"] = ex[label_col]

            rows.append(row)

        except Exception as e:
            errors += 1
            row = {
                "id": ex.get("id", i),
                "score": np.nan,
                "base_score": np.nan,
                "base_loss": np.nan,
                "n_assistant_tokens": 0,
                "avg_text_swap_score": np.nan,
                "avg_image_swap_score": np.nan,
                "text_margin": np.nan,
                "image_margin": np.nan,
                "num_text_swaps": 0,
                "num_image_swaps": 0,
                "alpha_text": float(alpha_text),
                "alpha_image": float(alpha_image),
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


def save_predictions(df: pd.DataFrame, path: Path, keep_label: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    columns = ["id", "score"]
    if keep_label and "label" in df.columns:
        columns.append("label")

    for optional_col in [
        "base_score",
        "base_loss",
        "n_assistant_tokens",
        "avg_text_swap_score",
        "avg_image_swap_score",
        "text_margin",
        "image_margin",
        "num_text_swaps",
        "num_image_swaps",
        "alpha_text",
        "alpha_image",
        "split",
        "error",
    ]:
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


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir = Path(args.output_dir)
    submission_dir = Path(args.submission_dir)

    print("torch:", torch.__version__)
    print("Using device:", device)
    print("Dataset:", args.dataset_id)
    print("Model:", args.model_id)

    available_splits = get_dataset_split_names(args.dataset_id)
    print("Available splits:", available_splits)

    dev_split_name = resolve_split_name(available_splits, args.dev_split, ["validation", "val", "dev"])
    test_split_name = resolve_split_name(available_splits, args.test_split, ["test", "testing"])

    scorer = VLMSwapMarginScorer(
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
        "num_text_swaps": args.num_text_swaps,
        "num_image_swaps": args.num_image_swaps,
        "alpha_text": args.alpha_text,
        "alpha_image": args.alpha_image,
        "dev_max_samples": args.dev_max_samples,
        "test_max_samples": args.test_max_samples,
        "available_splits": available_splits,
        "resolved_dev_split": dev_split_name,
        "resolved_test_split": test_split_name,
    }

    if not args.skip_dev:
        if dev_split_name is None:
            raise ValueError("Could not auto-detect a dev split. Pass --dev-split explicitly.")
        dev_ds = load_dataset(args.dataset_id, split=dev_split_name)
        dev_df = score_split(
            scorer=scorer,
            ds=dev_ds,
            split_name=dev_split_name,
            num_text_swaps=args.num_text_swaps,
            num_image_swaps=args.num_image_swaps,
            alpha_text=args.alpha_text,
            alpha_image=args.alpha_image,
            seed=args.seed,
            max_samples=args.dev_max_samples,
        )
        dev_path = output_dir / f"{args.method_name}_dev_predictions.csv"
        save_predictions(dev_df, dev_path, keep_label=True)
        metadata["dev_prediction_file"] = str(dev_path)
        metadata["n_dev_rows"] = int(len(dev_df))

    if not args.skip_test:
        if test_split_name is None:
            raise ValueError("Could not auto-detect a test split. Pass --test-split explicitly.")
        test_ds = load_dataset(args.dataset_id, split=test_split_name)
        test_df = score_split(
            scorer=scorer,
            ds=test_ds,
            split_name=test_split_name,
            num_text_swaps=args.num_text_swaps,
            num_image_swaps=args.num_image_swaps,
            alpha_text=args.alpha_text,
            alpha_image=args.alpha_image,
            seed=args.seed + 1,
            max_samples=args.test_max_samples,
        )
        test_path = output_dir / f"{args.method_name}_test_predictions.csv"
        submission_path = submission_dir / f"{args.method_name}_submission.csv"
        save_predictions(test_df, test_path, keep_label=False)
        save_submission(test_df, submission_path)
        metadata["test_prediction_file"] = str(test_path)
        metadata["submission_file"] = str(submission_path)
        metadata["n_test_rows"] = int(len(test_df))

    if args.save_config:
        metadata_path = output_dir / f"{args.method_name}_run_metadata.json"
        save_metadata(metadata_path, metadata)

    print("\nDone.")
    if not args.skip_dev:
        print(
            "Run evaluation with:\n"
            f"python milestone5/evaluate.py "
            f"--pred {output_dir / f'{args.method_name}_dev_predictions.csv'} "
            f"--dataset-id {args.dataset_id} "
            f"--split {dev_split_name} "
            f"--label-col is_member "
            f"--output-dir {output_dir}"
        )


if __name__ == "__main__":
    main()