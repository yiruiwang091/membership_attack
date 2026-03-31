#!/usr/bin/env python3
"""
Milestone 5 baseline VLM loss scorer.

This script keeps the original loss-based scoring idea from the uploaded
baseline, but changes the outputs to match the shared evaluate.py pipeline.

What it writes
--------------
1) milestone5/results/baseline_dev_predictions.csv
   Columns include at least: id, score, label

2) milestone5/results/baseline_test_predictions.csv
   Columns include at least: id, score

3) milestone5/submissions/baseline_submission.csv
   Kaggle format: id, score

Typical usage
-------------
python baseline_vlm_loss_milestone5.py

Quick debug
-----------
python baseline_vlm_loss_milestone5.py --max-samples 50 --skip-test

Then evaluate the dev predictions with:
python milestone5/evaluate.py \
    --pred milestone5/results/baseline_dev_predictions.csv \
    --output-dir milestone5/results
"""

from __future__ import annotations

import argparse
import io
import json
import random
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from datasets import get_dataset_split_names, load_dataset
from PIL import Image
from tqdm.auto import tqdm
from transformers import AutoProcessor, SmolVLMForConditionalGeneration

warnings.filterwarnings("ignore")

DEFAULT_MODEL_ID = "UBC-SLIME/colx_585_vlm"
DEFAULT_DATASET_ID = "UBC-SLIME/colx585_group_project_data"
DEFAULT_METHOD_NAME = "baseline"
DEFAULT_OUTPUT_DIR = "milestone5/results"
DEFAULT_SUBMISSION_DIR = "milestone5/submissions"
DEFAULT_LONGEST_EDGE = 512
DEFAULT_SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Milestone 5 VLM-loss baseline and save evaluate.py-compatible outputs.")
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID, help="HF model id.")
    parser.add_argument("--dataset-id", type=str, default=DEFAULT_DATASET_ID, help="HF dataset id.")
    parser.add_argument("--method-name", type=str, default=DEFAULT_METHOD_NAME, help="Prefix used in output filenames.")
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR, help="Directory for dev/test prediction CSVs.")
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
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional limit for quick debugging on each scored split.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed.")
    parser.add_argument("--longest-edge", type=int, default=DEFAULT_LONGEST_EDGE, help="Image resize longest edge.")
    parser.add_argument("--skip-dev", action="store_true", help="Do not score the dev split.")
    parser.add_argument("--skip-test", action="store_true", help="Do not score the test split.")
    parser.add_argument(
        "--save-config",
        action="store_true",
        help="Also save a small JSON config/metadata file alongside outputs.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def detect_label_column(column_names: Iterable[str]) -> Optional[str]:
    for col in ["label", "labels", "target", "membership", "y"]:
        if col in column_names:
            return col
    return None


def resolve_split_name(available_splits: Iterable[str], explicit_name: Optional[str], candidates: list[str]) -> Optional[str]:
    available = list(available_splits)
    if explicit_name:
        if explicit_name not in available:
            raise ValueError(f"Requested split '{explicit_name}' not found. Available splits: {available}")
        return explicit_name
    for candidate in candidates:
        if candidate in available:
            return candidate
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


class VLMLossBaseline:
    def __init__(
        self,
        model_id: str,
        device: str,
        longest_edge: int,
    ) -> None:
        self.model_id = model_id
        self.device = device

        print("Loading processor...")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.processor.image_processor.do_image_splitting = False
        self.processor.image_processor.size = {"longest_edge": longest_edge}
        self.processor.image_processor.max_image_size = {"longest_edge": longest_edge}

        print("Loading model...")
        self.model = SmolVLMForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            _attn_implementation="sdpa",
            trust_remote_code=True,
        ).to(device)
        self.model.eval()
        print(f"Model ready on {device}.")

    @staticmethod
    def split_user_and_assistant(text: str) -> Tuple[str, str]:
        if text is None:
            return "", ""
        parts = text.split("\n", 1)
        user_text = parts[0].strip()
        assistant_text = parts[1].strip() if len(parts) > 1 else ""
        return user_text, assistant_text

    def move_inputs_to_device(self, inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        moved = {k: v.to(self.device) for k, v in inputs.items()}
        if self.device == "cuda":
            for k, v in moved.items():
                if torch.is_tensor(v) and v.dtype == torch.float32:
                    moved[k] = v.to(torch.bfloat16)
        return moved

    def get_prompt_and_full_text(self, user_text: str, assistant_text: str) -> Tuple[str, str]:
        prompt_messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": user_text},
                ],
            }
        ]

        full_messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": user_text},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": assistant_text},
                ],
            },
        ]

        prompt_text = self.processor.apply_chat_template(
            prompt_messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        full_text = self.processor.apply_chat_template(
            full_messages,
            tokenize=False,
        )
        return prompt_text, full_text

    def compute_membership_score(self, example: Dict[str, Any]) -> Dict[str, Any]:
        """
        score = - assistant_only_loss
        Higher score => more likely to be a seen image-caption pair.
        """
        example_id = example.get("id", None)
        text = example.get("text", "")

        image = load_image_from_example(example)
        user_text, assistant_text = self.split_user_and_assistant(text)

        if assistant_text == "":
            return {
                "id": example_id,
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
                "id": example_id,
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
            "id": example_id,
            "score": score,
            "loss": loss_value,
            "n_assistant_tokens": n_assistant_tokens,
        }


def score_split(
    scorer: VLMLossBaseline,
    ds: Any,
    split_name: str,
    max_samples: Optional[int] = None,
) -> pd.DataFrame:
    label_col = detect_label_column(ds.column_names)
    n_total = len(ds)
    n_use = n_total if max_samples is None else min(max_samples, n_total)

    rows = []
    errors = 0
    print(f"\nScoring split={split_name} | n_samples={n_use}")

    for i in tqdm(range(n_use), desc=f"Scoring {split_name}"):
        ex = ds[i]
        try:
            result = scorer.compute_membership_score(ex)
            row = {
                "id": result["id"],
                "score": result["score"],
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
                "score": np.nan,
                "loss": np.nan,
                "n_assistant_tokens": 0,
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

    for optional_col in ["loss", "n_assistant_tokens", "split", "error"]:
        if optional_col in df.columns:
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
        "max_samples": args.max_samples,
        "available_splits": available_splits,
        "resolved_dev_split": dev_split_name,
        "resolved_test_split": test_split_name,
    }

    if not args.skip_dev:
        if dev_split_name is None:
            raise ValueError("Could not auto-detect a dev split. Pass --dev-split explicitly.")
        dev_ds = load_dataset(args.dataset_id, split=dev_split_name)
        dev_df = score_split(scorer, dev_ds, split_name=dev_split_name, max_samples=args.max_samples)
        dev_path = output_dir / f"{args.method_name}_dev_predictions.csv"
        save_predictions(dev_df, dev_path, keep_label=True)
        metadata["dev_prediction_file"] = str(dev_path)
        metadata["n_dev_rows"] = int(len(dev_df))

    if not args.skip_test:
        if test_split_name is None:
            raise ValueError("Could not auto-detect a test split. Pass --test-split explicitly.")
        test_ds = load_dataset(args.dataset_id, split=test_split_name)
        test_df = score_split(scorer, test_ds, split_name=test_split_name, max_samples=args.max_samples)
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
            f"python milestone5/evaluate.py --pred {output_dir / f'{args.method_name}_dev_predictions.csv'} --output-dir {output_dir}"
        )


if __name__ == "__main__":
    main()
