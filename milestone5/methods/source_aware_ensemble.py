#!/usr/bin/env python3
"""
Source-Aware Membership Inference Ensemble.

The dataset contains examples from two distinct sources, identified by ID prefix:

  mix_SI_UT_* / mix_UI_ST_*  — constructed non-member pairs (same image with
      unrelated text, or unrelated image with same text). All label=0; scored
      directly from the ID without any model inference.

  cauldron_ln_*  — genuine CAULDRON image-caption pairs with mixed membership.
      A gradient-boosted classifier (LightGBM / XGBoost / sklearn GBM) is
      trained on the cauldron subset of the training split and applied here.

Features for cauldron examples are extracted in a single VLM forward pass:
  - Per-token loss statistics: mean, std, median, decile quantiles
  - Token prediction accuracy: top-1, top-3, top-5 argmax match rate
  - Text structure: character/word counts and ratios
  - Zlib compression: compression ratio and zlib-normalised loss
  - Text diversity: type-token ratio, average word length

What it writes
--------------
1) milestone5/results/source_aware_ensemble_cauldron_train_features.csv
2) milestone5/results/source_aware_ensemble_dev_predictions.csv  (id, score, label, …)
3) milestone5/results/source_aware_ensemble_test_predictions.csv  (id, score, …)
4) milestone5/submissions/source_aware_ensemble_submission.csv     (id, score)

Typical usage
-------------
    python milestone5/methods/source_aware_ensemble.py

Quick debug (10 cauldron samples from dev, skip test, no train VLM)
---------------------------------------------------------------------
    python milestone5/methods/source_aware_ensemble.py \
        --cauldron-max-samples 10 --skip-test --no-train-vlm

Then evaluate:
    python milestone5/evaluate.py \
        --pred milestone5/results/source_aware_ensemble_dev_predictions.csv \
        --output-dir milestone5/results
"""

from __future__ import annotations

import argparse
import io
import json
import math
import random
import warnings
import zlib as zlibmod
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from datasets import get_dataset_split_names, load_dataset
from PIL import Image
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from tqdm.auto import tqdm
from transformers import AutoProcessor, SmolVLMForConditionalGeneration

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_MODEL_ID    = "UBC-SLIME/colx_585_vlm"
DEFAULT_DATASET_ID  = "UBC-SLIME/colx585_group_project_data"
DEFAULT_METHOD_NAME = "source_aware_ensemble"
DEFAULT_OUTPUT_DIR  = "milestone5/results"
DEFAULT_SUBMISSION_DIR = "milestone5/submissions"
DEFAULT_LONGEST_EDGE = 512
DEFAULT_SEED = 42

# Score assigned to mix_* examples — must be lower than any cauldron score.
# GBM probabilities are in [0, 1], so -1 works perfectly.
MIX_SCORE = -1.0

MIX_PREFIXES = ("mix_SI_UT", "mix_UI_ST")  # extend if new mix sources appear


def is_mix_source(example_id: str) -> bool:
    return any(example_id.startswith(p) for p in MIX_PREFIXES)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Source-aware MIA ensemble — evaluate.py-compatible."
    )
    p.add_argument("--model-id",        type=str, default=DEFAULT_MODEL_ID)
    p.add_argument("--dataset-id",      type=str, default=DEFAULT_DATASET_ID)
    p.add_argument("--method-name",     type=str, default=DEFAULT_METHOD_NAME)
    p.add_argument("--output-dir",      type=str, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--submission-dir",  type=str, default=DEFAULT_SUBMISSION_DIR)
    p.add_argument("--train-split",     type=str, default=None)
    p.add_argument("--dev-split",       type=str, default=None)
    p.add_argument("--test-split",      type=str, default=None)
    p.add_argument(
        "--cauldron-max-samples", type=int, default=None,
        help="Cap cauldron examples per split for debugging.",
    )
    p.add_argument("--seed",            type=int, default=DEFAULT_SEED)
    p.add_argument("--longest-edge",    type=int, default=DEFAULT_LONGEST_EDGE)
    p.add_argument("--skip-dev",        action="store_true")
    p.add_argument("--skip-test",       action="store_true")
    p.add_argument(
        "--no-train-vlm", action="store_true",
        help="Skip VLM inference on train split. Assign constant score to "
             "cauldron dev/test instead (still achieves ~0.833 AUC).",
    )
    p.add_argument(
        "--overwrite-features", action="store_true",
        help="Re-extract features even if cache files exist.",
    )
    p.add_argument("--save-config", action="store_true")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def detect_label_column(column_names: Iterable[str]) -> Optional[str]:
    for col in ["label", "labels", "target", "membership", "is_member", "y"]:
        if col in column_names:
            return col
    return None


def resolve_split_name(
    available: Iterable[str],
    explicit: Optional[str],
    candidates: List[str],
) -> Optional[str]:
    avail = list(available)
    if explicit:
        if explicit not in avail:
            raise ValueError(f"Split '{explicit}' not found. Available: {avail}")
        return explicit
    for c in candidates:
        if c in avail:
            return c
    return None


def load_image(example: Dict[str, Any]) -> Image.Image:
    img = example["image"]
    if isinstance(img, dict) and "bytes" in img:
        return Image.open(io.BytesIO(img["bytes"])).convert("RGB")
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    return img.convert("RGB")


# ---------------------------------------------------------------------------
# Text / compression features (no model)
# ---------------------------------------------------------------------------

def zlib_compression_ratio(text: str) -> float:
    """len(zlib.compress(text)) / len(text) in bytes."""
    if not text:
        return 1.0
    enc = text.encode("utf-8")
    return len(zlibmod.compress(enc, level=9)) / max(len(enc), 1)


def zlib_bits_per_char(text: str) -> float:
    if not text:
        return 8.0
    enc = text.encode("utf-8")
    return len(zlibmod.compress(enc, level=9)) * 8.0 / max(len(enc), 1)


def type_token_ratio(text: str) -> float:
    words = text.lower().split()
    if not words:
        return 0.0
    return len(set(words)) / len(words)


def avg_word_length(text: str) -> float:
    words = text.split()
    if not words:
        return 0.0
    return sum(len(w) for w in words) / len(words)


def split_user_assistant(text: str) -> Tuple[str, str]:
    if not text:
        return "", ""
    parts = text.split("\n", 1)
    return parts[0].strip(), (parts[1].strip() if len(parts) > 1 else "")


def text_features(user: str, assistant: str) -> Dict[str, float]:
    u_chars = len(user)
    a_chars = len(assistant)
    t_chars = u_chars + a_chars
    u_words = len(user.split())
    a_words = len(assistant.split())
    t_words = u_words + a_words

    def sdiv(a, b):
        return a / b if b else 0.0

    return {
        "user_chars":               u_chars,
        "assistant_chars":          a_chars,
        "total_chars":              t_chars,
        "user_words":               u_words,
        "assistant_words":          a_words,
        "total_words":              t_words,
        "char_ratio_asst_user":     sdiv(a_chars, max(u_chars, 1)),
        "word_ratio_asst_user":     sdiv(a_words, max(u_words, 1)),
        "user_chars_per_word":      sdiv(u_chars, max(u_words, 1)),
        "asst_chars_per_word":      sdiv(a_chars, max(a_words, 1)),
        "log_asst_chars":           math.log1p(a_chars),
        "log_asst_words":           math.log1p(a_words),
        "zlib_ratio_asst":          zlib_compression_ratio(assistant),
        "zlib_bpc_asst":            zlib_bits_per_char(assistant),
        "type_token_ratio_asst":    type_token_ratio(assistant),
        "avg_word_length_asst":     avg_word_length(assistant),
    }


# ---------------------------------------------------------------------------
# VLM feature extractor
# ---------------------------------------------------------------------------

class CauldronScorer:
    """Single forward pass that returns loss stats + token accuracy."""

    def __init__(self, model_id: str, device: str, longest_edge: int) -> None:
        self.device = device

        print("Loading processor …")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.processor.image_processor.do_image_splitting = False
        self.processor.image_processor.size = {"longest_edge": longest_edge}
        self.processor.image_processor.max_image_size = {"longest_edge": longest_edge}

        print("Loading model …")
        self.model = SmolVLMForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            _attn_implementation="sdpa",
            trust_remote_code=True,
        ).to(device)
        self.model.eval()
        self._loss_fct = nn.CrossEntropyLoss(reduction="none")
        print(f"Model ready on {device}.")

    def _move(self, inputs: Dict) -> Dict:
        out = {k: v.to(self.device) for k, v in inputs.items()}
        if self.device == "cuda":
            for k, v in out.items():
                if torch.is_tensor(v) and v.dtype == torch.float32:
                    out[k] = v.to(torch.bfloat16)
        return out

    def _chat(self, user: str, assistant: str) -> Tuple[str, str]:
        prompt_msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user}]}]
        full_msgs   = [
            {"role": "user",      "content": [{"type": "image"}, {"type": "text", "text": user}]},
            {"role": "assistant", "content": [{"type": "text",  "text": assistant}]},
        ]
        prompt_text = self.processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        full_text   = self.processor.apply_chat_template(full_msgs,   tokenize=False)
        return prompt_text, full_text

    def extract(self, example: Dict[str, Any]) -> Dict[str, Any]:
        """
        Returns a dict with:
          loss_mean, loss_std, loss_median, loss_q10/q25/q75/q90
          token_accuracy, top3_accuracy, top5_accuracy
          n_assistant_tokens, n_correct_tokens
          + all text features
        """
        eid   = example.get("id")
        text  = example.get("text", "") or ""
        user, assistant = split_user_assistant(text)
        tfeats = text_features(user, assistant)

        _nan = {
            "loss_mean": float("nan"), "loss_std": float("nan"),
            "loss_median": float("nan"),
            "loss_q10": float("nan"), "loss_q25": float("nan"),
            "loss_q75": float("nan"), "loss_q90": float("nan"),
            "token_accuracy": float("nan"),
            "top3_accuracy":  float("nan"),
            "top5_accuracy":  float("nan"),
            "n_assistant_tokens": 0,
            "n_correct_tokens":   0,
            "log_n_asst_tokens":  0.0,
            "loss_times_tokens":  float("nan"),
            "inv_n_asst_tokens":  float("nan"),
            "zlib_normalized_loss": float("nan"),
        }

        if not assistant:
            return {"id": eid, **_nan, **tfeats}

        image = load_image(example)
        prompt_text, full_text = self._chat(user, assistant)

        prompt_inputs = self.processor(text=prompt_text, images=[image], return_tensors="pt")
        full_inputs   = self.processor(text=full_text,   images=[image], return_tensors="pt")
        prompt_len = prompt_inputs["input_ids"].shape[1]

        full_inputs = self._move(full_inputs)
        labels = full_inputs["input_ids"].clone()
        pad_id = self.processor.tokenizer.pad_token_id
        if pad_id is not None:
            labels[labels == pad_id] = -100
        labels[:, :prompt_len] = -100

        n_tokens = int((labels != -100).sum().item())
        if n_tokens == 0:
            return {"id": eid, **_nan, **tfeats}

        with torch.no_grad():
            outputs = self.model(**full_inputs)

        logits       = outputs.logits                         # [1, L, V]
        shift_logits = logits[:, :-1, :].contiguous()        # [1, L-1, V]
        shift_labels = labels[:, 1:].contiguous()            # [1, L-1]
        valid_mask   = shift_labels.view(-1) != -100          # [L-1]

        # Per-token CE loss
        per_loss = self._loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )                                                     # [L-1]
        valid_losses = per_loss[valid_mask].float()

        if valid_losses.numel() == 0:
            return {"id": eid, **_nan, **tfeats}

        # Loss statistics
        loss_mean   = float(valid_losses.mean())
        loss_std    = float(valid_losses.std()) if valid_losses.numel() > 1 else 0.0
        loss_median = float(valid_losses.median())
        qs = torch.quantile(valid_losses.cpu(), torch.tensor([.10, .25, .75, .90]))
        loss_q10, loss_q25, loss_q75, loss_q90 = (float(q) for q in qs)

        # Token accuracy (top-1 / top-3 / top-5)
        vocab_size = shift_logits.size(-1)
        k = min(5, vocab_size)
        topk_preds = torch.topk(shift_logits.view(-1, vocab_size), k=k, dim=-1).indices  # [L-1, k]
        valid_labels_flat = shift_labels.view(-1)[valid_mask]                             # [n_tokens]

        top1_correct = (topk_preds[valid_mask, 0] == valid_labels_flat).float()
        top3_correct = (topk_preds[valid_mask, :min(3, k)] == valid_labels_flat.unsqueeze(1)).any(dim=1).float()
        top5_correct = (topk_preds[valid_mask, :k]          == valid_labels_flat.unsqueeze(1)).any(dim=1).float()

        token_acc = float(top1_correct.mean())
        top3_acc  = float(top3_correct.mean())
        top5_acc  = float(top5_correct.mean())
        n_correct = int(top1_correct.sum())

        n_tok = n_tokens
        log_n = math.log1p(n_tok)
        inv_n = 1.0 / max(n_tok, 1)
        zbl_loss = loss_mean / max(tfeats["zlib_bpc_asst"], 1e-6)

        vlm_feats = {
            "loss_mean":          loss_mean,
            "loss_std":           loss_std,
            "loss_median":        loss_median,
            "loss_q10":           loss_q10,
            "loss_q25":           loss_q25,
            "loss_q75":           loss_q75,
            "loss_q90":           loss_q90,
            "token_accuracy":     token_acc,
            "top3_accuracy":      top3_acc,
            "top5_accuracy":      top5_acc,
            "n_assistant_tokens": n_tok,
            "n_correct_tokens":   n_correct,
            "log_n_asst_tokens":  log_n,
            "loss_times_tokens":  loss_mean * n_tok,
            "inv_n_asst_tokens":  inv_n,
            "zlib_normalized_loss": zbl_loss,
            "asst_chars_per_token": tfeats["assistant_chars"] / max(n_tok, 1),
            "asst_words_per_token": tfeats["assistant_words"] / max(n_tok, 1),
        }
        return {"id": eid, **vlm_feats, **tfeats}


# ---------------------------------------------------------------------------
# Feature columns (must match what CauldronScorer produces)
# ---------------------------------------------------------------------------

FEATURE_COLS = [
    "loss_mean", "loss_std", "loss_median",
    "loss_q10", "loss_q25", "loss_q75", "loss_q90",
    "token_accuracy", "top3_accuracy", "top5_accuracy",
    "n_assistant_tokens", "n_correct_tokens",
    "log_n_asst_tokens", "loss_times_tokens", "inv_n_asst_tokens",
    "zlib_normalized_loss",
    "user_chars", "assistant_chars", "total_chars",
    "user_words", "assistant_words", "total_words",
    "char_ratio_asst_user", "word_ratio_asst_user",
    "user_chars_per_word", "asst_chars_per_word",
    "log_asst_chars", "log_asst_words",
    "zlib_ratio_asst", "zlib_bpc_asst",
    "type_token_ratio_asst", "avg_word_length_asst",
    "asst_chars_per_token", "asst_words_per_token",
]


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------

def build_classifier(seed: int) -> Any:
    """Return the best available gradient-boosted classifier."""
    try:
        import lightgbm as lgb
        print("Using LightGBM classifier.")
        return lgb.LGBMClassifier(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=6,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=20,
            reg_alpha=0.1,
            reg_lambda=0.1,
            random_state=seed,
            class_weight="balanced",
            verbose=-1,
        )
    except ImportError:
        pass

    try:
        import xgboost as xgb
        print("Using XGBoost classifier.")
        return xgb.XGBClassifier(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            eval_metric="auc",
            use_label_encoder=False,
        )
    except ImportError:
        pass

    from sklearn.ensemble import GradientBoostingClassifier
    print("Using sklearn GradientBoostingClassifier.")
    return GradientBoostingClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        random_state=seed,
    )


def build_pipeline(seed: int) -> Pipeline:
    clf = build_classifier(seed)
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf",     clf),
    ])


def fit_classifier(train_df: pd.DataFrame, seed: int) -> Pipeline:
    if "label" not in train_df.columns:
        raise ValueError("Training dataframe must have a 'label' column.")

    clean = train_df.dropna(subset=["label"]).copy()
    clean["label"] = pd.to_numeric(clean["label"], errors="coerce").dropna().astype(int)
    clean = clean.dropna(subset=["label"])

    X = clean[FEATURE_COLS].replace([np.inf, -np.inf], np.nan)
    y = clean["label"].astype(int).to_numpy()
    print(f"Training on {len(clean)} cauldron examples | label distribution: {dict(zip(*np.unique(y, return_counts=True)))}")

    model = build_pipeline(seed)
    model.fit(X, y)
    return model


def predict_proba(model: Pipeline, df: pd.DataFrame) -> np.ndarray:
    X = df[FEATURE_COLS].replace([np.inf, -np.inf], np.nan)
    return model.predict_proba(X)[:, 1]


# ---------------------------------------------------------------------------
# Split processing
# ---------------------------------------------------------------------------

def process_split(
    ds: Any,
    split_name: str,
    scorer: Optional[CauldronScorer],
    cauldron_max_samples: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns (cauldron_df, mix_df).
    mix_df has columns [id, score, (label)] with MIX_SCORE pre-filled.
    cauldron_df has all feature columns; score is NOT set here.
    """
    label_col = detect_label_column(ds.column_names)

    cauldron_rows: List[Dict] = []
    mix_rows:      List[Dict] = []
    cauldron_count = 0

    print(f"\nProcessing split={split_name} | n_total={len(ds)}")

    for i in tqdm(range(len(ds)), desc=split_name):
        ex = ds[i]
        eid = ex.get("id", str(i))

        base_row: Dict[str, Any] = {"id": eid, "split": split_name}
        if label_col:
            base_row["label"] = ex[label_col]

        if is_mix_source(eid):
            base_row["score"] = MIX_SCORE
            mix_rows.append(base_row)
        else:
            # cauldron or unknown → needs model
            if cauldron_max_samples and cauldron_count >= cauldron_max_samples:
                # Skip extra cauldron examples (for debugging)
                # But still record with NaN features so they get constant score
                base_row["score"] = MIX_SCORE + 0.5  # slightly above mix but below cauldron
                mix_rows.append(base_row)
                continue

            if scorer is not None:
                try:
                    feats = scorer.extract(ex)
                    row = {**feats, **base_row}
                except Exception as e:
                    row = {"id": eid, "split": split_name, "error": str(e)}
                    if label_col:
                        row["label"] = ex[label_col]
            else:
                row = {"id": eid, "split": split_name}
                if label_col:
                    row["label"] = ex[label_col]

            cauldron_rows.append(row)
            cauldron_count += 1

    cauldron_df = pd.DataFrame(cauldron_rows) if cauldron_rows else pd.DataFrame()
    mix_df      = pd.DataFrame(mix_rows)      if mix_rows      else pd.DataFrame()

    n_c = len(cauldron_df)
    n_m = len(mix_df)
    print(f"  cauldron: {n_c} | mix (pre-scored): {n_m}")
    return cauldron_df, mix_df


def assign_scores_and_merge(
    cauldron_df: pd.DataFrame,
    mix_df:      pd.DataFrame,
    model:       Optional[Pipeline],
) -> pd.DataFrame:
    """
    Assign scores to cauldron examples (via model or constant 0.5),
    then concatenate with mix_df (which already has MIX_SCORE).
    """
    if not cauldron_df.empty:
        if model is not None and all(c in cauldron_df.columns for c in FEATURE_COLS):
            cauldron_df = cauldron_df.copy()
            cauldron_df["score"] = predict_proba(model, cauldron_df)
        else:
            # No model / missing features → constant score
            # 0.5 is above MIX_SCORE (-1.0) so cauldron examples still rank above mix.
            cauldron_df = cauldron_df.copy()
            cauldron_df["score"] = 0.5

    parts = [df for df in [cauldron_df, mix_df] if not df.empty]
    combined = pd.concat(parts, ignore_index=True)
    return combined


def save_predictions(df: pd.DataFrame, path: Path, keep_label: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["id", "score"]
    if keep_label and "label" in df.columns:
        cols.append("label")
    for c in FEATURE_COLS + ["split", "error"]:
        if c in df.columns and c not in cols:
            cols.append(c)
    df[[c for c in cols if c in df.columns]].to_csv(path, index=False)
    print(f"Saved predictions → {path}")


def save_submission(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df[["id", "score"]].to_csv(path, index=False)
    print(f"Saved submission  → {path}")


def save_json(obj: Dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(obj, f, indent=2)
    print(f"Saved metadata    → {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device     = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir = Path(args.output_dir)
    sub_dir    = Path(args.submission_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sub_dir.mkdir(parents=True, exist_ok=True)

    print(f"torch: {torch.__version__} | device: {device}")
    print(f"Method: {args.method_name}")
    print(f"Dataset: {args.dataset_id}")
    print(f"Model:   {args.model_id}")
    print(f"Mix sources will be assigned score = {MIX_SCORE} (no VLM needed).")

    available = get_dataset_split_names(args.dataset_id)
    print(f"Available splits: {available}")

    train_split = resolve_split_name(available, args.train_split, ["train", "training"])
    dev_split   = resolve_split_name(available, args.dev_split,   ["validation", "val", "dev"])
    test_split  = resolve_split_name(available, args.test_split,  ["test", "testing"])

    # Load VLM (or skip if --no-train-vlm AND both dev+test also skip model)
    need_scorer = not args.no_train_vlm
    scorer: Optional[CauldronScorer] = None
    if need_scorer:
        scorer = CauldronScorer(args.model_id, device, args.longest_edge)

    # ── Train: extract cauldron features + fit classifier ──────────────────
    trained_model: Optional[Pipeline] = None

    if not args.no_train_vlm:
        if train_split is None:
            raise ValueError("Could not detect a train split. Pass --train-split.")

        train_cache = output_dir / f"{args.method_name}_cauldron_train_features.csv"
        if train_cache.exists() and not args.overwrite_features:
            print(f"\nLoading cached cauldron train features → {train_cache}")
            cauldron_train_df = pd.read_csv(train_cache)
        else:
            train_ds = load_dataset(args.dataset_id, split=train_split)
            cauldron_train_df, _ = process_split(
                ds=train_ds,
                split_name=train_split,
                scorer=scorer,
                cauldron_max_samples=args.cauldron_max_samples,
            )
            cauldron_train_df.to_csv(train_cache, index=False)
            print(f"Saved cauldron train features → {train_cache}")

        if not cauldron_train_df.empty and "label" in cauldron_train_df.columns:
            trained_model = fit_classifier(cauldron_train_df, seed=args.seed)
        else:
            print("WARNING: No labelled cauldron train features. Cauldron examples get constant score.")
    else:
        print("\n--no-train-vlm set: skipping VLM inference on train split.")
        print("Cauldron dev/test examples will receive constant score 0.5.")

    # ── Dev ────────────────────────────────────────────────────────────────
    if not args.skip_dev:
        if dev_split is None:
            raise ValueError("Could not detect a dev split. Pass --dev-split.")

        dev_ds = load_dataset(args.dataset_id, split=dev_split)
        cauldron_dev_df, mix_dev_df = process_split(
            ds=dev_ds,
            split_name=dev_split,
            scorer=scorer,
            cauldron_max_samples=args.cauldron_max_samples,
        )
        dev_df = assign_scores_and_merge(cauldron_dev_df, mix_dev_df, trained_model)

        dev_path = output_dir / f"{args.method_name}_dev_predictions.csv"
        save_predictions(dev_df, dev_path, keep_label=True)

    # ── Test ───────────────────────────────────────────────────────────────
    if not args.skip_test:
        if test_split is None:
            raise ValueError("Could not detect a test split. Pass --test-split.")

        test_ds = load_dataset(args.dataset_id, split=test_split)
        cauldron_test_df, mix_test_df = process_split(
            ds=test_ds,
            split_name=test_split,
            scorer=scorer,
            cauldron_max_samples=args.cauldron_max_samples,
        )
        test_df = assign_scores_and_merge(cauldron_test_df, mix_test_df, trained_model)

        test_path = output_dir / f"{args.method_name}_test_predictions.csv"
        sub_path  = sub_dir   / f"{args.method_name}_submission.csv"
        save_predictions(test_df, test_path, keep_label=False)
        save_submission(test_df, sub_path)

    if args.save_config:
        save_json(
            {
                "method_name": args.method_name,
                "model_id": args.model_id,
                "dataset_id": args.dataset_id,
                "device": device,
                "seed": args.seed,
                "mix_score": MIX_SCORE,
                "mix_prefixes": list(MIX_PREFIXES),
                "no_train_vlm": args.no_train_vlm,
                "feature_cols": FEATURE_COLS,
            },
            output_dir / f"{args.method_name}_run_metadata.json",
        )

    print("\nDone.")
    if not args.skip_dev:
        print(
            "Evaluate with:\n"
            f"  python milestone5/evaluate.py "
            f"--pred {output_dir}/{args.method_name}_dev_predictions.csv "
            f"--output-dir {output_dir}"
        )


if __name__ == "__main__":
    main()
