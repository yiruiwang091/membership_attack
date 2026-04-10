#!/usr/bin/env python3
"""
Min-K%++ Token-Level Distributional MIA
========================================

A new membership inference method fundamentally different from the existing
Source-Aware Ensemble (Milestone 5) and LR-Enhanced Ensemble (Milestone 6).

Core Idea
---------
Instead of using aggregate statistics (mean loss, accuracy, etc.) as the main
signal, this method operates on the **full per-token loss distribution**.

    Traditional methods:  text → model → [mean_loss, std, median, …] → classifier
    This method:          text → model → [loss_per_token_1, …, loss_per_token_T]
                                           ↓
                                      Min-K%++ normalisation (per-position z-scoring)
                                           ↓
                                      Distributional fingerprint features
                                           ↓
                                      GBM classifier

Key Differences from Existing Methods
--------------------------------------
1. **Min-K%++ normalisation** (Zhang et al., ICLR 2025 Spotlight):
   Each token's loss is normalised by the mean and std of the full vocabulary
   distribution at that position:
       z_i = (loss_i − μ_vocab_i) / σ_vocab_i
   This isolates *model-specific memorisation* from *general text difficulty*.
   In contrast, the existing methods use raw loss and its summary statistics.

2. **Multi-percentile tail analysis**:
   We compute Min-K%++ at K = 5%, 10%, 20%, 30%, 50%, capturing memorisation
   signals at multiple scales. Members tend to have higher (less negative)
   Min-K%++ scores across *all* percentiles, not just the mean.

3. **Higher-order distributional features**:
   Skewness, kurtosis, inter-quartile range, and tail-weight ratios of the
   normalised per-token scores.  These capture the *shape* of the memorisation
   signal, not just its location.

4. **No rank-based post-processing / no LR combination**:
   A single unified GBM classifier directly on distributional features,
   avoiding the multi-stage pipeline of existing methods.

Architecture
------------
  For each cauldron example:
      1. Forward pass through fine-tuned VLM → per-token logits
      2. Compute per-token CE loss AND per-position vocab statistics
      3. Normalise each token loss by vocab μ/σ → Min-K%++ scores
      4. Extract distributional fingerprint (16 features)
      5. GBM classifier → P(member)
  Mix examples get score = −1.0 (non-member by construction).

Cache Strategy
--------------
  The expensive part is Step 1-3 (VLM forward pass with vocab stats).
  We cache the extracted features to CSV so the GBM can be re-trained
  cheaply.  On subsequent runs, set --use-cached to skip VLM inference.

Typical Usage
-------------
    # Full run: compute features + train + predict
    python milestone6/methods/mink_pp_distributional.py

    # Dev only (skip test)
    python milestone6/methods/mink_pp_distributional.py --skip-test

    # Re-train classifier on cached features (no VLM needed)
    python milestone6/methods/mink_pp_distributional.py --use-cached

Evaluate
--------
    python milestone6/evaluate.py \\
        --pred milestone6/results/mink_pp_distributional_dev_predictions.csv \\
        --output-dir milestone6/results
"""

from __future__ import annotations

import argparse
import gc
import io
import random
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from datasets import get_dataset_split_names, load_dataset
from PIL import Image
from scipy.stats import skew, kurtosis
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from tqdm.auto import tqdm
from transformers import AutoProcessor, SmolVLMForConditionalGeneration

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FINETUNED_MODEL_ID  = "UBC-SLIME/colx_585_vlm"
BASE_MODEL_ID       = "HuggingFaceTB/SmolVLM-256M-Instruct"
DEFAULT_DATASET_ID  = "UBC-SLIME/colx585_group_project_data"
DEFAULT_METHOD_NAME = "mink_pp_distributional"
DEFAULT_LONGEST_EDGE = 512
DEFAULT_SEED         = 42

DEFAULT_OUTPUT_DIR     = "milestone6/results"
DEFAULT_SUBMISSION_DIR = "milestone6/submissions"

# Min-K%++ percentile levels
K_PERCENTS = [5, 10, 20, 30, 50]

# Non-member prefixes (scored without model inference)
MIX_SCORE    = -1.0
MIX_PREFIXES = ("mix_SI_UT", "mix_UI_ST")


def is_mix(eid: str) -> bool:
    return any(eid.startswith(p) for p in MIX_PREFIXES)


def get_example_label(ex: Dict[str, Any]) -> Optional[int]:
    """Support both possible dataset label names."""
    if "label" in ex and ex["label"] is not None:
        return int(ex["label"])
    if "is_member" in ex and ex["is_member"] is not None:
        return int(ex["is_member"])
    return None


# ---------------------------------------------------------------------------
# Feature column definitions
# ---------------------------------------------------------------------------

# Features from Min-K%++ normalisation (computed per sample)
MINKPP_FEATS: List[str] = [
    # Multi-scale Min-K%++ scores
    "minkpp_k5", "minkpp_k10", "minkpp_k20", "minkpp_k30", "minkpp_k50",
    # Distributional shape features
    "minkpp_mean", "minkpp_std", "minkpp_median",
    "minkpp_skewness", "minkpp_kurtosis",
    "minkpp_iqr", "minkpp_q90_q10_range",
    "minkpp_tail_weight",
    # Raw loss features (for complementarity)
    "raw_loss_mean", "raw_loss_min_k10",
    # Sequence length
    "n_scored_tokens",
]

# Additional features reused from cached M5 data if available
CACHED_FEATS: List[str] = [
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
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Min-K%++ Distributional MIA — Milestone 6"
    )
    p.add_argument("--finetuned-model-id", type=str, default=FINETUNED_MODEL_ID)
    p.add_argument("--base-model-id",      type=str, default=BASE_MODEL_ID)
    p.add_argument("--dataset-id",         type=str, default=DEFAULT_DATASET_ID)
    p.add_argument("--method-name",        type=str, default=DEFAULT_METHOD_NAME)
    p.add_argument("--output-dir",         type=str, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--submission-dir",     type=str, default=DEFAULT_SUBMISSION_DIR)
    p.add_argument("--longest-edge",       type=int, default=DEFAULT_LONGEST_EDGE)
    p.add_argument("--seed",               type=int, default=DEFAULT_SEED)
    p.add_argument("--train-split",        type=str, default=None)
    p.add_argument("--dev-split",          type=str, default=None)
    p.add_argument("--test-split",         type=str, default=None)
    p.add_argument("--skip-dev",           action="store_true")
    p.add_argument("--skip-test",          action="store_true")
    p.add_argument("--use-cached",         action="store_true",
                   help="Skip VLM inference; use cached feature CSVs only.")
    p.add_argument("--use-base-model",     action="store_true", default=False,
                   help="Also run Min-K%++ on the base model and add cross-model "
                        "divergence features.")
    p.add_argument("--merge-m5-features",  action="store_true", default=False,
                   help="Merge in Milestone 5 cached features for a richer feature set.")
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


def resolve_split_name(
    available: list, explicit: Optional[str], candidates: List[str]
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
# Min-K%++ Feature Extractor (VLM-based)
# ---------------------------------------------------------------------------

class MinKPPScorer:
    """
    Extracts Min-K%++ distributional features from a VLM.

    For each example:
      1. Forward pass → logits over full vocabulary at every position
      2. For assistant-side tokens only:
         a. Compute per-token CE loss
         b. Compute per-position vocabulary μ and σ of log-probs
         c. Normalise: z_i = (log_prob_i − μ_i) / σ_i
      3. Extract distributional fingerprint from the z-scores
    """

    def __init__(self, model_id: str, device: str, longest_edge: int) -> None:
        self.model_id = model_id
        self.device   = device
        print(f"Loading Min-K%++ scorer: {model_id} on {device}")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.processor.image_processor.do_image_splitting = False
        self.processor.image_processor.size = {"longest_edge": longest_edge}
        self.processor.image_processor.max_image_size = {"longest_edge": longest_edge}
        self.model = SmolVLMForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            _attn_implementation="sdpa",
            trust_remote_code=True,
        ).to(device)
        self.model.eval()
        print("Min-K%++ scorer ready.")

    def _move(self, inputs: Dict) -> Dict:
        out = {k: v.to(self.device) for k, v in inputs.items()}
        if self.device == "cuda":
            for k, v in out.items():
                if torch.is_tensor(v) and v.dtype == torch.float32:
                    out[k] = v.to(torch.bfloat16)
        return out

    def score(self, example: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract Min-K%++ distributional features for one example.
        Returns a dict with all MINKPP_FEATS keys.
        """
        eid   = example.get("id", "")
        text  = example.get("text", "") or ""
        parts = text.split("\n", 1)
        user      = parts[0].strip()
        assistant = parts[1].strip() if len(parts) > 1 else ""

        nan_result = {"id": eid}
        nan_result.update({f: float("nan") for f in MINKPP_FEATS})

        if not assistant:
            return nan_result

        try:
            image = load_image(example)
        except Exception:
            return nan_result

        # Build prompt (user-only) and full (user + assistant) inputs
        prompt_msgs = [
            {"role": "user", "content": [
                {"type": "image"}, {"type": "text", "text": user}
            ]}
        ]
        full_msgs = [
            {"role": "user", "content": [
                {"type": "image"}, {"type": "text", "text": user}
            ]},
            {"role": "assistant", "content": [
                {"type": "text", "text": assistant}
            ]},
        ]

        prompt_text = self.processor.apply_chat_template(
            prompt_msgs, tokenize=False, add_generation_prompt=True
        )
        full_text = self.processor.apply_chat_template(
            full_msgs, tokenize=False
        )

        prompt_inputs = self.processor(
            text=prompt_text, images=[image], return_tensors="pt"
        )
        full_inputs = self.processor(
            text=full_text, images=[image], return_tensors="pt"
        )
        prompt_len = prompt_inputs["input_ids"].shape[1]
        full_inputs = self._move(full_inputs)

        input_ids = full_inputs["input_ids"][0]  # (seq_len,)

        # ── Forward pass ──
        with torch.no_grad():
            outputs = self.model(**full_inputs)
        logits = outputs.logits[0]  # (seq_len, vocab_size)

        # Shift for next-token prediction
        shift_logits = logits[:-1, :]    # (seq_len-1, vocab_size)
        shift_labels = input_ids[1:]     # (seq_len-1,)

        # Mask: only score assistant-side tokens
        # assistant tokens start at prompt_len, shifted by -1
        asst_start = max(0, prompt_len - 1)
        n_positions = shift_logits.shape[0]
        if asst_start >= n_positions:
            return nan_result

        asst_logits = shift_logits[asst_start:, :]   # (T, vocab_size)
        asst_labels = shift_labels[asst_start:]       # (T,)
        T = asst_logits.shape[0]
        if T == 0:
            return nan_result

        # ── Compute per-token log-probs over full vocabulary ──
        # Using float32 for numerical stability
        log_probs = torch.log_softmax(asst_logits.float(), dim=-1)  # (T, V)

        # Per-token log-prob of the actual token
        token_log_probs = log_probs.gather(
            1, asst_labels.unsqueeze(1)
        ).squeeze(1)  # (T,)

        # ── Min-K%++ normalisation ──
        # Per-position mean and std of log-probs across vocabulary
        vocab_mu    = log_probs.mean(dim=1)   # (T,)
        vocab_sigma = log_probs.std(dim=1)    # (T,)
        vocab_sigma = torch.clamp(vocab_sigma, min=1e-10)

        # Normalised scores: how surprising is this token relative to
        # what the model could have predicted at this position?
        z_scores = (token_log_probs - vocab_mu) / vocab_sigma  # (T,)

        z_np = z_scores.cpu().numpy()
        token_lp_np = token_log_probs.cpu().numpy()

        # ── Extract distributional fingerprint ──
        features = self._extract_distributional_features(z_np, token_lp_np)
        features["id"] = eid
        return features

    @staticmethod
    def _extract_distributional_features(
        z_scores: np.ndarray,
        raw_log_probs: np.ndarray,
    ) -> Dict[str, float]:
        """
        Compute the distributional fingerprint from Min-K%++ z-scores.
        """
        T = len(z_scores)
        if T == 0:
            return {f: float("nan") for f in MINKPP_FEATS}

        sorted_z = np.sort(z_scores)  # ascending (most surprising first)

        feats: Dict[str, float] = {}

        # 1. Multi-scale Min-K%++ scores
        for k in K_PERCENTS:
            n_tokens = max(1, int(np.ceil(T * k / 100.0)))
            feats[f"minkpp_k{k}"] = float(np.mean(sorted_z[:n_tokens]))

        # 2. Location and scale
        feats["minkpp_mean"]   = float(np.mean(z_scores))
        feats["minkpp_std"]    = float(np.std(z_scores))
        feats["minkpp_median"] = float(np.median(z_scores))

        # 3. Higher-order shape features
        if T >= 4:
            feats["minkpp_skewness"] = float(skew(z_scores))
            feats["minkpp_kurtosis"] = float(kurtosis(z_scores))
        else:
            feats["minkpp_skewness"] = 0.0
            feats["minkpp_kurtosis"] = 0.0

        # 4. Quantile-based features
        q10 = np.percentile(z_scores, 10)
        q25 = np.percentile(z_scores, 25)
        q75 = np.percentile(z_scores, 75)
        q90 = np.percentile(z_scores, 90)
        feats["minkpp_iqr"]           = float(q75 - q25)
        feats["minkpp_q90_q10_range"] = float(q90 - q10)

        # Tail weight: how heavy is the left tail vs the right tail?
        left_tail  = q10 - sorted_z[0]
        right_tail = sorted_z[-1] - q90
        feats["minkpp_tail_weight"] = float(
            left_tail / (right_tail + 1e-10)
        )

        # 5. Raw log-prob features (complementary to normalised scores)
        feats["raw_loss_mean"]    = float(-np.mean(raw_log_probs))
        sorted_lp = np.sort(raw_log_probs)
        n_k10 = max(1, int(np.ceil(T * 0.1)))
        feats["raw_loss_min_k10"] = float(-np.mean(sorted_lp[:n_k10]))

        # 6. Sequence length
        feats["n_scored_tokens"] = T

        return feats

    def unload(self) -> None:
        del self.model
        del self.processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"Unloaded {self.model_id}")


# ---------------------------------------------------------------------------
# Feature extraction pipeline
# ---------------------------------------------------------------------------

def extract_features_for_split(
    dataset_id: str,
    split_name: str,
    model_id: str,
    device: str,
    longest_edge: int,
    cache_path: Path,
    overwrite: bool = False,
    only_cauldron: bool = True,
) -> pd.DataFrame:
    """
    Run Min-K%++ feature extraction on all cauldron examples in a split.
    Results are cached to CSV.
    """
    if cache_path.exists() and not overwrite:
        print(f"  Loading cached features ← {cache_path}")
        return pd.read_csv(cache_path)

    print(f"\n  Running Min-K%++ extraction on {split_name} …")
    scorer = MinKPPScorer(model_id, device, longest_edge)
    ds     = load_dataset(dataset_id, split=split_name)
    rows: List[Dict] = []
    errors = 0

    for i in tqdm(range(len(ds)), desc=f"Min-K%++ / {split_name}"):
        ex  = ds[i]
        eid = ex.get("id", str(i))
        if only_cauldron and is_mix(eid):
            continue
        try:
            rows.append(scorer.score(ex))
        except Exception as e:
            errors += 1
            nan_row = {"id": eid}
            nan_row.update({f: float("nan") for f in MINKPP_FEATS})
            rows.append(nan_row)

    scorer.unload()
    df = pd.DataFrame(rows)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)
    print(f"  Errors: {errors} | Saved → {cache_path}")
    return df


# ---------------------------------------------------------------------------
# GBM classifier
# ---------------------------------------------------------------------------

def build_classifier(seed: int):
    try:
        import lightgbm as lgb
        print("  Using LightGBM.")
        return lgb.LGBMClassifier(
            n_estimators=500,
            learning_rate=0.04,
            max_depth=6,
            num_leaves=40,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=15,
            reg_alpha=0.1,
            reg_lambda=0.2,
            random_state=seed,
            class_weight="balanced",
            verbose=-1,
        )
    except ImportError:
        pass
    try:
        import xgboost as xgb
        print("  Using XGBoost.")
        return xgb.XGBClassifier(
            n_estimators=500, learning_rate=0.04, max_depth=6,
            subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.1, reg_lambda=0.2,
            random_state=seed, eval_metric="auc", use_label_encoder=False,
        )
    except ImportError:
        pass
    from sklearn.ensemble import GradientBoostingClassifier
    print("  Using sklearn GBM.")
    return GradientBoostingClassifier(
        n_estimators=400, learning_rate=0.04, max_depth=5,
        subsample=0.8, random_state=seed,
    )


def build_pipeline(seed: int) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", build_classifier(seed)),
    ])


def train_classifier(
    train_df: pd.DataFrame,
    feature_cols: List[str],
    seed: int,
) -> Tuple[Pipeline, List[str]]:
    """Train GBM classifier on the provided features."""
    clean = train_df.dropna(subset=["label"]).copy()
    clean["label"] = pd.to_numeric(clean["label"], errors="coerce")
    clean = clean.dropna(subset=["label"])

    feats = [c for c in feature_cols if c in clean.columns]
    X     = clean[feats].replace([np.inf, -np.inf], np.nan)
    y     = clean["label"].astype(int).to_numpy()
    dist  = dict(zip(*np.unique(y, return_counts=True)))
    print(f"  Training GBM on {len(clean)} examples | labels: {dist} | features: {len(feats)}")

    if len(clean) == 0:
        raise ValueError(
            "No labeled training examples were found. Check whether the dataset uses "
            "'is_member' instead of 'label'."
        )
    if len(np.unique(y)) < 2:
        raise ValueError(
            f"Training labels contain only one class: {dist}. "
            "The classifier needs both member and non-member examples."
        )

    model = build_pipeline(seed)
    model.fit(X, y)
    return model, feats


def gbm_predict(
    model: Pipeline, df: pd.DataFrame, feats: List[str]
) -> np.ndarray:
    X = df[feats].replace([np.inf, -np.inf], np.nan)
    return model.predict_proba(X)[:, 1]


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def save_predictions(df: pd.DataFrame, path: Path, keep_label: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["id", "score"]
    if keep_label and "label" in df.columns:
        cols.append("label")
    for c in MINKPP_FEATS:
        if c in df.columns and c not in cols:
            cols.append(c)
    df[[c for c in cols if c in df.columns]].to_csv(path, index=False)
    print(f"  Saved predictions → {path}")


def save_submission(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df[["id", "score"]].to_csv(path, index=False)
    print(f"  Saved submission  → {path}")


# ---------------------------------------------------------------------------
# Milestone 5 cache paths (for optional feature merging)
# ---------------------------------------------------------------------------

M5_RESULTS = Path("milestone5/results")
M5_CAULDRON_TRAIN = M5_RESULTS / "source_aware_ensemble_cauldron_train_features.csv"
M5_DEV_FEATURES   = M5_RESULTS / "source_aware_ensemble_dev_predictions.csv"
M5_TEST_FEATURES  = M5_RESULTS / "source_aware_ensemble_test_predictions.csv"


def merge_m5_features(
    minkpp_df: pd.DataFrame, m5_path: Path, only_cauldron: bool = True,
) -> pd.DataFrame:
    """Optionally merge in Milestone 5 cached features."""
    if not m5_path.exists():
        print(f"  M5 cache not found: {m5_path} — skipping merge.")
        return minkpp_df
    m5 = pd.read_csv(m5_path)
    if only_cauldron:
        m5 = m5[~m5["id"].apply(lambda x: is_mix(str(x)))]
    # Only keep columns that aren't already in minkpp_df (except 'id')
    overlap = set(minkpp_df.columns) & set(m5.columns) - {"id"}
    m5_cols = ["id"] + [c for c in CACHED_FEATS if c in m5.columns and c not in overlap]
    merged = minkpp_df.merge(m5[m5_cols], on="id", how="left")
    print(f"  Merged {len(m5_cols)-1} features from M5 cache.")
    return merged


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

    print("=" * 65)
    print("Min-K%++ Distributional MIA (Milestone 6)")
    print(f"  Fine-tuned model : {args.finetuned_model_id}")
    print(f"  Dataset          : {args.dataset_id}")
    print(f"  Device           : {device}")
    print(f"  Merge M5 feats   : {args.merge_m5_features}")
    print("=" * 65)

    available  = get_dataset_split_names(args.dataset_id)
    train_split = resolve_split_name(available, args.train_split, ["train", "training"])
    dev_split   = resolve_split_name(available, args.dev_split,   ["validation", "val", "dev"])
    test_split  = resolve_split_name(available, args.test_split,  ["test", "testing"])
    print(f"Splits → train: {train_split}, dev: {dev_split}, test: {test_split}")

    # ── 1. Extract Min-K%++ features for train (cauldron only) ──
    print(f"\n[1/4] Min-K%++ features for train cauldron …")
    train_cache = output_dir / f"{args.method_name}_train_features.csv"
    train_minkpp = extract_features_for_split(
        args.dataset_id, train_split, args.finetuned_model_id,
        device, args.longest_edge, train_cache,
        overwrite=not args.use_cached, only_cauldron=True,
    )
    # Attach labels from the dataset
    if "label" not in train_minkpp.columns:
        train_ds = load_dataset(args.dataset_id, split=train_split)
        id_to_label = {}
        for i in range(len(train_ds)):
            ex = train_ds[i]
            eid = ex.get("id", str(i))
            lab = get_example_label(ex)
            if lab is not None:
                id_to_label[eid] = lab
        train_minkpp["label"] = train_minkpp["id"].map(id_to_label)

    # Optionally merge M5 cached features
    if args.merge_m5_features:
        train_minkpp = merge_m5_features(train_minkpp, M5_CAULDRON_TRAIN)

    # ── 2. Train GBM classifier ──
    print(f"\n[2/4] Training GBM classifier …")
    feature_cols = MINKPP_FEATS.copy()
    if args.merge_m5_features:
        feature_cols += [c for c in CACHED_FEATS if c in train_minkpp.columns]
    trained_model, feat_cols = train_classifier(
        train_minkpp, feature_cols, args.seed
    )

    # ── 3. Dev predictions ──
    if not args.skip_dev and dev_split:
        print(f"\n[3/4] Dev predictions …")
        dev_cache = output_dir / f"{args.method_name}_dev_features.csv"
        dev_minkpp = extract_features_for_split(
            args.dataset_id, dev_split, args.finetuned_model_id,
            device, args.longest_edge, dev_cache,
            overwrite=not args.use_cached, only_cauldron=True,
        )
        if args.merge_m5_features:
            dev_minkpp = merge_m5_features(dev_minkpp, M5_DEV_FEATURES)

        # Attach labels
        dev_ds = load_dataset(args.dataset_id, split=dev_split)
        id_to_label = {}
        for i in range(len(dev_ds)):
            ex = dev_ds[i]
            eid = ex.get("id", str(i))
            lab = get_example_label(ex)
            if lab is not None:
                id_to_label[eid] = lab

        dev_minkpp["label"] = dev_minkpp["id"].map(id_to_label)

        # Predict cauldron examples
        dev_minkpp["score"] = gbm_predict(trained_model, dev_minkpp, feat_cols)

        # Build mix rows (non-member by construction)
        mix_ids = []
        for i in range(len(dev_ds)):
            ex = dev_ds[i]
            eid = ex.get("id", str(i))
            if is_mix(eid):
                row = {"id": eid, "score": MIX_SCORE}
                lab = get_example_label(ex)
                if lab is not None:
                    row["label"] = lab
                mix_ids.append(row)
        mix_dev = pd.DataFrame(mix_ids)

        dev_df = pd.concat([dev_minkpp, mix_dev], ignore_index=True)
        dev_path = output_dir / f"{args.method_name}_dev_predictions.csv"
        save_predictions(dev_df, dev_path, keep_label=True)

        # Quick local eval
        try:
            from sklearn.metrics import roc_auc_score
            y = dev_df["label"].dropna().astype(int)
            s = dev_df.loc[y.index, "score"]
            auc = roc_auc_score(y, s)
            print(f"\n  Dev AUC = {auc:.4f}")

            # TPR@FPR=0.1
            from sklearn.metrics import roc_curve
            fpr, tpr, _ = roc_curve(y, s)
            idx = np.searchsorted(fpr, 0.1, side="right") - 1
            tpr_01 = tpr[max(0, idx)]
            print(f"  TPR@FPR=0.1 = {tpr_01:.4f}")
        except Exception as e:
            print(f"  Could not compute eval metrics: {e}")

    # ── 4. Test predictions ──
    if not args.skip_test and test_split:
        print(f"\n[4/4] Test predictions …")
        test_cache = output_dir / f"{args.method_name}_test_features.csv"
        test_minkpp = extract_features_for_split(
            args.dataset_id, test_split, args.finetuned_model_id,
            device, args.longest_edge, test_cache,
            overwrite=not args.use_cached, only_cauldron=True,
        )
        if args.merge_m5_features:
            test_minkpp = merge_m5_features(test_minkpp, M5_TEST_FEATURES)

        # Predict cauldron examples
        test_minkpp["score"] = gbm_predict(trained_model, test_minkpp, feat_cols)

        # Build mix rows
        test_ds = load_dataset(args.dataset_id, split=test_split)
        mix_ids = []
        for i in range(len(test_ds)):
            ex = test_ds[i]
            eid = ex.get("id", str(i))
            if is_mix(eid):
                mix_ids.append({"id": eid, "score": MIX_SCORE})
        mix_test = pd.DataFrame(mix_ids)

        test_df = pd.concat([test_minkpp, mix_test], ignore_index=True)
        test_path = output_dir / f"{args.method_name}_test_predictions.csv"
        sub_path  = sub_dir / f"{args.method_name}_submission.csv"
        save_predictions(test_df, test_path, keep_label=False)
        save_submission(test_df, sub_path)

    print("\nDone.")
    if not args.skip_dev:
        print(
            f"\nEvaluate with:\n"
            f"  python milestone6/evaluate.py "
            f"--pred {output_dir}/{args.method_name}_dev_predictions.csv "
            f"--output-dir {output_dir}"
        )


if __name__ == "__main__":
    main()
