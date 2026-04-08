#!/usr/bin/env python3
"""
LR-Enhanced Source-Aware Ensemble

This method builds on the Source-Aware Ensemble (best method in Milestone 5) 
with two key improvements:

1.  Likelihood-Ratio (LR) features added to the GBM classifier.
    The LR score — finetuned_loss − base_loss — and derived statistics are
    included as new classifier inputs, adding reference-model normalisation that
    the original ensemble lacked.

2.  Rank-based score combination (GBM ∥ LR).
    The GBM probability and the raw LR score are independently computed over
    the cauldron subset and combined via a rank-averaging step.  Because the
    two signals are only weakly correlated (r ≈ 0.15 on dev), their union
    reduces variance and improves AUC beyond what either signal alone achieves.

Dataset structure
-----------------
  mix_SI_UT_* / mix_UI_ST_*  → non-member by construction → fixed score −1.0
  cauldron_ln_*               → LR-augmented GBM + rank combination

New LR features added to the GBM
----------------------------------
  base_loss        : mean per-token CE loss from SmolVLM-256M-Instruct
  lr_score         : loss_mean − base_loss   (larger → more likely member)
  lr_norm          : z-score of lr_score within the cauldron subset
  loss_ratio       : loss_mean / (base_loss + ε)
  base_loss_rank   : percentile rank of base_loss in [0, 1]

Post-processing (rank combination)
------------------------------------
  For each cauldron example:
      gbm_rank = percentile rank of GBM P(member) within cauldron subset
      lr_rank  = percentile rank of lr_score within cauldron subset
      final    = (1 − α) · gbm_rank + α · lr_rank    (default α = 0.5)
  Mix examples keep score = −1.0, which is always below any cauldron score.

Cache reuse (minimises new VLM inference)
------------------------------------------
  Fine-tuned features (train cauldron, 3 000 examples):
      milestone5/results/source_aware_ensemble_cauldron_train_features.csv
  Fine-tuned features (dev / test, all examples):
      milestone5/results/source_aware_ensemble_{dev,test}_predictions.csv
  Base model losses (dev, 1 200 examples):
      milestone5/results/likelihood_ratio_HuggingFaceTB_SmolVLM-256M-Instruct_dev_losses.csv
  Base model losses (test, 6 000 examples):
      milestone5/results/likelihood_ratio_HuggingFaceTB_SmolVLM-256M-Instruct_test_losses.csv
  [NEW — only new computation needed]
  Base model losses (train cauldron, 3 000 examples):
      milestone6/results/lr_enhanced_cauldron_train_base_losses.csv

Typical usage
-------------
    # Full run (runs base model on train cauldron once; reuses caches thereafter)
    python milestone6/methods/lr_enhanced_ensemble.py

    # Skip test split (dev only)
    python milestone6/methods/lr_enhanced_ensemble.py --skip-test

    # Force overwrite base model train cache
    python milestone6/methods/lr_enhanced_ensemble.py --overwrite-base-cache

Evaluate
--------
    python milestone6/evaluate.py \\
        --pred milestone6/results/lr_enhanced_ensemble_dev_predictions.csv \\
        --output-dir milestone6/results
"""

from __future__ import annotations

import argparse
import gc
import io
import random
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from datasets import get_dataset_split_names, load_dataset
from PIL import Image
from scipy.stats import rankdata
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
DEFAULT_METHOD_NAME = "lr_enhanced_ensemble"
DEFAULT_LONGEST_EDGE = 512
DEFAULT_SEED         = 42
DEFAULT_ALPHA        = 0.5   # weight of LR rank in the final combination

# Milestone 5 cache paths (read-only — this script never modifies them)
M5_RESULTS = Path("milestone5/results")
M5_CAULDRON_TRAIN  = M5_RESULTS / "source_aware_ensemble_cauldron_train_features.csv"
M5_DEV_FEATURES    = M5_RESULTS / "source_aware_ensemble_dev_predictions.csv"
M5_TEST_FEATURES   = M5_RESULTS / "source_aware_ensemble_test_predictions.csv"
M5_BASE_DEV        = M5_RESULTS / "likelihood_ratio_HuggingFaceTB_SmolVLM-256M-Instruct_dev_losses.csv"
M5_BASE_TEST       = M5_RESULTS / "likelihood_ratio_HuggingFaceTB_SmolVLM-256M-Instruct_test_losses.csv"

DEFAULT_OUTPUT_DIR     = "milestone6/results"
DEFAULT_SUBMISSION_DIR = "milestone6/submissions"
BASE_TRAIN_CACHE       = "lr_enhanced_cauldron_train_base_losses.csv"

# Examples non-member by construction — scored without any model inference.
MIX_SCORE    = -1.0
MIX_PREFIXES = ("mix_SI_UT", "mix_UI_ST")


def is_mix(eid: str) -> bool:
    return any(eid.startswith(p) for p in MIX_PREFIXES)


# ---------------------------------------------------------------------------
# Feature columns
# ---------------------------------------------------------------------------

ORIG_FEATS: List[str] = [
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

LR_FEATS: List[str] = [
    "base_loss", "lr_score", "lr_norm", "loss_ratio", "base_loss_rank",
]

ALL_FEATS = ORIG_FEATS + LR_FEATS


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LR-Enhanced Source-Aware Ensemble — Milestone 6")
    p.add_argument("--finetuned-model-id", type=str, default=FINETUNED_MODEL_ID)
    p.add_argument("--base-model-id",      type=str, default=BASE_MODEL_ID)
    p.add_argument("--dataset-id",         type=str, default=DEFAULT_DATASET_ID)
    p.add_argument("--method-name",        type=str, default=DEFAULT_METHOD_NAME)
    p.add_argument("--output-dir",         type=str, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--submission-dir",     type=str, default=DEFAULT_SUBMISSION_DIR)
    p.add_argument("--longest-edge",       type=int, default=DEFAULT_LONGEST_EDGE)
    p.add_argument("--seed",               type=int, default=DEFAULT_SEED)
    p.add_argument("--alpha",              type=float, default=DEFAULT_ALPHA,
                   help="LR-rank weight in the final score (0 = GBM only, 1 = LR only).")
    p.add_argument("--train-split",        type=str, default=None)
    p.add_argument("--dev-split",          type=str, default=None)
    p.add_argument("--test-split",         type=str, default=None)
    p.add_argument("--skip-dev",           action="store_true")
    p.add_argument("--skip-test",          action="store_true")
    p.add_argument("--overwrite-base-cache", action="store_true",
                   help="Recompute base model train cauldron losses even if cache exists.")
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


def detect_label_column(column_names: Iterable[str]) -> Optional[str]:
    for col in ["label", "labels", "target", "membership", "is_member", "y"]:
        if col in column_names:
            return col
    return None


def load_image(example: Dict[str, Any]) -> Image.Image:
    img = example["image"]
    if isinstance(img, dict) and "bytes" in img:
        return Image.open(io.BytesIO(img["bytes"])).convert("RGB")
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    return img.convert("RGB")


# ---------------------------------------------------------------------------
# Base model loss scorer
# ---------------------------------------------------------------------------

class BaseLossScorer:
    """
    Loads a VLM, scores examples for mean per-token CE loss on assistant-side
    tokens only, then can be cleanly unloaded to free GPU/CPU memory.
    """

    def __init__(self, model_id: str, device: str, longest_edge: int) -> None:
        self.model_id = model_id
        self.device   = device
        print(f"Loading base scorer: {model_id} on {device}")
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
        self._loss_fct = nn.CrossEntropyLoss(reduction="none")
        print("Base scorer ready.")

    def _move(self, inputs: Dict) -> Dict:
        out = {k: v.to(self.device) for k, v in inputs.items()}
        if self.device == "cuda":
            for k, v in out.items():
                if torch.is_tensor(v) and v.dtype == torch.float32:
                    out[k] = v.to(torch.bfloat16)
        return out

    def score(self, example: Dict[str, Any]) -> Dict[str, Any]:
        eid   = example.get("id", "")
        text  = example.get("text", "") or ""
        parts = text.split("\n", 1)
        user      = parts[0].strip()
        assistant = parts[1].strip() if len(parts) > 1 else ""

        if not assistant:
            return {"id": eid, "base_loss": float("nan")}

        image = load_image(example)
        prompt_msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user}]}]
        full_msgs   = [
            {"role": "user",      "content": [{"type": "image"}, {"type": "text", "text": user}]},
            {"role": "assistant", "content": [{"type": "text",  "text": assistant}]},
        ]
        prompt_text = self.processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        full_text   = self.processor.apply_chat_template(full_msgs,   tokenize=False)

        prompt_inputs = self.processor(text=prompt_text, images=[image], return_tensors="pt")
        full_inputs   = self.processor(text=full_text,   images=[image], return_tensors="pt")
        prompt_len    = prompt_inputs["input_ids"].shape[1]

        full_inputs = self._move(full_inputs)
        labels      = full_inputs["input_ids"].clone()
        pad_id      = self.processor.tokenizer.pad_token_id
        if pad_id is not None:
            labels[labels == pad_id] = -100
        labels[:, :prompt_len] = -100

        n_tokens = int((labels != -100).sum().item())
        if n_tokens == 0:
            return {"id": eid, "base_loss": float("nan")}

        with torch.no_grad():
            out = self.model(**full_inputs)
        shift_logits = out.logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        valid_mask   = shift_labels.view(-1) != -100
        per_loss     = self._loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )
        valid_losses = per_loss[valid_mask].float()
        if valid_losses.numel() == 0:
            return {"id": eid, "base_loss": float("nan")}
        return {"id": eid, "base_loss": float(valid_losses.mean())}

    def unload(self) -> None:
        del self.model
        del self.processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"Unloaded {self.model_id}")


# ---------------------------------------------------------------------------
# LR feature computation
# ---------------------------------------------------------------------------

def add_lr_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Expects columns 'loss_mean' and 'base_loss'.
    Adds: lr_score, lr_norm, loss_ratio, base_loss_rank.
    """
    df = df.copy()
    df["lr_score"]  = df["loss_mean"] - df["base_loss"]
    mu, std = df["lr_score"].mean(), df["lr_score"].std()
    df["lr_norm"]         = (df["lr_score"] - mu) / (std + 1e-8)
    df["loss_ratio"]      = df["loss_mean"] / (df["base_loss"] + 1e-8)
    df["base_loss_rank"]  = df["base_loss"].rank(pct=True)
    return df


# ---------------------------------------------------------------------------
# Rank-based combination
# ---------------------------------------------------------------------------

def rank_combine(
    cauldron_df: pd.DataFrame,
    alpha: float,
) -> pd.Series:
    """
    Combine GBM probability ('gbm_prob') and LR score ('lr_score') via
    rank-averaging.  Returns a Series of final scores in [0, 1].
    """
    gbm_rank = rankdata(cauldron_df["gbm_prob"].fillna(0.5))
    lr_rank  = rankdata(cauldron_df["lr_score"].fillna(0.0))
    n = len(cauldron_df)
    # Normalise ranks to [0, 1] and combine
    combined = (1 - alpha) * (gbm_rank / n) + alpha * (lr_rank / n)
    return pd.Series(combined, index=cauldron_df.index)


# ---------------------------------------------------------------------------
# GBM classifier
# ---------------------------------------------------------------------------

def build_classifier(seed: int) -> Any:
    try:
        import lightgbm as lgb
        print("Using LightGBM.")
        return lgb.LGBMClassifier(
            n_estimators=600,
            learning_rate=0.04,
            max_depth=7,
            num_leaves=50,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_samples=15,
            reg_alpha=0.05,
            reg_lambda=0.1,
            random_state=seed,
            class_weight="balanced",
            verbose=-1,
        )
    except ImportError:
        pass
    try:
        import xgboost as xgb
        print("Using XGBoost.")
        return xgb.XGBClassifier(
            n_estimators=600, learning_rate=0.04, max_depth=7,
            subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.05, reg_lambda=0.1,
            random_state=seed, eval_metric="auc", use_label_encoder=False,
        )
    except ImportError:
        pass
    from sklearn.ensemble import GradientBoostingClassifier
    print("Using sklearn GBM.")
    return GradientBoostingClassifier(
        n_estimators=400, learning_rate=0.04, max_depth=5,
        subsample=0.8, random_state=seed,
    )


def build_pipeline(seed: int) -> Pipeline:
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("clf", build_classifier(seed))])


def train_gbm(cauldron_train_df: pd.DataFrame, seed: int) -> Tuple[Pipeline, List[str]]:
    clean  = cauldron_train_df.dropna(subset=["label"]).copy()
    clean["label"] = pd.to_numeric(clean["label"], errors="coerce")
    clean  = clean.dropna(subset=["label"])
    feats  = [c for c in ALL_FEATS if c in clean.columns]
    X      = clean[feats].replace([np.inf, -np.inf], np.nan)
    y      = clean["label"].astype(int).to_numpy()
    dist   = dict(zip(*np.unique(y, return_counts=True)))
    print(f"  Training GBM on {len(clean)} cauldron examples | labels: {dist} | features: {len(feats)}")
    model = build_pipeline(seed)
    model.fit(X, y)
    return model, feats


def gbm_predict(model: Pipeline, df: pd.DataFrame, feats: List[str]) -> np.ndarray:
    X = df[feats].replace([np.inf, -np.inf], np.nan)
    return model.predict_proba(X)[:, 1]


# ---------------------------------------------------------------------------
# Base model train-cauldron scoring
# ---------------------------------------------------------------------------

def get_base_train_losses(
    dataset_id: str,
    train_split: str,
    base_model_id: str,
    device: str,
    longest_edge: int,
    cache_path: Path,
    overwrite: bool,
    cauldron_ids: Optional[set],
) -> pd.DataFrame:
    if cache_path.exists() and not overwrite:
        print(f"  Loading cached base train losses ← {cache_path}")
        return pd.read_csv(cache_path)

    print(f"\nRunning {base_model_id} on cauldron train examples …")
    scorer   = BaseLossScorer(base_model_id, device, longest_edge)
    train_ds = load_dataset(dataset_id, split=train_split)
    rows: List[Dict] = []
    errors = 0

    for i in tqdm(range(len(train_ds)), desc="Base model / train"):
        ex  = train_ds[i]
        eid = ex.get("id", str(i))
        if is_mix(eid):
            continue
        if cauldron_ids is not None and eid not in cauldron_ids:
            continue
        try:
            rows.append(scorer.score(ex))
        except Exception:
            errors += 1
            rows.append({"id": eid, "base_loss": float("nan")})

    scorer.unload()
    df = pd.DataFrame(rows)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)
    print(f"  Errors: {errors} | Saved → {cache_path}")
    return df


# ---------------------------------------------------------------------------
# Split assembly helpers
# ---------------------------------------------------------------------------

def split_cauldron_mix(features_path: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load a saved features file, split into cauldron and mix rows."""
    df = pd.read_csv(features_path)
    mask = df["id"].apply(lambda x: not is_mix(str(x)))
    return df[mask].copy(), df[~mask].copy()


def augment_with_lr(cauldron_df: pd.DataFrame, base_losses_df: pd.DataFrame) -> pd.DataFrame:
    """Merge base_loss into cauldron_df, then compute all LR features."""
    merged = cauldron_df.merge(
        base_losses_df[["id", "base_loss"]],
        on="id", how="left",
    )
    return add_lr_features(merged)


def score_and_combine(
    cauldron_df: pd.DataFrame,
    model: Pipeline,
    feats: List[str],
    alpha: float,
) -> pd.DataFrame:
    """
    1. Compute GBM P(member) and store as 'gbm_prob'.
    2. Rank-combine gbm_prob and lr_score → final 'score'.
    """
    df = cauldron_df.copy()
    df["gbm_prob"] = gbm_predict(model, df, feats)
    df["score"]    = rank_combine(df, alpha)
    return df


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def save_predictions(df: pd.DataFrame, path: Path, keep_label: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["id", "score"]
    if keep_label and "label" in df.columns:
        cols.append("label")
    for c in ALL_FEATS + ["gbm_prob", "split"]:
        if c in df.columns and c not in cols:
            cols.append(c)
    df[[c for c in cols if c in df.columns]].to_csv(path, index=False)
    print(f"  Saved predictions → {path}")


def save_submission(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df[["id", "score"]].to_csv(path, index=False)
    print(f"  Saved submission  → {path}")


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
    print("LR-Enhanced Source-Aware Ensemble (Milestone 6)")
    print(f"  Fine-tuned : {args.finetuned_model_id}")
    print(f"  Base model : {args.base_model_id}")
    print(f"  Dataset    : {args.dataset_id}")
    print(f"  Device     : {device}")
    print(f"  Alpha (LR weight in rank combo): {args.alpha}")
    print("=" * 65)

    # Check milestone 5 cache files exist
    for p in [M5_CAULDRON_TRAIN, M5_DEV_FEATURES, M5_TEST_FEATURES, M5_BASE_DEV, M5_BASE_TEST]:
        if not p.exists():
            raise FileNotFoundError(
                f"Required Milestone 5 cache file not found: {p}\n"
                "Run the corresponding Milestone 5 scripts first."
            )

    available   = get_dataset_split_names(args.dataset_id)
    train_split = resolve_split_name(available, args.train_split, ["train", "training"])
    dev_split   = resolve_split_name(available, args.dev_split,   ["validation", "val", "dev"])
    test_split  = resolve_split_name(available, args.test_split,  ["test", "testing"])
    print(f"Splits → train: {train_split}, dev: {dev_split}, test: {test_split}")

    # ── 1. Load fine-tuned cauldron train features (from M5 cache) ──────────
    print(f"\n[1/4] Loading cauldron train features …")
    cauldron_train = pd.read_csv(M5_CAULDRON_TRAIN)
    print(f"  {len(cauldron_train)} cauldron train examples.")

    # ── 2. Compute base model losses for cauldron train ──────────────────────
    print(f"\n[2/4] Getting base model losses for cauldron train …")
    base_train_cache = output_dir / BASE_TRAIN_CACHE
    cauldron_ids     = set(cauldron_train["id"].astype(str).tolist())

    base_train_df = get_base_train_losses(
        dataset_id    = args.dataset_id,
        train_split   = train_split,
        base_model_id = args.base_model_id,
        device        = device,
        longest_edge  = args.longest_edge,
        cache_path    = base_train_cache,
        overwrite     = args.overwrite_base_cache,
        cauldron_ids  = cauldron_ids,
    )

    # ── 3. Augment train features with LR and fit GBM ───────────────────────
    print(f"\n[3/4] Augmenting train features with LR and fitting GBM …")
    cauldron_train_aug = augment_with_lr(cauldron_train, base_train_df)
    trained_model, feat_cols = train_gbm(cauldron_train_aug, seed=args.seed)

    # ── 4a. Dev predictions ──────────────────────────────────────────────────
    if not args.skip_dev:
        print(f"\n[4a] Generating dev predictions …")
        cauldron_dev, mix_dev = split_cauldron_mix(M5_DEV_FEATURES)
        base_dev = pd.read_csv(M5_BASE_DEV).rename(columns={"loss": "base_loss"})

        cauldron_dev_aug    = augment_with_lr(cauldron_dev, base_dev)
        cauldron_dev_scored = score_and_combine(cauldron_dev_aug, trained_model, feat_cols, args.alpha)

        dev_df = pd.concat([cauldron_dev_scored, mix_dev], ignore_index=True)
        dev_path = output_dir / f"{args.method_name}_dev_predictions.csv"
        save_predictions(dev_df, dev_path, keep_label=True)

        # Quick local eval on dev (no external labels needed — file has them)
        try:
            from sklearn.metrics import roc_auc_score
            from milestone5.evaluate import compute_tpr_at_fpr  # type: ignore
        except ImportError:
            pass
        else:
            y     = dev_df["label"].dropna().astype(int)
            s     = dev_df.loc[y.index, "score"]
            auc   = roc_auc_score(y, s)
            tpr   = compute_tpr_at_fpr(y.values, s.values, 0.1)
            print(f"\n  Dev AUC = {auc:.4f}  |  TPR@FPR=0.1 = {tpr:.4f}")

    # ── 4b. Test predictions ─────────────────────────────────────────────────
    if not args.skip_test:
        print(f"\n[4b] Generating test predictions …")
        cauldron_test, mix_test = split_cauldron_mix(M5_TEST_FEATURES)
        base_test = pd.read_csv(M5_BASE_TEST).rename(columns={"loss": "base_loss"})

        cauldron_test_aug    = augment_with_lr(cauldron_test, base_test)
        cauldron_test_scored = score_and_combine(cauldron_test_aug, trained_model, feat_cols, args.alpha)

        test_df  = pd.concat([cauldron_test_scored, mix_test], ignore_index=True)
        test_path = output_dir / f"{args.method_name}_test_predictions.csv"
        sub_path  = sub_dir   / f"{args.method_name}_submission.csv"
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
