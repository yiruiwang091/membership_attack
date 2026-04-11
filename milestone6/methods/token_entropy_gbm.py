# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.2
#   kernelspec:
#     display_name: Python (colx531-lab)
#     language: python
#     name: colx531-lab
# ---

# %%
# %%writefile milestone6/methods/token_entropy_gbm.py
# #!/usr/bin/env python3
from __future__ import annotations

import argparse
import gc
import io
import json
import math
import random
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from datasets import get_dataset_split_names, load_dataset
from PIL import Image
from scipy.stats import kurtosis, skew
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from tqdm.auto import tqdm
from transformers import AutoProcessor, SmolVLMForConditionalGeneration

warnings.filterwarnings("ignore")

FINETUNED_MODEL_ID = "UBC-SLIME/colx_585_vlm"
DEFAULT_DATASET_ID = "UBC-SLIME/colx585_group_project_data"
DEFAULT_METHOD_NAME = "token_entropy_gbm"
DEFAULT_OUTPUT_DIR = "milestone6/results"
DEFAULT_SUBMISSION_DIR = "milestone6/submissions"
DEFAULT_LONGEST_EDGE = 512
DEFAULT_SEED = 42
MIX_SCORE = -1.0
MIX_PREFIXES = ("mix_SI_UT", "mix_UI_ST")


def is_mix(eid: str) -> bool:
    return any(str(eid).startswith(p) for p in MIX_PREFIXES)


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


def detect_label_value(ex: Dict[str, Any]) -> Optional[int]:
    for col in ["label", "is_member", "membership", "target", "y"]:
        if col in ex and ex[col] is not None:
            return int(ex[col])
    return None


def load_image(example: Dict[str, Any]) -> Image.Image:
    img = example["image"]
    if isinstance(img, dict) and "bytes" in img:
        return Image.open(io.BytesIO(img["bytes"])).convert("RGB")
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    return img.convert("RGB")


def get_tpr_at_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float = 0.1) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    valid_idx = np.where(fpr <= target_fpr)[0]
    if len(valid_idx) == 0:
        return 0.0
    return float(tpr[valid_idx[-1]])


def get_model_dtype(device: str) -> torch.dtype:
    if device != "cuda":
        return torch.float32
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def np_quantile(x: np.ndarray, q: float) -> float:
    if len(x) == 0:
        return float("nan")
    return float(np.quantile(x, q))


def tail_mean(x: np.ndarray, frac: float, largest: bool = False) -> float:
    if len(x) == 0:
        return float("nan")
    n = max(1, int(math.ceil(len(x) * frac)))
    xs = np.sort(x)
    if largest:
        xs = xs[-n:]
    else:
        xs = xs[:n]
    return float(np.mean(xs))


FEATURE_COLS = [
    # loss distribution
    "loss_mean", "loss_std", "loss_median", "loss_min", "loss_max",
    "loss_q10", "loss_q25", "loss_q75", "loss_q90", "loss_iqr",
    "loss_skewness", "loss_kurtosis", "loss_min_k10", "loss_min_k20",
    # entropy distribution
    "entropy_mean", "entropy_std", "entropy_median",
    "entropy_q10", "entropy_q25", "entropy_q75", "entropy_q90", "entropy_iqr",
    "entropy_skewness", "entropy_kurtosis",
    "entropy_max_k10", "entropy_max_k20",
    # confidence distribution
    "confidence_mean", "confidence_std", "confidence_median",
    "confidence_min", "confidence_max", "confidence_q10", "confidence_q90",
    # ranking / accuracy
    "token_accuracy", "top3_accuracy", "top5_accuracy",
    # length-ish
    "n_assistant_tokens", "log_n_assistant_tokens",
    "assistant_chars", "assistant_words", "chars_per_token", "words_per_token",
]


class TokenEntropyScorer:
    def __init__(self, model_id: str, device: str, longest_edge: int) -> None:
        self.model_id = model_id
        self.device = device
        self.dtype = get_model_dtype(device)

        print(f"Loading model: {model_id} on {device} ({self.dtype})")
        self.processor = AutoProcessor.from_pretrained(model_id)
        if hasattr(self.processor, "image_processor") and self.processor.image_processor is not None:
            if hasattr(self.processor.image_processor, "do_image_splitting"):
                self.processor.image_processor.do_image_splitting = False
            if hasattr(self.processor.image_processor, "size"):
                self.processor.image_processor.size = {"longest_edge": longest_edge}
            if hasattr(self.processor.image_processor, "max_image_size"):
                self.processor.image_processor.max_image_size = {"longest_edge": longest_edge}

        self.model = SmolVLMForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=self.dtype,
            _attn_implementation="sdpa",
            trust_remote_code=True,
        ).to(device)
        self.model.eval()
        print("Model ready.")

    def _move(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        out = {}
        for k, v in inputs.items():
            if torch.is_tensor(v):
                v = v.to(self.device)
                if self.device == "cuda" and v.dtype == torch.float32:
                    v = v.to(self.dtype)
            out[k] = v
        return out

    def _nan_row(self, eid: str, label: Optional[int], assistant: str) -> Dict[str, Any]:
        row = {"id": eid}
        if label is not None:
            row["label"] = label
        row["assistant_chars"] = len(assistant)
        row["assistant_words"] = len(assistant.split()) if assistant else 0
        for c in FEATURE_COLS:
            if c not in row:
                row[c] = float("nan")
        return row

    def score(self, example: Dict[str, Any]) -> Dict[str, Any]:
        eid = str(example.get("id", ""))
        label = detect_label_value(example)

        text = example.get("text", "") or ""
        parts = text.split("\n", 1)
        user = parts[0].strip()
        assistant = parts[1].strip() if len(parts) > 1 else ""

        if not assistant:
            return self._nan_row(eid, label, assistant)

        try:
            image = load_image(example)
        except Exception:
            return self._nan_row(eid, label, assistant)

        prompt_msgs = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user}]}
        ]
        full_msgs = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user}]},
            {"role": "assistant", "content": [{"type": "text", "text": assistant}]},
        ]

        prompt_text = self.processor.apply_chat_template(
            prompt_msgs, tokenize=False, add_generation_prompt=True
        )
        full_text = self.processor.apply_chat_template(
            full_msgs, tokenize=False
        )

        prompt_inputs = self.processor(text=prompt_text, images=[image], return_tensors="pt")
        full_inputs = self.processor(text=full_text, images=[image], return_tensors="pt")
        prompt_len = prompt_inputs["input_ids"].shape[1]
        full_inputs = self._move(full_inputs)

        input_ids = full_inputs["input_ids"][0]

        with torch.no_grad():
            outputs = self.model(**full_inputs)

        logits = outputs.logits[0]
        shift_logits = logits[:-1, :]
        shift_labels = input_ids[1:]

        # score assistant side only
        asst_start = max(0, prompt_len - 1)
        if asst_start >= shift_logits.shape[0]:
            return self._nan_row(eid, label, assistant)

        asst_logits = shift_logits[asst_start:, :]
        asst_labels = shift_labels[asst_start:]
        T = asst_logits.shape[0]
        if T == 0:
            return self._nan_row(eid, label, assistant)

        log_probs = torch.log_softmax(asst_logits.float(), dim=-1)
        probs = torch.softmax(asst_logits.float(), dim=-1)

        token_log_probs = log_probs.gather(1, asst_labels.unsqueeze(1)).squeeze(1)
        token_losses = (-token_log_probs).cpu().numpy()
        entropies = (-(probs * log_probs).sum(dim=-1)).cpu().numpy()
        confidences = probs.max(dim=-1).values.cpu().numpy()

        top1 = (asst_logits.argmax(dim=-1) == asst_labels).float().mean().item()

        k3 = min(3, asst_logits.shape[-1])
        top3_idx = torch.topk(asst_logits, k=k3, dim=-1).indices
        top3 = (top3_idx == asst_labels.unsqueeze(1)).any(dim=1).float().mean().item()

        k5 = min(5, asst_logits.shape[-1])
        top5_idx = torch.topk(asst_logits, k=k5, dim=-1).indices
        top5 = (top5_idx == asst_labels.unsqueeze(1)).any(dim=1).float().mean().item()

        row: Dict[str, Any] = {
            "id": eid,
            "assistant_chars": len(assistant),
            "assistant_words": len(assistant.split()),
        }
        if label is not None:
            row["label"] = label

        # loss features
        row["loss_mean"] = float(np.mean(token_losses))
        row["loss_std"] = float(np.std(token_losses))
        row["loss_median"] = float(np.median(token_losses))
        row["loss_min"] = float(np.min(token_losses))
        row["loss_max"] = float(np.max(token_losses))
        row["loss_q10"] = np_quantile(token_losses, 0.10)
        row["loss_q25"] = np_quantile(token_losses, 0.25)
        row["loss_q75"] = np_quantile(token_losses, 0.75)
        row["loss_q90"] = np_quantile(token_losses, 0.90)
        row["loss_iqr"] = row["loss_q75"] - row["loss_q25"]
        row["loss_skewness"] = float(skew(token_losses)) if len(token_losses) >= 4 else 0.0
        row["loss_kurtosis"] = float(kurtosis(token_losses)) if len(token_losses) >= 4 else 0.0
        row["loss_min_k10"] = tail_mean(token_losses, 0.10, largest=False)
        row["loss_min_k20"] = tail_mean(token_losses, 0.20, largest=False)

        # entropy features
        row["entropy_mean"] = float(np.mean(entropies))
        row["entropy_std"] = float(np.std(entropies))
        row["entropy_median"] = float(np.median(entropies))
        row["entropy_q10"] = np_quantile(entropies, 0.10)
        row["entropy_q25"] = np_quantile(entropies, 0.25)
        row["entropy_q75"] = np_quantile(entropies, 0.75)
        row["entropy_q90"] = np_quantile(entropies, 0.90)
        row["entropy_iqr"] = row["entropy_q75"] - row["entropy_q25"]
        row["entropy_skewness"] = float(skew(entropies)) if len(entropies) >= 4 else 0.0
        row["entropy_kurtosis"] = float(kurtosis(entropies)) if len(entropies) >= 4 else 0.0
        row["entropy_max_k10"] = tail_mean(entropies, 0.10, largest=True)
        row["entropy_max_k20"] = tail_mean(entropies, 0.20, largest=True)

        # confidence
        row["confidence_mean"] = float(np.mean(confidences))
        row["confidence_std"] = float(np.std(confidences))
        row["confidence_median"] = float(np.median(confidences))
        row["confidence_min"] = float(np.min(confidences))
        row["confidence_max"] = float(np.max(confidences))
        row["confidence_q10"] = np_quantile(confidences, 0.10)
        row["confidence_q90"] = np_quantile(confidences, 0.90)

        # accuracy / length
        row["token_accuracy"] = float(top1)
        row["top3_accuracy"] = float(top3)
        row["top5_accuracy"] = float(top5)
        row["n_assistant_tokens"] = int(T)
        row["log_n_assistant_tokens"] = float(np.log1p(T))
        row["chars_per_token"] = float(row["assistant_chars"] / max(T, 1))
        row["words_per_token"] = float(row["assistant_words"] / max(T, 1))

        return row

    def unload(self) -> None:
        del self.model
        del self.processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"Unloaded {self.model_id}")


def extract_features_for_split(
    dataset_id: str,
    split_name: str,
    model_id: str,
    device: str,
    longest_edge: int,
    cache_path: Path,
    overwrite: bool = False,
    only_cauldron: bool = True,
    limit: Optional[int] = None,
) -> pd.DataFrame:
    if cache_path.exists() and not overwrite:
        print(f"Loading cached features <- {cache_path}")
        return pd.read_csv(cache_path)

    ds = load_dataset(dataset_id, split=split_name)
    scorer = TokenEntropyScorer(model_id, device, longest_edge)
    rows: List[Dict[str, Any]] = []
    errors = 0
    n_total = len(ds) if limit is None else min(len(ds), limit)

    for i in tqdm(range(n_total), desc=f"Extract / {split_name}"):
        ex = ds[i]
        eid = str(ex.get("id", i))
        if only_cauldron and is_mix(eid):
            continue
        try:
            rows.append(scorer.score(ex))
        except Exception as e:
            errors += 1
            label = detect_label_value(ex)
            text = ex.get("text", "") or ""
            assistant = text.split("\n", 1)[1].strip() if "\n" in text else ""
            fallback = {"id": eid}
            if label is not None:
                fallback["label"] = label
            fallback["assistant_chars"] = len(assistant)
            fallback["assistant_words"] = len(assistant.split()) if assistant else 0
            for c in FEATURE_COLS:
                if c not in fallback:
                    fallback[c] = float("nan")
            rows.append(fallback)

    scorer.unload()
    df = pd.DataFrame(rows)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)
    print(f"Saved -> {cache_path} | rows={len(df)} | errors={errors}")
    return df


def build_classifier(seed: int):
    try:
        import lightgbm as lgb
        print("Using LightGBM.")
        return lgb.LGBMClassifier(
            n_estimators=700,
            learning_rate=0.035,
            max_depth=6,
            num_leaves=48,
            subsample=0.85,
            colsample_bytree=0.85,
            min_child_samples=12,
            reg_alpha=0.05,
            reg_lambda=0.15,
            class_weight="balanced",
            random_state=seed,
            verbose=-1,
        )
    except Exception:
        pass

    try:
        import xgboost as xgb
        print("Using XGBoost.")
        return xgb.XGBClassifier(
            n_estimators=700,
            learning_rate=0.035,
            max_depth=6,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.05,
            reg_lambda=0.15,
            random_state=seed,
            eval_metric="auc",
        )
    except Exception:
        pass

    from sklearn.ensemble import GradientBoostingClassifier
    print("Using sklearn GradientBoostingClassifier.")
    return GradientBoostingClassifier(
        n_estimators=400,
        learning_rate=0.04,
        max_depth=4,
        subsample=0.85,
        random_state=seed,
    )


def build_pipeline(seed: int) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf", build_classifier(seed)),
    ])


def train_classifier(train_df: pd.DataFrame, seed: int) -> Tuple[Pipeline, List[str]]:
    if "label" not in train_df.columns:
        raise ValueError("Training features do not contain labels.")

    clean = train_df.dropna(subset=["label"]).copy()
    clean["label"] = pd.to_numeric(clean["label"], errors="coerce")
    clean = clean.dropna(subset=["label"])
    clean["label"] = clean["label"].astype(int)

    feats = [c for c in FEATURE_COLS if c in clean.columns]
    X = clean[feats].replace([np.inf, -np.inf], np.nan)
    y = clean["label"].to_numpy()

    if len(clean) == 0:
        raise ValueError("No labeled training examples found.")
    if len(np.unique(y)) < 2:
        raise ValueError("Training labels contain only one class.")

    dist = dict(zip(*np.unique(y, return_counts=True)))
    print(f"Training GBM on {len(clean)} cauldron examples | labels={dist} | features={len(feats)}")

    model = build_pipeline(seed)
    model.fit(X, y)
    return model, feats


def predict_scores(model: Pipeline, df: pd.DataFrame, feat_cols: List[str]) -> np.ndarray:
    X = df[feat_cols].replace([np.inf, -np.inf], np.nan)
    return model.predict_proba(X)[:, 1]


def build_full_prediction_df(
    dataset_id: str,
    split_name: str,
    cauldron_scored: pd.DataFrame,
) -> pd.DataFrame:
    ds = load_dataset(dataset_id, split=split_name)

    score_map = dict(zip(cauldron_scored["id"].astype(str), cauldron_scored["score"]))
    label_map: Dict[str, int] = {}

    rows = []
    for i in range(len(ds)):
        ex = ds[i]
        eid = str(ex.get("id", i))
        row = {"id": eid}
        lab = detect_label_value(ex)
        if lab is not None:
            row["label"] = lab
            label_map[eid] = lab

        if is_mix(eid):
            row["score"] = MIX_SCORE
        else:
            row["score"] = score_map.get(eid, np.nan)

        rows.append(row)

    out = pd.DataFrame(rows)
    return out


def save_predictions(df: pd.DataFrame, path: Path, keep_label: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["id", "score"]
    if keep_label and "label" in df.columns:
        cols.append("label")
    df[cols].to_csv(path, index=False)
    print(f"Saved predictions -> {path}")


def save_submission(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df[["id", "score"]].to_csv(path, index=False)
    print(f"Saved submission -> {path}")


def quick_eval(dev_df: pd.DataFrame, metrics_path: Path) -> None:
    if "label" not in dev_df.columns:
        print("No labels in dev_df; skip local eval.")
        return

    clean = dev_df.dropna(subset=["score", "label"]).copy()
    if clean.empty:
        print("No valid dev rows for evaluation.")
        return

    clean["label"] = clean["label"].astype(int)
    clean["score"] = clean["score"].astype(float)

    auc = float(roc_auc_score(clean["label"].values, clean["score"].values))
    tpr = float(get_tpr_at_fpr(clean["label"].values, clean["score"].values, 0.1))

    metrics = {
        "auc": auc,
        "tpr@fpr=0.1": tpr,
        "n_eval_rows": int(len(clean)),
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Dev AUC = {auc:.6f}")
    print(f"TPR@FPR=0.1 = {tpr:.6f}")
    print(f"Saved metrics -> {metrics_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Assistant-only Token Entropy GBM for Milestone 6")
    p.add_argument("--finetuned-model-id", type=str, default=FINETUNED_MODEL_ID)
    p.add_argument("--dataset-id", type=str, default=DEFAULT_DATASET_ID)
    p.add_argument("--method-name", type=str, default=DEFAULT_METHOD_NAME)
    p.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--submission-dir", type=str, default=DEFAULT_SUBMISSION_DIR)
    p.add_argument("--longest-edge", type=int, default=DEFAULT_LONGEST_EDGE)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)

    p.add_argument("--train-split", type=str, default=None)
    p.add_argument("--dev-split", type=str, default=None)
    p.add_argument("--test-split", type=str, default=None)

    p.add_argument("--skip-dev", action="store_true")
    p.add_argument("--skip-test", action="store_true")
    p.add_argument("--use-cached", action="store_true", help="Reuse cached feature CSVs.")
    p.add_argument("--overwrite-cache", action="store_true", help="Force recomputation of cached features.")

    p.add_argument("--limit-train", type=int, default=None, help="For debugging only.")
    p.add_argument("--limit-dev", type=int, default=None, help="For debugging only.")
    p.add_argument("--limit-test", type=int, default=None, help="For debugging only.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir = Path(args.output_dir)
    sub_dir = Path(args.submission_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sub_dir.mkdir(parents=True, exist_ok=True)

    available_splits = get_dataset_split_names(args.dataset_id)
    train_split = resolve_split_name(available_splits, args.train_split, ["train"])
    dev_split = resolve_split_name(available_splits, args.dev_split, ["dev", "validation", "val"])
    test_split = resolve_split_name(available_splits, args.test_split, ["test"])

    print("=" * 70)
    print("Assistant-only Token Entropy GBM")
    print(f"device       : {device}")
    print(f"dataset      : {args.dataset_id}")
    print(f"train split  : {train_split}")
    print(f"dev split    : {dev_split}")
    print(f"test split   : {test_split}")
    print(f"method name  : {args.method_name}")
    print("=" * 70)

    train_cache = output_dir / f"{args.method_name}_train_features.csv"
    train_df = extract_features_for_split(
        dataset_id=args.dataset_id,
        split_name=train_split,
        model_id=args.finetuned_model_id,
        device=device,
        longest_edge=args.longest_edge,
        cache_path=train_cache,
        overwrite=(args.overwrite_cache and not args.use_cached),
        only_cauldron=True,
        limit=args.limit_train,
    )

    model, feat_cols = train_classifier(train_df, args.seed)

    if not args.skip_dev and dev_split:
        dev_cache = output_dir / f"{args.method_name}_dev_features.csv"
        dev_feat = extract_features_for_split(
            dataset_id=args.dataset_id,
            split_name=dev_split,
            model_id=args.finetuned_model_id,
            device=device,
            longest_edge=args.longest_edge,
            cache_path=dev_cache,
            overwrite=(args.overwrite_cache and not args.use_cached),
            only_cauldron=True,
            limit=args.limit_dev,
        )
        dev_feat["score"] = predict_scores(model, dev_feat, feat_cols)
        dev_df = build_full_prediction_df(args.dataset_id, dev_split, dev_feat)

        dev_pred_path = output_dir / f"{args.method_name}_dev_predictions.csv"
        dev_metrics_path = output_dir / f"{args.method_name}_metrics.json"
        save_predictions(dev_df, dev_pred_path, keep_label=True)
        quick_eval(dev_df, dev_metrics_path)

    if not args.skip_test and test_split:
        test_cache = output_dir / f"{args.method_name}_test_features.csv"
        test_feat = extract_features_for_split(
            dataset_id=args.dataset_id,
            split_name=test_split,
            model_id=args.finetuned_model_id,
            device=device,
            longest_edge=args.longest_edge,
            cache_path=test_cache,
            overwrite=(args.overwrite_cache and not args.use_cached),
            only_cauldron=True,
            limit=args.limit_test,
        )
        test_feat["score"] = predict_scores(model, test_feat, feat_cols)
        test_df = build_full_prediction_df(args.dataset_id, test_split, test_feat)

        test_pred_path = output_dir / f"{args.method_name}_test_predictions.csv"
        sub_path = sub_dir / f"{args.method_name}_submission.csv"
        save_predictions(test_df, test_pred_path, keep_label=False)
        save_submission(test_df, sub_path)

    print("\nDone.")
    if not args.skip_dev:
        print(f"Dev predictions: {output_dir}/{args.method_name}_dev_predictions.csv")
    if not args.skip_test:
        print(f"Submission file: {sub_dir}/{args.method_name}_submission.csv")


if __name__ == "__main__":
    main()
