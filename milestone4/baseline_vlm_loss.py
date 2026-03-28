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
import os
import io
import random
import warnings
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import transformers
import datasets
import matplotlib.pyplot as plt

from PIL import Image
from tqdm.auto import tqdm
from datasets import load_dataset, get_dataset_split_names
from transformers import AutoProcessor, SmolVLMForConditionalGeneration
from sklearn.metrics import roc_auc_score, roc_curve

warnings.filterwarnings("ignore")

# %%
# 0. Config
MODEL_ID = "UBC-SLIME/colx_585_vlm"
DATASET_ID = "UBC-SLIME/colx585_group_project_data"

OUTPUT_DIR = "milestone4_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SEED = 42
QUICK_DEBUG_SAMPLES = None   # e.g. set to 50 for quick testing
PLOT_ONE_EXAMPLE = True
SAVE_VAL_SCORES = True
SAVE_TEST_SCORES = True

device = "cuda" if torch.cuda.is_available() else "cpu"

print("torch:", torch.__version__)
print("transformers:", transformers.__version__)
print("datasets:", datasets.__version__)
print("Using device:", device)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)

# %%
# 1. Load model and processor
print("\n[1] Loading model and processor...")

processor = AutoProcessor.from_pretrained(MODEL_ID)
processor.image_processor.do_image_splitting = False
processor.image_processor.size = {"longest_edge": 512}
processor.image_processor.max_image_size = {"longest_edge": 512}

model = SmolVLMForConditionalGeneration.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
    _attn_implementation="sdpa",
    trust_remote_code=True,
).to(device)

model.eval()
print("Model loaded successfully.")

# %%
# 2. Examine dataset splits
print("\n[2] Examining dataset splits...")

split_names = get_dataset_split_names(DATASET_ID)
print("Available splits:", split_names)

datasets_by_split = {}
for split in split_names:
    ds = load_dataset(DATASET_ID, split=split)
    datasets_by_split[split] = ds

    print(f"\n--- Split: {split} ---")
    print("Columns:", ds.column_names)
    print("Number of samples:", len(ds))
    print("First example keys:", list(ds[0].keys()))


# %%
# 3. Utilities
def detect_label_column(ds) -> Optional[str]:
    """Try to detect the label column automatically."""
    for col in ["label", "labels", "target", "membership", "y"]:
        if col in ds.column_names:
            return col
    return None


def load_image_from_example(example: Dict) -> Image.Image:
    """
    Robust image loader for HF dataset image field.
    """
    img = example["image"]

    if isinstance(img, dict) and "bytes" in img:
        return Image.open(io.BytesIO(img["bytes"])).convert("RGB")

    if isinstance(img, Image.Image):
        return img.convert("RGB")

    try:
        return img.convert("RGB")
    except Exception as e:
        raise ValueError(f"Could not decode image for example id={example.get('id')}") from e


def split_user_and_assistant(text: str) -> Tuple[str, str]:
    """
    Starter notebook says text uses '\n' as a separator:
    first part = user text
    second part = assistant text
    """
    if text is None:
        return "", ""

    parts = text.split("\n", 1)
    user_text = parts[0].strip()
    assistant_text = parts[1].strip() if len(parts) > 1 else ""
    return user_text, assistant_text


def move_inputs_to_device(inputs: Dict[str, torch.Tensor], device: str) -> Dict[str, torch.Tensor]:
    moved = {k: v.to(device) for k, v in inputs.items()}
    if device == "cuda":
        for k, v in moved.items():
            if torch.is_tensor(v) and v.dtype == torch.float32:
                moved[k] = v.to(torch.bfloat16)
    return moved


def get_prompt_and_full_text(user_text: str, assistant_text: str) -> Tuple[str, str]:
    """
    Build:
    - prompt_text: conversation up to the assistant start
    - full_text: full conversation including assistant text
    """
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

    prompt_text = processor.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    full_text = processor.apply_chat_template(
        full_messages,
        tokenize=False,
    )

    return prompt_text, full_text


# %%
# 4. Plot one example
print("\n[3] Plotting one example...")

train_like_split = None
for candidate in ["train", "training"]:
    if candidate in datasets_by_split:
        train_like_split = candidate
        break

if train_like_split is None:
    train_like_split = split_names[0]

example = datasets_by_split[train_like_split][0]

if PLOT_ONE_EXAMPLE:
    image = load_image_from_example(example)

    plt.figure(figsize=(8, 8))
    plt.imshow(image)
    plt.axis("off")
    plt.title(f"Example ID: {example['id']}")
    plt.show()

    print("Full text:\n")
    print(example["text"])

# %%
# 5. Single-sample loss (starter sanity check)
print("\n[4] Computing loss for a single sample...")

user_text, assistant_text = split_user_and_assistant(example["text"])
print("\nUSER TEXT:\n", user_text)
print("\nASSISTANT TEXT:\n", assistant_text)


def compute_membership_score(example: Dict) -> Dict:
    """
    Compute score for one sample.
    score = - assistant_only_loss
    Higher score => more likely to be a seen image-caption pair.
    """
    example_id = example.get("id", None)
    text = example.get("text", "")

    image = load_image_from_example(example)
    user_text, assistant_text = split_user_and_assistant(text)

    if assistant_text == "":
        return {
            "id": example_id,
            "score": float("-inf"),
            "loss": float("inf"),
            "n_assistant_tokens": 0,
        }

    prompt_text, full_text = get_prompt_and_full_text(user_text, assistant_text)

    prompt_inputs = processor(
        text=prompt_text,
        images=[image],
        return_tensors="pt",
    )

    full_inputs = processor(
        text=full_text,
        images=[image],
        return_tensors="pt",
    )

    prompt_len = prompt_inputs["input_ids"].shape[1]
    full_inputs = move_inputs_to_device(full_inputs, device)

    labels = full_inputs["input_ids"].clone()

    pad_token_id = processor.tokenizer.pad_token_id
    if pad_token_id is not None:
        labels[labels == pad_token_id] = -100

    # Mask prompt/user part so only assistant part contributes to loss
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
        outputs = model(**full_inputs, labels=labels)
        loss = outputs.loss

    loss_value = float(loss.item())
    score = -loss_value

    return {
        "id": example_id,
        "score": score,
        "loss": loss_value,
        "n_assistant_tokens": n_assistant_tokens,
    }


single_result = compute_membership_score(example)
print("\nSingle-sample result:")
print(single_result)


# %%
# 6. Score a whole split
def score_split(ds, split_name: str, max_samples: Optional[int] = None) -> pd.DataFrame:
    label_col = detect_label_column(ds)
    n_total = len(ds)
    n_use = n_total if max_samples is None else min(max_samples, n_total)

    rows = []
    errors = 0

    print(f"\nScoring split={split_name} | n_samples={n_use}")

    for i in tqdm(range(n_use), desc=f"Scoring {split_name}"):
        ex = ds[i]

        try:
            result = compute_membership_score(ex)

            row = {
                "id": result["id"],
                "score": result["score"],
                "loss": result["loss"],
                "n_assistant_tokens": result["n_assistant_tokens"],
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
                "error": str(e),
            }
            if label_col is not None:
                row["label"] = ex[label_col]
            rows.append(row)

    df = pd.DataFrame(rows)
    print(f"{split_name} finished. Errors: {errors}")
    return df


# %%
# 7. Evaluation metrics
def compute_tpr_at_fpr(y_true, y_score, target_fpr=0.1) -> float:
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    valid_idx = np.where(fpr <= target_fpr)[0]
    if len(valid_idx) == 0:
        return 0.0
    return float(tpr[valid_idx[-1]])


def evaluate_df(df: pd.DataFrame) -> Dict[str, float]:
    if "label" not in df.columns:
        raise ValueError("No label column found. Cannot evaluate.")

    eval_df = df.dropna(subset=["score", "label"]).copy()

    y_true = eval_df["label"].astype(int).to_numpy()
    y_score = eval_df["score"].astype(float).to_numpy()

    auc = float(roc_auc_score(y_true, y_score))
    tpr_at_01 = float(compute_tpr_at_fpr(y_true, y_score, target_fpr=0.1))

    return {
        "auc": auc,
        "tpr@fpr=0.1": tpr_at_01,
        "n_eval": len(eval_df),
    }


# %%
# 8. Find validation split and evaluate
print("\n[5] Running validation evaluation...")

val_split_name = None
for candidate in ["validation", "val", "dev"]:
    if candidate in datasets_by_split:
        val_split_name = candidate
        break

if val_split_name is not None:
    print("Validation split found:", val_split_name)

    # optional quick debug
    if QUICK_DEBUG_SAMPLES is not None:
        print(f"Quick debug mode: scoring first {QUICK_DEBUG_SAMPLES} samples")
        val_df = score_split(datasets_by_split[val_split_name], val_split_name, max_samples=QUICK_DEBUG_SAMPLES)
    else:
        val_df = score_split(datasets_by_split[val_split_name], val_split_name, max_samples=None)

    print("\nValidation preview:")
    print(val_df.head())

    if SAVE_VAL_SCORES:
        val_path = os.path.join(OUTPUT_DIR, f"{val_split_name}_scores.csv")
        val_df.to_csv(val_path, index=False)
        print("Saved validation scores to:", val_path)

    if "label" in val_df.columns:
        val_metrics = evaluate_df(val_df)
        print("\nValidation metrics:")
        for k, v in val_metrics.items():
            print(f"{k}: {v}")

        metrics_path = os.path.join(OUTPUT_DIR, "validation_metrics.txt")
        with open(metrics_path, "w", encoding="utf-8") as f:
            for k, v in val_metrics.items():
                f.write(f"{k}: {v}\n")
        print("Saved validation metrics to:", metrics_path)

        # optional plot
        try:
            plt.figure(figsize=(8, 5))
            plt.hist(val_df[val_df["label"] == 0]["score"].dropna(), bins=30, alpha=0.6, label="label=0")
            plt.hist(val_df[val_df["label"] == 1]["score"].dropna(), bins=30, alpha=0.6, label="label=1")
            plt.xlabel("Membership score")
            plt.ylabel("Count")
            plt.title("Validation score distribution")
            plt.legend()
            plt.show()
        except Exception:
            pass
    else:
        print("No label column found in validation split. Skipping evaluation.")
else:
    print("No validation/dev split found.")

# %%
# 9. Score test split and save submission
print("\n[6] Scoring test split...")

test_split_name = None
for candidate in ["test", "testing"]:
    if candidate in datasets_by_split:
        test_split_name = candidate
        break

if test_split_name is not None:
    print("Test split found:", test_split_name)

    test_df = score_split(datasets_by_split[test_split_name], test_split_name, max_samples=None)

    print("\nTest preview:")
    print(test_df.head())

    if SAVE_TEST_SCORES:
        test_scores_path = os.path.join(OUTPUT_DIR, f"{test_split_name}_scores.csv")
        test_df.to_csv(test_scores_path, index=False)
        print("Saved test scores to:", test_scores_path)

    # default Kaggle submission format
    submission = test_df[["id", "score"]].copy()

    # only submission goes into milestone4/submissions
    submission_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "submissions")
    os.makedirs(submission_dir, exist_ok=True)

    submission_path = os.path.join(submission_dir, "baseline_vlm_submission.csv")
    submission.to_csv(submission_path, index=False)

    print("Saved submission to:", submission_path)
    print("\nSubmission preview:")
    print(submission.head())
else:
    print("No test split found. submission.csv not created.")

# %%
# 10. Done
print("\nDone.")
print("\nOther outputs saved under:", OUTPUT_DIR)
print("Submission saved under:", submission_dir)
