"""
Evaluation pipeline for MIA methods.

Usage:
    python milestone2/evaluate.py --methods zlib likelihood_ratio perturbation
    python milestone2/evaluate.py --methods zlib --skip_train --output_dir results/
"""

import argparse
import os
import pandas as pd
import numpy as np
from tqdm import tqdm
from datasets import load_dataset
from sklearn.metrics import roc_auc_score, roc_curve

from milestone2.base_method import MIAMethod
from milestone2.methods import ZlibMethod, LikelihoodRatioMethod, PerturbationMethod


# ---------------------------------------------------------------------------
# Registry: add new methods here
# ---------------------------------------------------------------------------
METHOD_REGISTRY = {
    "zlib":              lambda: ZlibMethod(mode="combined"),
    "likelihood_ratio":  LikelihoodRatioMethod,
    "perturbation":      PerturbationMethod,
}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def tpr_at_fpr(labels, scores, target_fpr: float = 0.1) -> float:
    """Return TPR at the threshold where FPR is closest to target_fpr."""
    fpr, tpr, _ = roc_curve(labels, scores)
    idx = np.searchsorted(fpr, target_fpr)
    idx = min(idx, len(tpr) - 1)
    return float(tpr[idx])


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------

def run_method(
    method: MIAMethod,
    train_texts, train_labels,
    dev_texts,   dev_labels,
    test_texts,  test_ids,
    skip_train: bool,
    output_dir: str,
) -> dict:
    print(f"\n{'='*60}")
    print(f"Method: {method.name}")
    print(f"{'='*60}")

    # --- Train / load -------------------------------------------------------
    checkpoint_path = os.path.join(method.checkpoint_dir)
    if skip_train and os.path.exists(checkpoint_path):
        print("Loading checkpoint …")
        method.load_checkpoint()
    else:
        print("Training …")
        method.train(train_texts, train_labels)
        method.save_checkpoint()

    # --- Dev evaluation -----------------------------------------------------
    print("Scoring dev set …")
    dev_scores = []
    for text in tqdm(dev_texts, desc="dev"):
        dev_scores.append(method.predict([text])[0])

    auc = roc_auc_score(dev_labels, dev_scores)
    tpr = tpr_at_fpr(dev_labels, dev_scores, target_fpr=0.1)
    print(f"  AUC            : {auc:.4f}")
    print(f"  TPR @ FPR=0.1  : {tpr:.4f}")

    os.makedirs(output_dir, exist_ok=True)
    dev_df = pd.DataFrame({
        "id":        range(len(dev_texts)),
        "is_member": dev_scores,
        "label":     dev_labels,
    })
    dev_df.to_csv(os.path.join(output_dir, f"{method.name}_dev.csv"), index=False)

    metrics_df = pd.DataFrame([{"method": method.name, "auc": auc, "tpr@fpr=0.1": tpr}])
    metrics_path = os.path.join(output_dir, f"{method.name}_metrics.csv")
    metrics_df.to_csv(metrics_path, index=False)
    print(f"  Saved metrics   → {method.name}_metrics.csv")

    # --- Test predictions ---------------------------------------------------
    print("Scoring test set …")
    test_scores = []
    for text in tqdm(test_texts, desc="test"):
        test_scores.append(method.predict([text])[0])
    test_df = pd.DataFrame({"id": test_ids, "is_member": test_scores})
    test_df.to_csv(os.path.join(output_dir, f"{method.name}_submission.csv"), index=False)
    print(f"  Saved submission → {method.name}_submission.csv")

    return {"method": method.name, "auc": auc, "tpr@fpr=0.1": tpr}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--methods", nargs="+", default=list(METHOD_REGISTRY.keys()),
        help="Which methods to run (default: all registered methods)"
    )
    parser.add_argument(
        "--skip_train", action="store_true",
        help="Load from checkpoint instead of retraining"
    )
    parser.add_argument(
        "--output_dir", default="results",
        help="Directory to write CSVs and summary table"
    )
    args = parser.parse_args()

    # --- Load dataset -------------------------------------------------------
    print("Loading dataset …")
    dataset = load_dataset("UBC-SLIME/colx_531_group_project")

    train_texts  = [s["text"]      for s in dataset["train"]]
    train_labels = [s["is_member"] for s in dataset["train"]]
    dev_texts    = [s["text"]      for s in dataset["validation"]]
    dev_labels   = [s["is_member"] for s in dataset["validation"]]
    test_texts   = [s["text"]      for s in dataset["test"]]
    test_ids     = [s["id"]        for s in dataset["test"]]

    # --- Run each method ----------------------------------------------------
    results = []
    for method_name in args.methods:
        if method_name not in METHOD_REGISTRY:
            print(f"Unknown method '{method_name}', skipping.")
            continue
        method = METHOD_REGISTRY[method_name]()
        row = run_method(
            method,
            train_texts, train_labels,
            dev_texts,   dev_labels,
            test_texts,  test_ids,
            skip_train=args.skip_train,
            output_dir=args.output_dir,
        )
        results.append(row)

    # --- Summary table ------------------------------------------------------
    summary = pd.DataFrame(results)
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(summary.to_string(index=False))
    summary.to_csv(os.path.join(args.output_dir, "summary.csv"), index=False)


if __name__ == "__main__":
    main()
