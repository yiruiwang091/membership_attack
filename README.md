# Membership Inference Attack for Vision-Language Models

This project explores membership inference attacks (MIA) for multimodal vision-language models. The goal is to predict whether an example was included in a model's training set by using model confidence, token-level loss patterns, calibration features, and source-aware ensemble methods.

## Highlights

- Built multiple black-box and loss-based MIA pipelines for text and image-text data.
- Engineered token-level features including loss distribution statistics, entropy, confidence, zlib-normalized loss, and Min-K%++ style tail metrics.
- Developed ensemble methods that combine source-aware heuristics, gradient boosting classifiers, and likelihood-ratio normalization.
- Implemented reusable evaluation scripts for ROC-AUC and TPR at low false-positive rate.
- Cached expensive model inference outputs to make repeated experiments reproducible and efficient.

## Methods

| Method | Core idea | Dev ROC-AUC | Dev TPR@FPR=0.1 |
| --- | --- | ---: | ---: |
| Token Entropy GBM | Gradient boosting over token loss, entropy, confidence, and sequence features | 0.8489 | 0.3800 |
| LR-Enhanced Ensemble | Combines fine-tuned/base-model likelihood ratio features with rank-based ensemble scoring | 0.8396 | 0.3000 |
| Min-K%++ Distributional | Uses normalized token-loss tail statistics and distribution-shape features | 0.8335 | 0.3033 |
| Source-Aware Ensemble | Uses source-aware rules and model-derived features | 0.8374 | 0.3167 |

## Repository Structure

```text
.
├── milestone2&3/          # Early text-only MIA baselines and evaluation
├── milestone4/            # Initial VLM loss-based baseline
├── milestone5/            # Source-aware VLM methods and cached features
├── milestone6/            # Final advanced methods and evaluation outputs
├── milestone7/            # Final report and presentation artifacts
├── notebooks/             # Data inspection and exploratory analysis
├── submissions/           # Prediction files
└── README.md
```

## Reproducing Experiments

Install the main dependencies:

```bash
pip install numpy pandas scikit-learn scipy torch transformers datasets pillow tqdm
```

Run a method from the repository root:

```bash
python milestone6/methods/token_entropy_gbm.py --skip-test
python milestone6/methods/lr_enhanced_ensemble.py --skip-test
python milestone6/methods/mink_pp_distributional.py --skip-test
```

Evaluate predictions:

```bash
python milestone6/evaluate.py \
  --pred milestone6/results/token_entropy_gbm_dev_predictions.csv \
  --output-dir milestone6/results
```

Compare multiple prediction files:

```bash
python milestone6/evaluate.py \
  --pred-glob "milestone6/results/*_dev_predictions.csv" \
  --output-dir milestone6/results
```

## Key Skills Demonstrated

- Privacy and security evaluation for machine learning models
- Vision-language model inference and feature extraction
- Membership inference attack design
- Token-level uncertainty and loss-distribution analysis
- Model calibration and likelihood-ratio scoring
- Gradient boosting ensembles and ranking-based score fusion
- Reproducible experiment pipelines with cached intermediate outputs
