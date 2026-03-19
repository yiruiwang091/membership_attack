"""Window-based calibrated membership inference method.

This method follows the MIAMethod API and
uses the same target/reference model setting as the likelihood-ratio
baseline, but augments it with localized window-based features inspired by
recent work on window-based comparison attacks.

1. Compute per-token negative log-likelihoods under:
   - the fine-tuned target model
   - the pre-trained base/reference model
2. Form a per-token delta sequence:
      delta_t = loss_ref_t - loss_target_t
   Positive deltas indicate the fine-tuned model fits that token better.
3. Extract both global and localized features from the delta sequence:
   - global mean/median/std
   - top-k token improvements
   - fraction of positive deltas
   - sliding-window sign ratios and peak window improvements
4. Fit a lightweight logistic regression attack model on the labeled
   training split.

Compared with a raw likelihood-ratio score, this keeps the strong global
signal while also letting the attack focus on concentrated memorization-like
spikes within a note.
"""

from __future__ import annotations

import os
import pickle
import sys
import zlib
from dataclasses import dataclass
from typing import Iterable, List, Sequence

import numpy as np
import torch
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from milestone2.base_method import MIAMethod
except ImportError:  # package-relative fallback
    try:
        from ..base_method import MIAMethod
    except ImportError:  # local fallback for standalone use
        from base_method import MIAMethod


@dataclass
class _ModelConfig:
    target_model_name: str = "UBC-SLIME/colx_531_smollm2-360m"
    reference_model_name: str = "HuggingFaceTB/SmolLM2-360M"
    max_length: int = 1024
    model_batch_size: int = 16
    window_sizes: tuple = (4, 8, 16, 32)
    random_state: int = 42


class WindowedCalibratedMethod(MIAMethod):
    """Supervised window-based attack using target/reference token losses."""

    def __init__(
        self,
        checkpoint_dir: str = "checkpoints",
        target_model_name: str = "UBC-SLIME/colx_531_smollm2-360m",
        reference_model_name: str = "HuggingFaceTB/SmolLM2-360M",
        max_length: int = 1024,
        model_batch_size: int = 16,
        window_sizes: Sequence[int] = (4, 8, 16, 32),
        random_state: int = 42,
    ):
        super().__init__(checkpoint_dir=os.path.join(checkpoint_dir, "windowed_calibrated"))
        self.cfg = _ModelConfig(
            target_model_name=target_model_name,
            reference_model_name=reference_model_name,
            max_length=max_length,
            model_batch_size=model_batch_size,
            window_sizes=tuple(window_sizes),
            random_state=random_state,
        )

        self.device = self._pick_device()
        self.tokenizer = None
        self.target_model = None
        self.reference_model = None

        self.classifier: Pipeline | None = None
        self.feature_names = self._build_feature_names()

    @property
    def name(self) -> str:
        return "windowed_calibrated"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def train(self, texts: List[str], labels: List[int]) -> None:
        X = self._extract_features(texts)
        y = np.asarray(labels, dtype=np.int64)

        print("Fitting logistic regression classifier ...", flush=True)
        self.classifier = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=1.0,
                        max_iter=2000,
                        solver="lbfgs",
                        random_state=self.cfg.random_state,
                    ),
                ),
            ]
        )
        self.classifier.fit(X, y)
        print("Classifier fitted.", flush=True)

    def predict(self, texts: List[str]) -> List[float]:
        if self.classifier is None:
            raise RuntimeError("Classifier not loaded. Call train() or load_checkpoint() first.")
        X = self._extract_features(texts)
        scores = self.classifier.decision_function(X)
        return scores.astype(float).tolist()

    def save_checkpoint(self) -> None:
        if self.classifier is None:
            raise RuntimeError("Nothing to save. Call train() first.")
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        payload = {
            "cfg": self.cfg,
            "feature_names": self.feature_names,
            "classifier": self.classifier,
        }
        path = os.path.join(self.checkpoint_dir, "windowed_calibrated.pkl")
        with open(path, "wb") as f:
            pickle.dump(payload, f)
        print(f"Checkpoint saved to {path}", flush=True)

    def load_checkpoint(self) -> None:
        ckpt_path = os.path.join(self.checkpoint_dir, "windowed_calibrated.pkl")
        with open(ckpt_path, "rb") as f:
            payload = pickle.load(f)
        self.cfg = payload["cfg"]
        self.feature_names = payload["feature_names"]
        self.classifier = payload["classifier"]

        # Validate that loaded checkpoint matches current feature config
        expected_names = self._build_feature_names()
        if len(self.feature_names) != len(expected_names):
            print(
                f"WARNING: checkpoint has {len(self.feature_names)} features "
                f"but current config expects {len(expected_names)}. "
                f"Using checkpoint config.",
                file=sys.stderr,
                flush=True,
            )
        print(f"Checkpoint loaded from {ckpt_path}", flush=True)

    # ------------------------------------------------------------------
    # Model helpers
    # ------------------------------------------------------------------
    def _pick_device(self) -> torch.device:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def _ensure_models(self) -> None:
        if self.tokenizer is not None and self.target_model is not None and self.reference_model is not None:
            return

        with tqdm(total=3, desc="Loading models", unit="model") as pbar:
            pbar.set_description(f"Loading tokenizer ({self.cfg.reference_model_name})")
            self.tokenizer = AutoTokenizer.from_pretrained(self.cfg.reference_model_name)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            pbar.update(1)

            # Use dtype (not the deprecated torch_dtype) and pick float16 only on CUDA
            model_dtype = torch.float16 if self.device.type == "cuda" else torch.float32

            pbar.set_description(f"Loading target model ({self.cfg.target_model_name})")
            self.target_model = AutoModelForCausalLM.from_pretrained(
                self.cfg.target_model_name,
                dtype=model_dtype,
                low_cpu_mem_usage=True,
            ).to(self.device)
            pbar.update(1)

            pbar.set_description(f"Loading reference model ({self.cfg.reference_model_name})")
            self.reference_model = AutoModelForCausalLM.from_pretrained(
                self.cfg.reference_model_name,
                dtype=model_dtype,
                low_cpu_mem_usage=True,
            ).to(self.device)
            pbar.update(1)

        if self.target_model.config.pad_token_id is None:
            self.target_model.config.pad_token_id = self.tokenizer.pad_token_id
        if self.reference_model.config.pad_token_id is None:
            self.reference_model.config.pad_token_id = self.tokenizer.pad_token_id

        self.target_model.eval()
        self.reference_model.eval()
        print(f"Models loaded on {self.device}.", flush=True)

    def _release_models(self) -> None:
        """Free GPU/CPU memory occupied by the LMs."""
        self.target_model = None
        self.reference_model = None
        self.tokenizer = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Feature extraction
    # ------------------------------------------------------------------
    def _extract_features(self, texts: Sequence[str]) -> np.ndarray:
        self._ensure_models()
        rows = []
        total = len(texts)
        n_batches = (total + self.cfg.model_batch_size - 1) // self.cfg.model_batch_size
        with tqdm(total=total, desc="Extracting features", unit="text") as pbar:
            for batch in self._batched(texts, self.cfg.model_batch_size):
                enc = self.tokenizer(
                    list(batch),
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.cfg.max_length,
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}

                target_losses = self._per_token_losses(self.target_model, enc)
                reference_losses = self._per_token_losses(self.reference_model, enc)

                for text, tgt, ref in zip(batch, target_losses, reference_losses):
                    rows.append(self._build_features_for_text(text, tgt, ref))

                pbar.update(len(batch))

        return np.asarray(rows, dtype=np.float32)

    def _per_token_losses(self, model, encodings) -> List[np.ndarray]:
        with torch.no_grad():
            outputs = model(**encodings)
            logits = outputs.logits

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = encodings["input_ids"][:, 1:].contiguous()
        shift_mask = encodings["attention_mask"][:, 1:].contiguous().bool()

        vocab_size = shift_logits.size(-1)
        per_token = torch.nn.functional.cross_entropy(
            shift_logits.view(-1, vocab_size),
            shift_labels.view(-1),
            reduction="none",
        ).view(shift_labels.size())

        results: List[np.ndarray] = []
        for losses_i, mask_i in zip(per_token, shift_mask):
            valid = losses_i[mask_i]
            results.append(valid.detach().float().cpu().numpy())
        return results

    def _build_features_for_text(self, text: str, target_losses: np.ndarray, reference_losses: np.ndarray) -> np.ndarray:
        if len(target_losses) == 0 or len(reference_losses) == 0:
            return np.zeros(len(self.feature_names), dtype=np.float32)

        # --- FIX: ensure both arrays have the same length ---
        min_len = min(len(target_losses), len(reference_losses))
        target_losses = target_losses[:min_len]
        reference_losses = reference_losses[:min_len]

        delta = reference_losses - target_losses
        tgt_mean = float(target_losses.mean())
        ref_mean = float(reference_losses.mean())
        token_len = int(len(delta))
        char_len = max(len(text), 1)
        word_len = max(len(text.split()), 1)
        compressed_len = len(zlib.compress(text.encode("utf-8")))
        compression_ratio = compressed_len / char_len

        features = [
            float(delta.mean()),
            float(np.median(delta)),
            float(delta.std()) if len(delta) > 1 else 0.0,
            float((delta > 0).mean()),
            float(np.max(delta)),
            float(np.min(delta)),
            self._mean_top_fraction(delta, 0.10),
            self._mean_top_fraction(delta, 0.05),
            tgt_mean,
            ref_mean,
            float(target_losses.std()) if len(target_losses) > 1 else 0.0,
            float(reference_losses.std()) if len(reference_losses) > 1 else 0.0,
            ref_mean / max(tgt_mean, 1e-6),
            float(np.log1p(token_len)),
            float(np.log1p(word_len)),
            float(np.log1p(char_len)),
            float(compression_ratio),
        ]

        for w in self.cfg.window_sizes:
            sign_ratio, max_window_mean = self._window_stats(delta, w)
            features.extend([sign_ratio, max_window_mean])

        return np.asarray(features, dtype=np.float32)

    def _window_stats(self, delta: np.ndarray, window_size: int) -> tuple[float, float]:
        n = len(delta)
        if n == 0:
            return 0.0, 0.0
        w = min(window_size, n)
        if w < 1:
            return 0.0, 0.0
        kernel = np.ones(w, dtype=np.float32)
        window_sums = np.convolve(delta, kernel, mode="valid")
        if len(window_sums) == 0:
            return 0.0, 0.0
        sign_ratio = float((window_sums > 0).mean())
        max_window_mean = float(window_sums.max() / w)
        return sign_ratio, max_window_mean

    @staticmethod
    def _mean_top_fraction(values: np.ndarray, fraction: float) -> float:
        if len(values) == 0:
            return 0.0
        k = max(1, int(np.ceil(len(values) * fraction)))
        topk = np.partition(values, -k)[-k:]
        return float(topk.mean())

    def _build_feature_names(self) -> List[str]:
        names = [
            "delta_mean",
            "delta_median",
            "delta_std",
            "delta_positive_fraction",
            "delta_max",
            "delta_min",
            "delta_top10_mean",
            "delta_top5_mean",
            "target_loss_mean",
            "reference_loss_mean",
            "target_loss_std",
            "reference_loss_std",
            "loss_ratio_mean",
            "log_token_len",
            "log_word_len",
            "log_char_len",
            "zlib_ratio",
        ]
        for w in self.cfg.window_sizes:
            names.extend([f"window_sign_ratio_{w}", f"window_max_mean_{w}"])
        return names

    @staticmethod
    def _batched(items: Sequence[str], batch_size: int) -> Iterable[Sequence[str]]:
        for i in range(0, len(items), batch_size):
            yield items[i : i + batch_size]
