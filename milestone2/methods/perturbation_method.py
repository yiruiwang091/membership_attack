"""
Membership-inference attack based on perturbation stability.

This implements `PerturbationMethod`, a no-training membership-inference
baseline for causal language models. For each input text, the method computes
its average token-level negative log-likelihood under the target model, applies
several meaning-preserving surface perturbations to create neighboring texts,
and scores the example as:

    mean_loss(perturbed_neighbors) - loss(original_text)

Higher scores indicate that the original text is more stable under perturbation,
which is treated as stronger evidence that the text was seen during training.

TThe implementation loads the causal LM from `MODEL_ID` and a compatible
tokenizer from `TOKENIZER_ID`, evaluates texts in batches, truncates inputs to the model context window, and stores a
small JSON checkpoint containing method metadata rather than model weights.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import string
from typing import Callable, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from milestone2.base_method import MIAMethod


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()



def _drop_punct(text: str) -> str:
    return re.sub(rf"[{re.escape(string.punctuation)}]", "", text)



def _lowercase(text: str) -> str:
    return text.lower()



def _rng_for_text(text: str, salt: str) -> np.random.Generator:
    digest = hashlib.md5(f"{salt}::{text}".encode("utf-8")).hexdigest()
    seed = int(digest[:8], 16)
    return np.random.default_rng(seed)



def _delete_random_words(text: str, ratio: float = 0.1) -> str:
    words = text.split()
    if len(words) <= 3:
        return text
    rng = _rng_for_text(text, f"delete-{ratio}")
    keep_mask = rng.random(len(words)) >= ratio
    if not keep_mask.any():
        keep_mask[rng.integers(0, len(words))] = True
    kept = [word for word, keep in zip(words, keep_mask) if keep]
    return " ".join(kept)



def _delete_random_span(text: str, ratio: float = 0.15) -> str:
    words = text.split()
    n_words = len(words)
    if n_words <= 6:
        return text
    span_len = max(1, int(round(n_words * ratio)))
    span_len = min(span_len, max(1, n_words - 1))
    rng = _rng_for_text(text, f"span-{ratio}")
    start = int(rng.integers(0, n_words - span_len + 1))
    perturbed = words[:start] + words[start + span_len :]
    return " ".join(perturbed) if perturbed else text


NEIGHBOR_FNS: List[Callable[[str], str]] = [
    _normalize_whitespace,
    _drop_punct,
    _lowercase,
    _delete_random_words,
    _delete_random_span,
]


class PerturbationMethod(MIAMethod):
    MODEL_ID = "UBC-SLIME/colx_531_smollm2-360m"
    TOKENIZER_ID = "HuggingFaceTB/SmolLM2-360M"

    def __init__(self, checkpoint_dir: str = "checkpoints/perturbation", internal_batch_size: int = 4):
        super().__init__(checkpoint_dir)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.internal_batch_size = internal_batch_size
        self.model = None
        self.tokenizer = None
        self.max_length = None

    @property
    def name(self) -> str:
        return "perturbation"

    def train(self, texts: List[str], labels: List[int]) -> None:
        self._load_model()

    def predict(self, texts: List[str]) -> List[float]:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Call train() or load_checkpoint() before predict().")

        all_scores: List[float] = []
        for start in range(0, len(texts), self.internal_batch_size):
            batch = list(texts[start : start + self.internal_batch_size])
            original_losses = self._batch_losses(batch)

            neighbor_matrix = []
            for fn in NEIGHBOR_FNS:
                neighbor_texts = [fn(text) for text in batch]
                neighbor_matrix.append(self._batch_losses(neighbor_texts))

            mean_neighbor_loss = np.mean(np.stack(neighbor_matrix, axis=0), axis=0)
            scores = mean_neighbor_loss - original_losses
            all_scores.extend(scores.astype(float).tolist())

        return all_scores

    def save_checkpoint(self) -> None:
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        metadata = {
            "method": self.name,
            "model_id": self.MODEL_ID,
            "internal_batch_size": self.internal_batch_size,
            "max_length": self.max_length,
        }
        with open(os.path.join(self.checkpoint_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

    def load_checkpoint(self) -> None:
        config_path = os.path.join(self.checkpoint_dir, "config.json")
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Missing checkpoint config: {config_path}")
        with open(config_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        self.internal_batch_size = int(metadata.get("internal_batch_size", self.internal_batch_size))
        self._load_model(model_id=metadata.get("model_id", self.MODEL_ID))

    def _load_model(self, model_id: str | None = None) -> None:
        model_id = model_id or self.MODEL_ID
        dtype = torch.float16 if self.device == "cuda" else torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(self.TOKENIZER_ID, use_fast=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
        self.model.to(self.device)
        self.model.eval()

        model_ctx = getattr(self.model.config, "max_position_embeddings", None)
        tok_ctx = getattr(self.tokenizer, "model_max_length", None)
        if tok_ctx is None or tok_ctx > 100000:
            tok_ctx = model_ctx
        self.max_length = min(v for v in [model_ctx, tok_ctx] if v is not None)

    def _batch_losses(self, texts: Sequence[str]) -> np.ndarray:
        enc = self.tokenizer(
            list(texts),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}

        with torch.no_grad():
            logits = self.model(**enc).logits

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = enc["input_ids"][:, 1:].contiguous()
        shift_mask = enc["attention_mask"][:, 1:].contiguous().float()

        token_losses = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="none",
        ).view(shift_labels.size())

        seq_losses = (token_losses * shift_mask).sum(dim=1) / shift_mask.sum(dim=1).clamp_min(1.0)
        return seq_losses.detach().cpu().numpy()
