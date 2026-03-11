"""
Method #2 — Likelihood ratio / reference model comparison.

Score = loss_base(x) - loss_finetuned(x)

Intuition: if text x was in the fine-tuned model's training data, the finetuned
model will assign it a lower loss than the base (unfinetuned) model.  The gap
Δloss = loss_base - loss_finetuned is therefore a natural membership signal:
larger positive Δ → more likely member.

Models used:
  finetuned : UBC-SLIME/colx_531_smollm2-360m   (trained on member data)
  base      : HuggingFaceTB/SmolLM2-360M         (original pretrained weights)

Reference: Carlini et al. "Membership Inference Attacks From First Principles" (2022)
"""

import os
import torch
from typing import List
from transformers import AutoModelForCausalLM, AutoTokenizer

from milestone2.base_method import MIAMethod


class LikelihoodRatioMethod(MIAMethod):

    FINETUNED_MODEL_ID = "UBC-SLIME/colx_531_smollm2-360m"
    BASE_MODEL_ID      = "HuggingFaceTB/SmolLM2-360M"
    TOKENIZER_ID       = "HuggingFaceTB/SmolLM2-360M"

    def __init__(self, checkpoint_dir: str = "checkpoints/likelihood_ratio"):
        super().__init__(checkpoint_dir)
        self.device          = "cuda" if torch.cuda.is_available() else "cpu"
        self.finetuned_model = None
        self.base_model      = None
        self.tokenizer       = None

    @property
    def name(self) -> str:
        return "likelihood_ratio"

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def train(self, texts: List[str], labels: List[int]) -> None:
        """Load both models — no additional training required."""
        self.tokenizer = AutoTokenizer.from_pretrained(self.TOKENIZER_ID)

        print("  Loading finetuned model …")
        self.finetuned_model = (
            AutoModelForCausalLM.from_pretrained(self.FINETUNED_MODEL_ID).to(self.device)
        )
        self.finetuned_model.eval()

        print("  Loading base model …")
        self.base_model = (
            AutoModelForCausalLM.from_pretrained(self.BASE_MODEL_ID).to(self.device)
        )
        self.base_model.eval()

    def predict(self, texts: List[str]) -> List[float]:
        if self.finetuned_model is None or self.base_model is None:
            raise RuntimeError("Call train() or load_checkpoint() before predict().")
        return [self._score_one(t) for t in texts]

    def save_checkpoint(self) -> None:
        ft_dir   = os.path.join(self.checkpoint_dir, "finetuned")
        base_dir = os.path.join(self.checkpoint_dir, "base")
        os.makedirs(ft_dir,   exist_ok=True)
        os.makedirs(base_dir, exist_ok=True)
        self.finetuned_model.save_pretrained(ft_dir)
        self.base_model.save_pretrained(base_dir)
        self.tokenizer.save_pretrained(ft_dir)

    def load_checkpoint(self) -> None:
        ft_dir   = os.path.join(self.checkpoint_dir, "finetuned")
        base_dir = os.path.join(self.checkpoint_dir, "base")
        self.tokenizer = AutoTokenizer.from_pretrained(ft_dir)
        self.finetuned_model = (
            AutoModelForCausalLM.from_pretrained(ft_dir).to(self.device)
        )
        self.finetuned_model.eval()
        self.base_model = (
            AutoModelForCausalLM.from_pretrained(base_dir).to(self.device)
        )
        self.base_model.eval()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _loss(self, model, text: str) -> float:
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = model(**inputs, labels=inputs["input_ids"])
        return outputs.loss.item()

    def _score_one(self, text: str) -> float:
        loss_base      = self._loss(self.base_model,      text)
        loss_finetuned = self._loss(self.finetuned_model, text)
        return loss_base - loss_finetuned   # positive → finetuned knows it better
