"""
Method #1 — Zlib / compression baseline.

Scoring modes controlled by `mode`:
  "zlib"       : score = -len(zlib(text)) / len(text)
                 Pure compression ratio — no model needed.
  "combined"   : score = -loss / zlib_ratio
                 Normalise model loss by compression entropy so that texts
                 that are simply repetitive don't dominate the signal.

Reference:
Carlini et al. "Extracting Training Data from Large Language Models" (2021)
"""

import os
import zlib
import pickle
from typing import List, Literal, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from milestone2.base_method import MIAMethod


class ZlibMethod(MIAMethod):
    MODEL_ID = "UBC-SLIME/colx_531_smollm2-360m"
    TOKENIZER_ID = "HuggingFaceTB/SmolLM2-360M"

    def __init__(
        self,
        mode: Literal["zlib", "combined"] = "zlib",
        checkpoint_dir: str = "milestone2/checkpoints/zlib",
    ):
        super().__init__(checkpoint_dir)
        self.mode = mode
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model: Optional[AutoModelForCausalLM] = None
        self.tokenizer: Optional[AutoTokenizer] = None

    @property
    def name(self) -> str:
        return "zlib" if self.mode == "zlib" else "zlib_combined"

    # ------------------------------------------------------------------
    # Required API
    # ------------------------------------------------------------------

    def train(self, texts: List[str], labels: List[int]) -> None:
        """
        For zlib mode, no training is required.
        For combined mode, load the pretrained causal LM.
        """
        if self.mode == "combined":
            self.tokenizer = AutoTokenizer.from_pretrained(self.TOKENIZER_ID)
            self.model = AutoModelForCausalLM.from_pretrained(self.MODEL_ID).to(self.device)
            self.model.eval()

    def predict(self, texts: List[str]) -> List[float]:
        """
        Return a membership score for each input text.
        Higher scores indicate the text is more likely to be a member.
        """
        return [self._score_one(text) for text in texts]

    def save_checkpoint(self) -> None:
        """
        Save method configuration.
        In combined mode, also save model/tokenizer files.
        """
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        with open(os.path.join(self.checkpoint_dir, "config.pkl"), "wb") as f:
            pickle.dump({"mode": self.mode}, f)

        if self.mode == "combined" and self.model is not None and self.tokenizer is not None:
            self.model.save_pretrained(self.checkpoint_dir)
            self.tokenizer.save_pretrained(self.checkpoint_dir)

    def load_checkpoint(self) -> None:
        """
        Load method configuration.
        In combined mode, also reload model/tokenizer files.
        """
        config_path = os.path.join(self.checkpoint_dir, "config.pkl")
        if os.path.exists(config_path):
            with open(config_path, "rb") as f:
                config = pickle.load(f)
            self.mode = config.get("mode", "zlib")

        if self.mode == "combined":
            self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint_dir)
            self.model = AutoModelForCausalLM.from_pretrained(self.checkpoint_dir).to(self.device)
            self.model.eval()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_text(text) -> str:
        """
        Convert input to a safe string.
        """
        if text is None:
            return ""
        if not isinstance(text, str):
            text = str(text)
        return text

    @staticmethod
    def _zlib_ratio(text: str) -> float:
        """
        Compression ratio = compressed byte length / original byte length.
        """
        text = ZlibMethod._normalize_text(text)
        raw = text.encode("utf-8")

        if len(raw) == 0:
            return 0.0

        compressed = zlib.compress(raw)
        return len(compressed) / (len(raw) + 1e-8)

    def _model_loss(self, text: str) -> float:
        """
        Compute autoregressive LM loss for one text.
        Used only in combined mode.
        """
        if self.model is None or self.tokenizer is None:
            raise ValueError(
                "Model/tokenizer not loaded. Call train() or load_checkpoint() first."
            )

        text = self._normalize_text(text)

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs, labels=inputs["input_ids"])

        return float(outputs.loss.item())

    def _score_one(self, text: str) -> float:
        """
        Compute one membership score.
        Higher score => more likely to be a member.
        """
        ratio = self._zlib_ratio(text)

        if self.mode == "zlib":
            # Lower compression ratio means more compressible.
            # Negate it so that more "member-like" samples get higher scores.
            return -ratio

        loss = self._model_loss(text)
        return -loss / (ratio + 1e-8)