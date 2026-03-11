"""
Abstract base class for Membership Inference Attack (MIA) methods.

All concrete methods must implement:
  - train(dataset)     : fit or initialise the method on training data
  - predict(texts)     : return a membership score per text (higher → more likely member)
  - save_checkpoint()  : persist state to disk
  - load_checkpoint()  : restore state from disk
"""

from abc import ABC, abstractmethod
from typing import List


class MIAMethod(ABC):

    def __init__(self, checkpoint_dir: str = "checkpoints"):
        self.checkpoint_dir = checkpoint_dir

    @property
    @abstractmethod
    def name(self) -> str:
        """Short human-readable identifier, e.g. 'loss', 'zlib', 'mink'."""

    @abstractmethod
    def train(self, texts: List[str], labels: List[int]) -> None:
        """
        Fit or initialise the method.

        For unsupervised methods (e.g. loss, zlib) this can be a no-op.
        For supervised methods this is where model training happens.

        Args:
            texts:  List of text samples.
            labels: Corresponding membership labels (1 = member, 0 = non-member).
        """

    @abstractmethod
    def predict(self, texts: List[str]) -> List[float]:
        """
        Return a membership score for each text.

        Higher scores indicate the text is more likely to be a training member.

        Args:
            texts: List of text samples to score.

        Returns:
            List of float scores, one per input text.
        """

    @abstractmethod
    def save_checkpoint(self) -> None:
        """Persist the method's state to self.checkpoint_dir."""

    @abstractmethod
    def load_checkpoint(self) -> None:
        """Restore the method's state from self.checkpoint_dir."""
