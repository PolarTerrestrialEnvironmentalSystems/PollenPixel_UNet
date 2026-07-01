# config/training.py
"""
Central place to store training-related hyperparameters so that both the
overfit diagnostics and the eventual end-to-end training loop share the same defaults.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class OverfitDefaults:
    """Settings we use for the single-tile overfit sanity check."""

    steps: int = 800
    learning_rate: float = 3e-3
    crop_size: int = 64
    lambdas = (1.0, 0.25, 0.1, 0.075, 0.15)  # CE only for the diagnostic
    label_temperature: float = 0.3
    sharpen_steps: int = 100
    harden_labels: bool = False


@dataclass(frozen=True)
class TrainingDefaults:
    """
    Placeholder for future full-training settings. Populate this as the main
    training loop comes together; keeping the structure here makes it easy to
    promote overfit-tested values into large-scale runs.
    """

    learning_rate: float = 3e-4
    tile_size: int = 256
    batch_size: int = 4
    lambdas = (1.0, 0.25, 0.1, 0.075, 0.15)  # Example: CE + mild distance regularization
    label_temperature: float = 0.3
    sharpen_steps: int = 100
    steps: int = 2000
