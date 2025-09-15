# common/interfaces.py

# =============================================================================
# Shared type aliases and a minimal protocol for generative pipelines
# (GMM, RBM, Flow, etc.). Pipelines are free to ignore optional methods,
# but should keep names/signatures for easy orchestration.
# =============================================================================

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Protocol, Tuple, runtime_checkable, TypedDict

import numpy as np


# ---------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------
Array = np.ndarray
"""Generic NumPy array alias used throughout the project."""

Labels = np.ndarray
"""
Labels stored as:
  - one-hot float32 array of shape (N, K), or
  - integer array of shape (N,), values in [0, K-1].
"""

LogFn = Callable[[str, str], None]
"""Logger callback signature: `(stage, message) -> None`."""


# ---------------------------------------------------------------------
# Small containers
# ---------------------------------------------------------------------
@dataclass
class SynthBatch:
    """
    Container for synthesized data (kept simple for NumPy-based pipelines).

    Attributes
    ----------
    x : Array
        Synthetic images in [0, 1], shape (N, H, W, C), dtype float32.
    y : Labels
        One-hot labels, shape (N, K), dtype float32.
    """
    x: Array
    y: Labels


class TrainBundle(TypedDict, total=False):
    """
    Lightweight, optional return type from `pipeline.train(...)`.

    Keys
    ----
    input_dim : int
        Flattened dimensionality D = H * W * C.
    best : str | None
        Path to the best checkpoint (if saved).
    """
    input_dim: int
    best: Optional[str]


# ---------------------------------------------------------------------
# Pipeline protocol (duck-typed)
# ---------------------------------------------------------------------
@runtime_checkable
class GenerativePipeline(Protocol):
    """
    Minimal interface shared by our generators (GMM, RBM, MAF, ...).

    Notes
    -----
    - Implementers may ignore methods marked 'optional'.
    - Unconditional models may disregard `y_*` arguments; keep them in the
      signature for API parity with class-conditional pipelines.
    """

    # Common configurable knob (optional, but widely used by orchestrators)
    samples_per_class: int

    def __init__(self, cfg: Dict[str, Any]) -> None:  # pragma: no cover - typing only
        ...

    # --- training / fitting ---
    def train(
        self,
        x_train: Array,   # (N,H,W,C) in [0,1] or (N,D) float32
        y_train: Labels,  # one-hot (N,K) or int (N,)
        *,
        save_checkpoints: bool = True,
    ) -> TrainBundle:
        """
        Fit the model and return an implementation-defined 'bundle' containing
        minimal metadata useful for later stages (e.g., input_dim, best ckpt).
        """
        ...

    # Optional sugar; some pipelines expose `fit` in addition to `train`.
    def fit(self, *args, **kwargs) -> TrainBundle:  # pragma: no cover - optional
        ...

    # --- synthesis ---
    def synthesize(self) -> Tuple[Array, Labels]:
        """
        Produce a synthetic dataset (usually class-balanced).

        Returns
        -------
        x_synth : Array
            float32 images in [0,1], shape (N, H, W, C).
        y_synth : Labels
            float32 one-hot labels, shape (N, K).
        """
        ...

    # --- checkpoint helpers (optional) ---
    def load_latest(self) -> Optional[Any]:  # pragma: no cover - optional
        """Load latest/best checkpoint if available."""
        ...

    def save(self, *args, **kwargs) -> None:  # pragma: no cover - optional
        """Persist model state (format is implementation-defined)."""
        ...


__all__ = [
    "Array",
    "Labels",
    "LogFn",
    "SynthBatch",
    "TrainBundle",
    "GenerativePipeline",
]
