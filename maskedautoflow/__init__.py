# maskedautoflow/__init__.py

"""
Masked Autoregressive Flow (MAF) baseline package.

What this package provides
--------------------------
- `MAFPipeline`: a production-friendly wrapper that:
    • trains a Masked Autoregressive Flow on flattened images
    • synthesizes samples (optionally class-balanced via labels passed in)
    • writes artifacts in the same evaluator-friendly layout
- `make_pipeline(cfg)`: convenience constructor returning an `MAFPipeline`.

Design notes
------------
- We *lazily* import the implementation from `maskedautoflow.pipeline` to
  keep import time and heavy deps low unless you actually use the pipeline.
- The pipeline is designed to duck-type the `common.interfaces.GenerativePipeline`
  protocol (no hard TF dependency for the interface itself).

Typical usage
-------------
>>> from maskedautoflow import make_pipeline
>>> pipe = make_pipeline(cfg)
>>> pipe.train(x_train, y_train)
>>> x_s, y_s = pipe.synthesize()
"""

from __future__ import annotations

from importlib import import_module
from typing import Any, Dict

__all__ = ["MAFPipeline", "make_pipeline", "__version__"]
__version__ = "0.1.0"

# Keep the original import error so we can re-raise with context on access
_IMPORT_ERROR: Exception | None = None


def _load_pipeline_class():
    """
    Import and return the `MAFPipeline` class from `maskedautoflow.pipeline`.
    Done lazily to avoid importing heavy deps unless needed.
    """
    global _IMPORT_ERROR
    try:
        mod = import_module(".pipeline", __name__)
        return getattr(mod, "MAFPipeline")
    except Exception as e:
        _IMPORT_ERROR = e
        raise


def make_pipeline(cfg: Dict[str, Any]):
    """
    Convenience constructor that returns an initialized `MAFPipeline`.

    Args
    ----
    cfg : dict
        Configuration (IMG_SHAPE, NUM_CLASSES, model knobs, ARTIFACTS paths, etc.)

    Returns
    -------
    MAFPipeline
        Ready-to-use pipeline instance.
    """
    cls = _load_pipeline_class()
    return cls(cfg)


# Try eager resolution (still lazy on failure). If it fails, we expose a
# descriptor that re-raises the original error when accessed.
try:
    MAFPipeline = _load_pipeline_class()  # type: ignore[assignment]
except Exception:
    MAFPipeline = None  # type: ignore[assignment]


def __getattr__(name: str):
    """
    Provide `MAFPipeline` on demand if the eager import failed.
    Mirrors PEP 562 dynamic attribute access for modules.
    """
    if name == "MAFPipeline":
        if MAFPipeline is None:
            if _IMPORT_ERROR is not None:
                raise ImportError(
                    "Failed to import 'MAFPipeline' from 'maskedautoflow.pipeline'. "
                    "Ensure 'maskedautoflow/pipeline.py' exists and its dependencies "
                    "(e.g., TensorFlow/Keras) are installed."
                ) from _IMPORT_ERROR
            raise ImportError(
                "MAFPipeline is unavailable. Check that 'maskedautoflow/pipeline.py' is present."
            )
        return MAFPipeline
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
