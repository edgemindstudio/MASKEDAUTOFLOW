# maskedautoflow/train.py

# =============================================================================
# Training utilities for the Masked Autoregressive Flow (MAF).
#
# Highlights
# ----------
# - Keras 3–compatible weight saving (no `save_format=`).
# - Optional dequantization noise (helps continuous likelihoods on near-binary data).
# - Clean tf.data input pipeline (float32 in [0,1], flattened to (N, D)).
# - Early stopping, gradient clipping, TensorBoard summaries.
# =============================================================================

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Dict, Any

import numpy as np
import tensorflow as tf

from maskedautoflow.models import (
    MAF,
    MAFConfig,
    build_maf_model,
    flatten_images,
)

__all__ = [
    "TrainConfig",
    "build_datasets",
    "build_model",
    "train_maf_model",
]


# ---------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------
@dataclass
class TrainConfig:
    # Data / shapes
    IMG_SHAPE: Tuple[int, int, int] = (40, 40, 1)

    # Loader / batching
    BATCH_SIZE: int = 256

    # Optimization
    EPOCHS: int = 50
    LR: float = 2e-4
    PATIENCE: int = 10
    CLIP_GRAD: float = 1.0
    SEED: int = 42

    # Model
    NUM_FLOWS: int = 5
    HIDDEN_DIMS: Tuple[int, ...] = (128, 128)

    # Data smoothing for continuous likelihoods (recommended for 0/1-ish inputs)
    DEQUANT_NOISE: bool = True
    DEQUANT_EPS: float = 1.0 / 256.0  # uniform noise U(0, eps)


# ---------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------
def _to_float01(x: np.ndarray) -> np.ndarray:
    """
    Cast to float32 and map byte-like inputs to [0,1].
    """
    x = x.astype("float32", copy=False)
    if x.max() > 1.5:  # looks like 0..255
        x = x / 255.0
    return np.clip(x, 0.0, 1.0)


def build_datasets(
    x_train: np.ndarray,
    x_val: np.ndarray,
    cfg: TrainConfig,
    *,
    shuffle: bool = True,
) -> Tuple[tf.data.Dataset, tf.data.Dataset]:
    """
    Turn HWC (or flat) numpy arrays into flattened float32 tf.data pipelines.
    Labels are ignored (unconditional density estimation).

    Returns
    -------
    train_ds, val_ds : tf.data.Dataset
        Datasets yielding tensors of shape (B, D) in [0,1].
    """
    H, W, C = cfg.IMG_SHAPE

    # Convert to [0,1] in HWC if needed (leave flat arrays as-is)
    Xtr = _to_float01(x_train)
    Xva = _to_float01(x_val)

    # Optional dequantization noise (before flattening)
    if cfg.DEQUANT_NOISE and cfg.DEQUANT_EPS > 0.0:
        rng = np.random.default_rng(cfg.SEED)
        Xtr = np.clip(Xtr + rng.uniform(0.0, cfg.DEQUANT_EPS, size=Xtr.shape).astype("float32"), 1e-6, 1.0 - 1e-6)
        Xva = np.clip(Xva + rng.uniform(0.0, cfg.DEQUANT_EPS, size=Xva.shape).astype("float32"), 1e-6, 1.0 - 1e-6)

    # Flatten to (N, D)
    Xtr = flatten_images(Xtr, (H, W, C), assume_01=True, clip=True)
    Xva = flatten_images(Xva, (H, W, C), assume_01=True, clip=True)

    def _make(x: np.ndarray, do_shuffle: bool) -> tf.data.Dataset:
        ds = tf.data.Dataset.from_tensor_slices(x.astype("float32", copy=False))
        if do_shuffle:
            ds = ds.shuffle(
                buffer_size=min(10_000, x.shape[0]),
                seed=cfg.SEED,
                reshuffle_each_iteration=True,
            )
        return ds.batch(cfg.BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    return _make(Xtr, shuffle), _make(Xva, False)


# ---------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------
def build_model(cfg: TrainConfig) -> MAF:
    """
    Instantiate a MAF and create variables under the current strategy/device.
    """
    model = build_maf_model(
        MAFConfig(IMG_SHAPE=cfg.IMG_SHAPE, NUM_FLOWS=cfg.NUM_FLOWS, HIDDEN_DIMS=cfg.HIDDEN_DIMS)
    )
    H, W, C = cfg.IMG_SHAPE
    D = H * W * C
    _ = model(tf.zeros((1, D), dtype=tf.float32))  # build variables
    return model


# ---------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------
def train_maf_model(
    model: MAF,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    *,
    cfg: TrainConfig,
    ckpt_dir: Path,
    writer: Optional[tf.summary.SummaryWriter] = None,
    log_cb: Optional[callable] = None,
) -> Dict[str, Any]:
    """
    Train a MAF using negative log-likelihood with early stopping.

    Returns
    -------
    summary: dict with keys:
      - best_path, last_path (str)
      - best_val (float)
      - epochs_run (int)
    """
    # Seeding (TF & Python RNGs used under the hood)
    tf.keras.utils.set_random_seed(cfg.SEED)

    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / "MAF_best.weights.h5"
    last_path = ckpt_dir / "MAF_last.weights.h5"

    opt = tf.keras.optimizers.Adam(learning_rate=cfg.LR)

    @tf.function(reduce_retracing=True)
    def train_step(x: tf.Tensor) -> tf.Tensor:
        with tf.GradientTape() as tape:
            nll = -tf.reduce_mean(model.log_prob(x))  # scalar
        grads = tape.gradient(nll, model.trainable_variables)
        grads, _ = tf.clip_by_global_norm(grads, cfg.CLIP_GRAD)
        opt.apply_gradients(zip(grads, model.trainable_variables))
        return nll

    @tf.function(reduce_retracing=True)
    def val_step(x: tf.Tensor) -> tf.Tensor:
        return -tf.reduce_mean(model.log_prob(x))

    def _log(stage: str, msg: str) -> None:
        if log_cb:
            try:
                log_cb(stage, msg)
                return
            except Exception:
                pass
        print(f"[{stage}] {msg}")

    best_val = float("inf")
    patience = 0
    epochs_run = 0

    for epoch in range(1, cfg.EPOCHS + 1):
        epochs_run = epoch
        tr_metric = tf.keras.metrics.Mean()
        va_metric = tf.keras.metrics.Mean()

        # ---- Train ----
        for xb in train_ds:
            tr_metric.update_state(train_step(xb))

        # ---- Validate ----
        for xb in val_ds:
            va_metric.update_state(val_step(xb))

        tr = float(tr_metric.result().numpy())
        va = float(va_metric.result().numpy())

        if writer is not None:
            with writer.as_default():
                tf.summary.scalar("Loss/Train_NLL", tr, step=epoch)
                tf.summary.scalar("Loss/Val_NLL", va, step=epoch)

        _log("train", f"epoch {epoch:03d}: train_nll={tr:.4f} | val_nll={va:.4f}")

        # Save "last" each epoch (Keras 3: extension selects format; no `save_format=`)
        model.save_weights(str(last_path), overwrite=True)

        # Early stopping on best validation NLL
        if va < best_val - 1e-6:
            best_val = va
            patience = 0
            model.save_weights(str(best_path), overwrite=True)
            _log("ckpt", f"Saved {best_path.name}")
        else:
            patience += 1
            _log("train", f"patience {patience}/{cfg.PATIENCE}")
            if patience >= cfg.PATIENCE:
                _log("train", "early stopping.")
                break

    (ckpt_dir / "MAF_LAST_OK").write_text("ok", encoding="utf-8")

    return {
        "best_path": str(best_path),
        "last_path": str(last_path),
        "best_val": best_val,
        "epochs_run": epochs_run,
    }
