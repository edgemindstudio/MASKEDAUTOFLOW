# maskedautoflow/sample.py

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import tensorflow as tf

from maskedautoflow.models import (
    MAF,
    MAFConfig,
    build_maf_model,
    reshape_to_images,
)


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def load_maf_from_checkpoints(
    ckpt_dir: Path,
    img_shape: Tuple[int, int, int],
    num_flows: int = 5,
    hidden_dims: Tuple[int, ...] = (128, 128),
) -> MAF:
    """
    Instantiate a MAF and load weights from best→last checkpoint.

    Raises
    ------
    FileNotFoundError if no checkpoint exists.
    """
    H, W, C = img_shape
    D = H * W * C
    model = build_maf_model(MAFConfig(IMG_SHAPE=img_shape, NUM_FLOWS=num_flows, HIDDEN_DIMS=hidden_dims))
    # build variables
    _ = model(tf.zeros((1, D), dtype=tf.float32))

    best = ckpt_dir / "MAF_best.weights.h5"
    last = ckpt_dir / "MAF_last.weights.h5"
    to_load = best if best.exists() else last
    if not to_load.exists():
        raise FileNotFoundError(f"No MAF checkpoint found under {ckpt_dir}")
    model.load_weights(str(to_load))
    print(f"[ckpt] Loaded {to_load.name}")
    return model


def sample_unconditional(
    model: MAF,
    n_total: int,
    img_shape: Tuple[int, int, int],
    seed: Optional[int] = 42,
) -> np.ndarray:
    """
    Draw unconditional samples and reshape to images in [0,1].

    Returns
    -------
    x : float32, shape (n_total, H, W, C) in [0,1]
    """
    H, W, C = img_shape
    D = H * W * C
    if seed is not None:
        tf.random.set_seed(seed)
        np.random.seed(seed)
    z = tf.random.normal(shape=(n_total, D), dtype=tf.float32, seed=seed)
    x_flat = model.inverse(z).numpy().astype(np.float32)
    x_flat = np.clip(x_flat, 0.0, 1.0)
    return reshape_to_images(x_flat, img_shape, clip=True)


def write_balanced_per_class(
    x: np.ndarray,
    num_classes: int,
    per_class: int,
    synth_dir: Path,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Evenly split unconditional samples across classes and write evaluator files.

    Files written
    -------------
    synth_dir/
      gen_class_{k}.npy
      labels_class_{k}.npy
      x_synth.npy
      y_synth.npy

    Returns
    -------
    x_synth, y_synth (one-hot)
    """
    _ensure_dir(synth_dir)
    xs, ys = [], []
    for k in range(num_classes):
        start, end = k * per_class, (k + 1) * per_class
        xk = x[start:end]
        np.save(synth_dir / f"gen_class_{k}.npy", xk)
        np.save(synth_dir / f"labels_class_{k}.npy", np.full((len(xk),), k, dtype=np.int32))
        xs.append(xk)
        y1h = np.zeros((len(xk), num_classes), dtype=np.float32)
        y1h[:, k] = 1.0
        ys.append(y1h)

    x_synth = np.concatenate(xs, axis=0).astype(np.float32)
    y_synth = np.concatenate(ys, axis=0).astype(np.float32)

    np.save(synth_dir / "x_synth.npy", x_synth)
    np.save(synth_dir / "y_synth.npy", y_synth)
    print(f"[synthesize] {x_synth.shape[0]} samples ({per_class} per class) -> {synth_dir}")
    return x_synth, y_synth


def save_preview_row_png(x: np.ndarray, out_path: Path) -> None:
    """
    Save a single-row preview grid (one image per class) to PNG.

    Args
    ----
    x: (K,H,W,C) float in [0,1]
    """
    import matplotlib.pyplot as plt

    k = x.shape[0]
    x_vis = x[..., 0] if x.shape[-1] == 1 else x
    fig, axes = plt.subplots(1, k, figsize=(1.4 * k, 1.6))
    if k == 1:
        axes = [axes]
    for i in range(k):
        axes[i].imshow(x_vis[i], cmap="gray" if x.shape[-1] == 1 else None, vmin=0.0, vmax=1.0)
        axes[i].set_axis_off()
        axes[i].set_title(f"C{i}", fontsize=9)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
