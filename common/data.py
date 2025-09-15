# common/data.py

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
import tensorflow as tf

__all__ = [
    "set_seed",
    "one_hot",
    "to_01_hwc",
    "load_dataset_npy",
    "make_tf_datasets",
    "flatten_images",
    "reshape_to_images",
]


# ---------------------------------------------------------------------
# Basic utilities
# ---------------------------------------------------------------------
def set_seed(seed: int = 42) -> None:
    """Set NumPy / TensorFlow RNG seeds for reproducibility."""
    np.random.seed(seed)
    tf.random.set_seed(seed)


def one_hot(y: np.ndarray, num_classes: int) -> np.ndarray:
    """Return one-hot labels of shape (N, K) in float32."""
    if y.ndim == 2 and y.shape[1] == num_classes:
        return y.astype("float32", copy=False)
    return tf.keras.utils.to_categorical(y.astype(int, copy=False), num_classes).astype("float32")


def to_01_hwc(
    x: np.ndarray,
    img_shape: Tuple[int, int, int],
    add_dequant: bool = False,
    dequant_eps: float = 1.0 / 512.0,
) -> np.ndarray:
    """
    Ensure image array is float32 in [0,1] with channels-last HWC shape.

    If add_dequant=True, add tiny uniform noise and clamp to (0,1) — this is
    often helpful for flow models that struggle with exact 0/1 boundaries.
    """
    H, W, C = img_shape
    x = x.astype("float32", copy=False)
    if x.max() > 1.5:  # assume 0..255
        x = x / 255.0
    x = x.reshape((-1, H, W, C))
    if add_dequant:
        noise = np.random.uniform(0.0, dequant_eps, size=x.shape).astype("float32")
        x = np.clip(x + noise, 1e-6, 1.0 - 1e-6)
    else:
        x = np.clip(x, 0.0, 1.0)
    return x


def flatten_images(x: np.ndarray, assume_01: bool = True) -> np.ndarray:
    """Flatten (N,H,W,C) -> (N, D). Optionally clip to [0,1]."""
    if assume_01:
        x = np.clip(x, 0.0, 1.0)
    return x.reshape((x.shape[0], -1)).astype("float32", copy=False)


def reshape_to_images(x_flat: np.ndarray, img_shape: Tuple[int, int, int]) -> np.ndarray:
    """Reshape (N, D) -> (N,H,W,C) and clamp into [0,1]."""
    H, W, C = img_shape
    x = x_flat.reshape((-1, H, W, C)).astype("float32", copy=False)
    return np.clip(x, 0.0, 1.0)


# ---------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------
def load_dataset_npy(
    data_dir: str | Path,
    img_shape: Tuple[int, int, int],
    num_classes: int,
    val_fraction: float = 0.5,
    dequantize_for_flows: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load USTC-style .npy splits and return:
      (x_train, y_train, x_val, y_val, x_test, y_test)

    - x_* are float32 in [0,1], shaped (N,H,W,C)
    - y_* are one-hot float32 of shape (N,K)
    - 'val_fraction' splits the provided test set into (val,test)
    - 'dequantize_for_flows' adds tiny uniform noise; recommended for MAF/flows
    """
    data_dir = Path(data_dir)

    x_train = np.load(data_dir / "train_data.npy")
    y_train = np.load(data_dir / "train_labels.npy")
    x_test = np.load(data_dir / "test_data.npy")
    y_test = np.load(data_dir / "test_labels.npy")

    x_train = to_01_hwc(x_train, img_shape, add_dequant=dequantize_for_flows)
    x_test = to_01_hwc(x_test, img_shape, add_dequant=dequantize_for_flows)

    y_train = one_hot(y_train, num_classes)
    y_test = one_hot(y_test, num_classes)

    n_val = int(len(x_test) * float(val_fraction))
    x_val, y_val = x_test[:n_val], y_test[:n_val]
    x_test, y_test = x_test[n_val:], y_test[n_val:]

    return x_train, y_train, x_val, y_val, x_test, y_test


# ---------------------------------------------------------------------
# tf.data helpers
# ---------------------------------------------------------------------
def _as_dataset(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if shuffle:
        # Use a modest buffer to avoid huge RAM spikes, yet still randomize well.
        ds = ds.shuffle(buffer_size=min(len(x), 10_000), reshuffle_each_iteration=True)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def make_tf_datasets(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    batch_size: int = 64,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """
    Build (train, val, test) tf.data pipelines with prefetch.
    """
    train_ds = _as_dataset(x_train, y_train, batch_size, shuffle=True)
    val_ds = _as_dataset(x_val, y_val, batch_size, shuffle=False)
    test_ds = _as_dataset(x_test, y_test, batch_size, shuffle=False)
    return train_ds, val_ds, test_ds
