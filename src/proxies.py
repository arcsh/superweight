"""Cheap sensitivity proxies (no quantized forward)."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import mlx.core as mx
import numpy as np

from .quantize import fake_quantize_weight


def weight_error_sq(weight: mx.array, bits: int, group_size: int, protect=None) -> float:
    w = np.array(weight.astype(mx.float32))
    q = np.array(
        fake_quantize_weight(weight, bits=bits, group_size=group_size, protect=protect).astype(
            mx.float32
        )
    )
    return float(np.sum((w - q) ** 2))


def activation_weighted_error(
    weight: mx.array,
    e_x2: np.ndarray,
    bits: int,
    group_size: int,
    protect=None,
) -> float:
    """sum_j E[x_j^2] * ||row errors for column j||^2  (column = input channel)."""
    w = np.array(weight.astype(mx.float32))
    q = np.array(
        fake_quantize_weight(weight, bits=bits, group_size=group_size, protect=protect).astype(
            mx.float32
        )
    )
    col_err = np.sum((w - q) ** 2, axis=0)  # [in]
    ex2 = e_x2
    if ex2.shape[0] != col_err.shape[0]:
        m = min(ex2.shape[0], col_err.shape[0])
        return float(np.sum(ex2[:m] * col_err[:m]))
    return float(np.sum(ex2 * col_err))


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    from scipy.stats import spearmanr

    if len(x) < 3:
        return float("nan")
    r, _ = spearmanr(x, y)
    return float(r)
