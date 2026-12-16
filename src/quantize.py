"""Asymmetric group-wise RTN fake quantization for MLX arrays."""

from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple

import mlx.core as mx
import numpy as np


def effective_bits_per_weight(
    bits: float,
    group_size: int,
    n_weights: int,
    n_fp16_outliers: int = 0,
    index_bits_per_outlier: int = 32,
) -> float:
    """bits + (scale+zero fp16 overhead)/group + fp16 outlier + index storage."""
    if n_weights <= 0:
        return 0.0
    # scale + zero-point stored as fp16 each => 32 bits per group
    overhead = 32.0 / float(group_size)
    base = (bits + overhead) * (n_weights - n_fp16_outliers)
    outlier_cost = n_fp16_outliers * (16 + index_bits_per_outlier)
    return (base + outlier_cost) / float(n_weights)


def _rtn_group(w: np.ndarray, bits: int) -> np.ndarray:
    """Asymmetric RTN on last axis groups already flattened to (n_groups, g)."""
    qmax = (1 << bits) - 1
    w_min = w.min(axis=-1, keepdims=True)
    w_max = w.max(axis=-1, keepdims=True)
    scale = (w_max - w_min) / qmax
    scale = np.maximum(scale, 1e-12)
    zero = np.round(-w_min / scale).clip(0, qmax)
    q = np.round(w / scale + zero).clip(0, qmax)
    return (q - zero) * scale


def fake_quantize_weight(
    weight: mx.array,
    bits: int,
    group_size: int = 64,
    protect: Optional[Sequence[Tuple[int, int]]] = None,
) -> mx.array:
    """Fake-quantize Linear weight [out, in] with asymmetric group-wise RTN.

    Groups along the input (last) dimension. Protected (out, in) coords are
    excluded from scale computation then restored to original fp16 values.
    """
    if bits not in (2, 3, 4, 5, 6, 8):
        raise ValueError(f"bits must be in {{2,3,4,5,6,8}}, got {bits}")
    dtype = weight.dtype
    w = np.array(weight.astype(mx.float32))
    orig = w.copy()
    out_f, in_f = w.shape

    # Zero protected entries for scale computation
    if protect:
        for r, c in protect:
            if 0 <= r < out_f and 0 <= c < in_f:
                w[r, c] = 0.0

    pad = (-in_f) % group_size
    if pad:
        w = np.pad(w, ((0, 0), (0, pad)), mode="constant")
    g = group_size
    w_g = w.reshape(out_f, -1, g)
    # vectorized over groups
    flat = w_g.reshape(-1, g)
    deq = _rtn_group(flat, bits).reshape(out_f, -1, g)
    deq = deq.reshape(out_f, -1)[:, :in_f]

    if protect:
        for r, c in protect:
            if 0 <= r < out_f and 0 <= c < in_f:
                deq[r, c] = orig[r, c]

    return mx.array(deq).astype(dtype)


def _named_linears(model, names: Optional[Iterable[str]] = None) -> dict:
    from .model_io import linear_name_map

    lmap = linear_name_map(model)
    if names is None:
        return lmap
    name_set = set(names)
    return {k: v for k, v in lmap.items() if k in name_set}


def fake_quantize_model_uniform(
    model,
    bits: int,
    group_size: int = 64,
    protect_map: Optional[dict] = None,
    module_filter: Optional[Iterable[str]] = None,
) -> dict:
    """Replace all (or filtered) Linear weights with fake-quantized copies.

    Returns dict of original weights for restore. protect_map: path -> list[(r,c)].
    """
    protect_map = protect_map or {}
    originals = {}
    lmap = _named_linears(model, module_filter)
    for name, module in lmap.items():
        originals[name] = module.weight
        prot = protect_map.get(name)
        module.weight = fake_quantize_weight(
            module.weight, bits=bits, group_size=group_size, protect=prot
        )
    mx.eval(*[m.weight for m in lmap.values()])
    return originals


def restore_weights(model, originals: dict) -> None:
    lmap = _named_linears(model, originals.keys())
    for name, w in originals.items():
        if name in lmap:
            lmap[name].weight = w
    mx.eval(*[lmap[n].weight for n in originals if n in lmap])


def apply_per_layer_bits(
    model,
    bit_map: dict,
    group_size: int = 64,
    protect_map: Optional[dict] = None,
) -> dict:
    """bit_map: linear path -> bits. Quantize each listed module independently."""
    protect_map = protect_map or {}
    originals = {}
    lmap = _named_linears(model, bit_map.keys())
    for name, module in lmap.items():
        originals[name] = module.weight
        module.weight = fake_quantize_weight(
            module.weight,
            bits=int(bit_map[name]),
            group_size=group_size,
            protect=protect_map.get(name),
        )
    mx.eval(*[m.weight for m in lmap.values()])
    return originals


def count_linear_weights(model) -> int:
    return sum(int(m.weight.size) for _, m in _iter_linears(model) if hasattr(m, "weight"))


def _iter_linears(model):
    """Yield (dotted_path, module) for nn.Linear-like modules with .weight [out,in]."""
    import mlx.nn as nn

    def walk(obj, prefix=""):
        if isinstance(obj, nn.Linear) or (
            hasattr(obj, "weight")
            and hasattr(obj, "__call__")
            and not hasattr(obj, "layers")
            and getattr(obj, "weight", None) is not None
            and len(getattr(obj.weight, "shape", ())) == 2
            and type(obj).__name__ in ("Linear", "QuantizedLinear", "WrappedLinear")
        ):
            yield prefix, obj
            return
        # mlx Module children
        children = []
        if hasattr(obj, "items"):
            try:
                children = list(obj.items())
            except Exception:
                children = []
        if not children and hasattr(obj, "__dict__"):
            for k, v in vars(obj).items():
                if k.startswith("_"):
                    continue
                if hasattr(v, "weight") or hasattr(v, "layers") or hasattr(v, "items"):
                    children.append((k, v))
        for k, v in children:
            path = f"{prefix}.{k}" if prefix else k
            if isinstance(v, (list, tuple)):
                for i, child in enumerate(v):
                    yield from walk(child, f"{path}.{i}")
            else:
                yield from walk(v, path)

    # Prefer model.model / model.layers structure
    root = model
    yield from walk(root, "")
