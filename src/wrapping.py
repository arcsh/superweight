"""Module wrapping for MLX (no forward hooks): record Linear I/O stats."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np


@dataclass
class ActStats:
    max_abs_in: float = 0.0
    max_abs_out: float = 0.0
    argmax_in: Optional[Tuple[int, ...]] = None  # unravelled index into activation
    argmax_out: Optional[Tuple[int, ...]] = None
    # channel of max over last dim (feature), ignoring batch/seq for spike coord
    spike_in_channel: Optional[int] = None
    spike_out_channel: Optional[int] = None
    e_x2: Optional[np.ndarray] = None  # E[x^2] per input channel
    n_tokens: int = 0


class WrappedLinear(nn.Module):
    """Wrap nn.Linear: call original weight matmul, record activation stats."""

    def __init__(self, linear: nn.Linear, name: str = ""):
        super().__init__()
        self.weight = linear.weight
        self.bias = getattr(linear, "bias", None)
        self.name = name
        self.record = False
        self.stats = ActStats()
        self._collect_ex2 = False

    def __call__(self, x: mx.array) -> mx.array:
        # x: [..., in]
        if self.record:
            xa = np.array(mx.array(x).astype(mx.float32))
            abs_x = np.abs(xa)
            flat_idx = int(abs_x.reshape(-1).argmax())
            unravel = np.unravel_index(flat_idx, xa.shape)
            max_val = float(abs_x.reshape(-1)[flat_idx])
            if max_val >= self.stats.max_abs_in:
                self.stats.max_abs_in = max_val
                self.stats.argmax_in = tuple(int(i) for i in unravel)
                self.stats.spike_in_channel = int(unravel[-1])
            if self._collect_ex2:
                # accumulate sum x^2 over all but last dim
                sq = (xa.astype(np.float64) ** 2).reshape(-1, xa.shape[-1]).sum(axis=0)
                n = xa.reshape(-1, xa.shape[-1]).shape[0]
                if self.stats.e_x2 is None:
                    self.stats.e_x2 = sq
                    self.stats.n_tokens = n
                else:
                    self.stats.e_x2 = self.stats.e_x2 + sq
                    self.stats.n_tokens += n

        y = x @ self.weight.T
        if self.bias is not None:
            y = y + self.bias

        if self.record:
            ya = np.array(mx.array(y).astype(mx.float32))
            abs_y = np.abs(ya)
            flat_idx = int(abs_y.reshape(-1).argmax())
            unravel = np.unravel_index(flat_idx, ya.shape)
            max_val = float(abs_y.reshape(-1)[flat_idx])
            if max_val >= self.stats.max_abs_out:
                self.stats.max_abs_out = max_val
                self.stats.argmax_out = tuple(int(i) for i in unravel)
                self.stats.spike_out_channel = int(unravel[-1])
        return y

    def reset_stats(self) -> None:
        self.stats = ActStats()


def _is_linear(m) -> bool:
    return isinstance(m, nn.Linear) or (
        type(m).__name__ == "Linear"
        and hasattr(m, "weight")
        and len(getattr(m, "weight").shape) == 2
    )


def wrap_all_linears(model) -> Dict[str, WrappedLinear]:
    """Replace every nn.Linear under model with WrappedLinear. Returns name->wrap."""
    wrapped: Dict[str, WrappedLinear] = {}

    def replace_in(parent, prefix: str):
        # list/tuple children (layers)
        if isinstance(parent, (list, tuple)):
            return
        # mlx Module: iterate named children via items if available
        children = _child_items(parent)
        for key, child in children:
            path = f"{prefix}.{key}" if prefix else key
            if isinstance(child, (list, tuple)) or (
                hasattr(child, "__len__")
                and not hasattr(child, "weight")
                and not _is_linear(child)
                and type(child).__name__ not in ("WrappedLinear",)
            ):
                # Sequence of layers
                try:
                    seq = list(child)
                except TypeError:
                    seq = None
                if seq is not None and seq and not _is_linear(child):
                    for i, layer in enumerate(seq):
                        lpath = f"{path}.{i}"
                        if _is_linear(layer):
                            w = WrappedLinear(layer, name=lpath)
                            seq[i] = w
                            wrapped[lpath] = w
                        else:
                            replace_in(layer, lpath)
                    _set_child(parent, key, type(child)(seq) if not isinstance(child, list) else seq)
                    continue
            if _is_linear(child) and not isinstance(child, WrappedLinear):
                w = WrappedLinear(child, name=path)
                _set_child(parent, key, w)
                wrapped[path] = w
            elif isinstance(child, WrappedLinear):
                wrapped[path] = child
            else:
                replace_in(child, path)

    replace_in(model, "")
    return wrapped


def wrap_down_projs(model) -> Dict[int, WrappedLinear]:
    """Wrap only mlp.down_proj (or dense_4h_to_h) per layer. Returns layer_idx -> wrap."""
    layers = _get_layers(model)
    out: Dict[int, WrappedLinear] = {}
    for i, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None) or getattr(layer, "feed_forward", None)
        if mlp is None:
            continue
        for attr in ("down_proj", "down_proj_weight", "w2", "dense_4h_to_h"):
            if hasattr(mlp, attr):
                lin = getattr(mlp, attr)
                if _is_linear(lin) or isinstance(lin, WrappedLinear):
                    if isinstance(lin, WrappedLinear):
                        out[i] = lin
                    else:
                        w = WrappedLinear(lin, name=f"layers.{i}.mlp.{attr}")
                        setattr(mlp, attr, w)
                        out[i] = w
                    break
    return out


def set_recording(wrapped: Dict[Any, WrappedLinear], on: bool, collect_ex2: bool = False):
    for w in wrapped.values():
        w.record = on
        w._collect_ex2 = collect_ex2
        if on:
            w.reset_stats()


def finalize_ex2(wrapped: Dict[Any, WrappedLinear]):
    for w in wrapped.values():
        if w.stats.e_x2 is not None and w.stats.n_tokens > 0:
            w.stats.e_x2 = w.stats.e_x2 / w.stats.n_tokens


def _get_layers(model):
    for path in ("model.layers", "layers", "model.model.layers", "transformer.h"):
        obj = model
        ok = True
        for part in path.split("."):
            if hasattr(obj, part):
                obj = getattr(obj, part)
            else:
                ok = False
                break
        if ok:
            return list(obj)
    raise RuntimeError("Could not find transformer layers on model")


def _child_items(obj) -> List[Tuple[str, Any]]:
    items = []
    if hasattr(obj, "items") and callable(obj.items):
        try:
            items = list(obj.items())
            if items and isinstance(items[0], tuple) and len(items[0]) == 2:
                return items
        except Exception:
            pass
    # fallback: public attributes that look like modules
    for k, v in list(vars(obj).items()):
        if k.startswith("_"):
            continue
        if v is None or isinstance(v, (int, float, str, bool, mx.array)):
            continue
        items.append((k, v))
    return items


def _set_child(parent, key, value):
    if hasattr(parent, key):
        setattr(parent, key, value)
        return
    # dict-like
    if hasattr(parent, "__setitem__"):
        parent[key] = value
