"""Load models via mlx-lm with fallbacks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List, Optional, Tuple

import mlx.core as mx

from .config import PRIMARY_FALLBACKS, PRIMARY_MODEL, RESULTS_DIR, VALIDATION_MODEL


def load_mlx(model_id: str, dtype=mx.float16):
    from mlx_lm import load

    model, tokenizer = load(model_id)
    return model, tokenizer


def try_load_primary() -> Tuple[Any, Any, str]:
    errors = []
    for mid in [PRIMARY_MODEL, *PRIMARY_FALLBACKS]:
        try:
            model, tok = load_mlx(mid)
            _log_decision(f"PRIMARY loaded: {mid}")
            return model, tok, mid
        except Exception as e:
            errors.append(f"{mid}: {type(e).__name__}: {e}")
            _log_decision(f"PRIMARY fail {mid}: {e}")
    raise RuntimeError("All primary candidates failed:\n" + "\n".join(errors))


def try_load_validation() -> Tuple[Optional[Any], Optional[Any], str, str]:
    """Returns model, tokenizer, model_id, backend ('mlx'|'transformers'|'none')."""
    # mlx-lm OLMo path may sys.exit asking for ai2-olmo — skip straight to transformers
    # for detection-only validation (matches prompt fallback).
    try:
        model, tok = load_mlx(VALIDATION_MODEL)
        _log_decision(f"VALIDATION mlx ok: {VALIDATION_MODEL}")
        return model, tok, VALIDATION_MODEL, "mlx"
    except BaseException as e:
        _log_decision(
            f"VALIDATION mlx fail ({type(e).__name__}: {e}); transformers CPU detection only"
        )
        return None, None, VALIDATION_MODEL, "transformers"


def get_layers(model):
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
    raise RuntimeError("layers not found")


def _child(obj, key):
    if obj is None:
        return None
    if hasattr(obj, "keys") and key in list(obj.keys()):
        return obj[key]
    return getattr(obj, key, None)


def get_down_proj(layer):
    mlp = _child(layer, "mlp") or _child(layer, "feed_forward")
    if mlp is None:
        raise RuntimeError("no mlp on layer")
    for attr in ("down_proj", "w2", "dense_4h_to_h"):
        m = _child(mlp, attr)
        if m is not None:
            return m, attr
    raise RuntimeError("no down_proj on mlp")


def linear_name_map(model) -> dict:
    """Map standard names like 'layers.0.mlp.down_proj' -> module."""
    from .wrapping import _is_linear, WrappedLinear

    out = {}
    layers = get_layers(model)
    for i, layer in enumerate(layers):
        attn = _child(layer, "self_attn") or _child(layer, "attention")
        if attn is not None:
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj", "out_proj", "wq", "wk", "wv", "wo"):
                m = _child(attn, attr)
                if m is not None and (_is_linear(m) or isinstance(m, WrappedLinear)):
                    out[f"layers.{i}.self_attn.{attr}"] = m
        mlp = _child(layer, "mlp") or _child(layer, "feed_forward")
        if mlp is not None:
            for attr in ("gate_proj", "up_proj", "down_proj", "w1", "w2", "w3", "dense_4h_to_h"):
                m = _child(mlp, attr)
                if m is not None and (_is_linear(m) or isinstance(m, WrappedLinear)):
                    norm = {
                        "w1": "gate_proj",
                        "w3": "up_proj",
                        "w2": "down_proj",
                        "dense_4h_to_h": "down_proj",
                    }.get(attr, attr)
                    out[f"layers.{i}.mlp.{norm}"] = m
    return out


def quantizable_names(model) -> List[str]:
    names = list(linear_name_map(model).keys())
    # prefer q,k,v,o,gate,up,down
    prefer = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    filtered = [n for n in names if any(n.endswith(p) for p in prefer)]
    return filtered if filtered else names


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def append_jsonl(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, default=str) + "\n")


def _log_decision(line: str) -> None:
    p = Path(__file__).resolve().parents[1] / "DECISIONS.md"
    with p.open("a", encoding="utf-8") as f:
        f.write(f"- {line}\n")
