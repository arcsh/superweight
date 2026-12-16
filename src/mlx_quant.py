"""Genuine MLX mixed-precision quantization from knapsack allocations."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.utils import load_config, quantize_model, save_config, save_model
from huggingface_hub import snapshot_download

from .config import DEFAULT_GROUP_SIZE, PROJECT_ROOT


CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"


def knapsack_key_to_mlx_path(name: str) -> str:
    """Map research names ``layers.N...`` to MLX paths ``model.layers.N...``."""
    if name.startswith("model."):
        return name
    if name.startswith("layers."):
        return f"model.{name}"
    return name


def load_knapsack_alloc(
    phase3_path: Path,
    budget_key: str = "4.5",
) -> Dict[str, int]:
    data = json.loads(phase3_path.read_text(encoding="utf-8"))
    row = data["budgets"][str(budget_key)]
    return {knapsack_key_to_mlx_path(k): int(v) for k, v in row["alloc"].items()}


def make_predicate(
    bit_map: Dict[str, int],
    *,
    group_size: int = DEFAULT_GROUP_SIZE,
    default_bits: Optional[int] = 4,
    embed_bits: Optional[int] = 4,
    mode: str = "affine",
):
    """Build mlx-lm quant_predicate.

    - Paths in ``bit_map`` get that bit width.
    - Embedding modules use ``embed_bits`` (None = leave unquantized).
    - Other quantizable modules use ``default_bits`` (None = skip).
    """

    def pred(path: str, module: nn.Module):
        bits = None
        if path in bit_map:
            bits = bit_map[path]
        elif "embed" in path.lower():
            bits = embed_bits
        else:
            bits = default_bits
        if bits is None:
            return False
        return {"group_size": group_size, "bits": int(bits), "mode": mode}

    return pred


def hf_snapshot(model_id: str) -> Path:
    return Path(
        snapshot_download(
            model_id,
            allow_patterns=[
                "*.json",
                "*.safetensors",
                "tokenizer*",
                "*.txt",
                "*.model",
                "*.jinja",
            ],
        )
    )


def copy_tokenizer_files(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for fn in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
        "tokenizer.model",
        "chat_template.jinja",
    ):
        p = src / fn
        if p.exists():
            shutil.copy2(p, dst / fn)


def quantize_and_save(
    model,
    model_id: str,
    out_dir: Path,
    *,
    bit_map: Optional[Dict[str, int]] = None,
    uniform_bits: Optional[int] = None,
    group_size: int = DEFAULT_GROUP_SIZE,
    embed_bits: Optional[int] = 4,
    default_bits: Optional[int] = 4,
    mode: str = "affine",
) -> dict:
    """Quantize ``model`` in-place via mlx-lm and write a loadable checkpoint.

    Provide either ``uniform_bits`` (all layers same width) or ``bit_map``
    (per-module). Returns metadata including measured bpw and file size.
    """
    if (uniform_bits is None) == (bit_map is None):
        raise ValueError("provide exactly one of uniform_bits or bit_map")

    hf = hf_snapshot(model_id)
    cfg = load_config(hf)

    if uniform_bits is not None:
        pred = make_predicate(
            {},
            group_size=group_size,
            default_bits=uniform_bits,
            embed_bits=embed_bits if embed_bits is not None else uniform_bits,
            mode=mode,
        )
        applied = {"uniform_bits": uniform_bits}
    else:
        pred = make_predicate(
            bit_map,
            group_size=group_size,
            default_bits=default_bits,
            embed_bits=embed_bits,
            mode=mode,
        )
        applied = {"bit_map": bit_map}

    qmodel, qcfg = quantize_model(
        model,
        cfg,
        group_size=group_size,
        bits=uniform_bits or default_bits or 4,
        mode=mode,
        quant_predicate=pred,
    )

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_model(out_dir, qmodel)
    save_config(qcfg, out_dir / "config.json")
    copy_tokenizer_files(hf, out_dir)

    meta = verify_quantized_storage(qmodel)
    meta.update(applied)
    meta["group_size"] = group_size
    meta["mode"] = mode
    meta["checkpoint_dir"] = str(out_dir)
    meta["checkpoint_bytes"] = dir_size_bytes(out_dir)
    meta["mlx_bits_per_weight"] = float(compute_bits_per_weight_safe(qmodel))
    (out_dir / "quant_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def compute_bits_per_weight_safe(model) -> float:
    from mlx_lm.utils import compute_bits_per_weight

    return float(compute_bits_per_weight(model))


def dir_size_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def verify_quantized_storage(model) -> dict:
    """Confirm weights are packed quantized tensors, not float fake-quant."""
    n_qlin = 0
    n_qemb = 0
    n_float_linear = 0
    bits_hist: Dict[str, int] = {}
    dtypes = set()
    samples = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.QuantizedLinear):
            n_qlin += 1
            dtypes.add(str(mod.weight.dtype))
            key = str(mod.bits)
            bits_hist[key] = bits_hist.get(key, 0) + 1
            if len(samples) < 5:
                samples.append(
                    {
                        "name": name,
                        "type": "QuantizedLinear",
                        "dtype": str(mod.weight.dtype),
                        "bits": int(mod.bits),
                        "group_size": int(mod.group_size),
                        "weight_shape": list(mod.weight.shape),
                        "scales_shape": list(mod.scales.shape),
                    }
                )
        elif isinstance(mod, nn.QuantizedEmbedding):
            n_qemb += 1
            dtypes.add(str(mod.weight.dtype))
            key = str(mod.bits)
            bits_hist[key] = bits_hist.get(key, 0) + 1
        elif isinstance(mod, nn.Linear):
            n_float_linear += 1

    packed = all("uint" in d for d in dtypes) if dtypes else False
    return {
        "n_quantized_linear": n_qlin,
        "n_quantized_embedding": n_qemb,
        "n_float_linear_remaining": n_float_linear,
        "bits_histogram": bits_hist,
        "weight_dtypes": sorted(dtypes),
        "packed_uint_weights": packed,
        "samples": samples,
    }


def release_mlx():
    """Drop Metal cache; caller should ``del`` model refs first."""
    import gc

    gc.collect()
    try:
        mx.clear_cache()
    except Exception:
        pass


def actual_alloc_from_model(model) -> Dict[str, int]:
    out = {}
    for name, mod in model.named_modules():
        if isinstance(mod, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
            out[name] = int(mod.bits)
    return out
