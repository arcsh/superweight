"""Super-weight detection via down_proj activation spikes (Yu et al. 2024)."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import numpy as np

from .config import DETECTION_PROMPTS
from .model_io import get_down_proj, get_layers
from .wrapping import set_recording, wrap_down_projs


SWCoord = Tuple[int, int, int]  # layer, out_channel, in_channel


def encode_prompt(tokenizer, text: str) -> mx.array:
    ids = tokenizer.encode(text)
    if hasattr(ids, "ids"):
        ids = ids.ids
    return mx.array([list(ids)])


def scan_down_proj_spikes(
    model,
    tokenizer,
    prompts: Sequence[str] = DETECTION_PROMPTS,
) -> Dict[str, list]:
    """Record max |activation| in/out of every layer's down_proj over prompts."""
    wrapped = wrap_down_projs(model)
    n_layers = len(wrapped)
    max_in = np.zeros(n_layers, dtype=np.float64)
    max_out = np.zeros(n_layers, dtype=np.float64)
    ch_in = [-1] * n_layers
    ch_out = [-1] * n_layers

    for prompt in prompts:
        set_recording(wrapped, True)
        tokens = encode_prompt(tokenizer, prompt)
        out = model(tokens)
        mx.eval(out if not isinstance(out, tuple) else out[0])
        for li, w in wrapped.items():
            if w.stats.max_abs_in >= max_in[li]:
                max_in[li] = w.stats.max_abs_in
                ch_in[li] = w.stats.spike_in_channel if w.stats.spike_in_channel is not None else -1
            if w.stats.max_abs_out >= max_out[li]:
                max_out[li] = w.stats.max_abs_out
                ch_out[li] = (
                    w.stats.spike_out_channel if w.stats.spike_out_channel is not None else -1
                )
        set_recording(wrapped, False)
    return {
        "max_abs_in": max_in.tolist(),
        "max_abs_out": max_out.tolist(),
        "spike_in_channel": ch_in,
        "spike_out_channel": ch_out,
    }


def propose_sw_from_scan(scan: dict, spike_ratio: float = 5.0) -> Optional[SWCoord]:
    """Pick layer where BOTH in/out spike (paper Fig3); prefer earliest strong spike.

    Score = max_abs_in * max_abs_out; among top scores, choose smallest layer index
    so residual-echo spikes in late layers do not win.
    """
    max_in = np.array(scan["max_abs_in"], dtype=np.float64)
    max_out = np.array(scan["max_abs_out"], dtype=np.float64)
    score = max_in * max_out
    if score.max() <= 0:
        return None
    # layers within 50% of best score
    thresh = 0.5 * float(score.max())
    candidates = [i for i, s in enumerate(score) if s >= thresh]
    # also require both sides above median*ratio or absolute 50
    med_in = float(np.median(max_in)) + 1e-8
    med_out = float(np.median(max_out)) + 1e-8
    strong = [
        i
        for i in candidates
        if (max_in[i] >= spike_ratio * med_in or max_in[i] >= 50)
        and (max_out[i] >= spike_ratio * med_out or max_out[i] >= 50)
    ]
    pool = strong if strong else candidates
    layer = int(min(pool))  # earliest
    out_ch = int(scan["spike_out_channel"][layer])
    in_ch = int(scan["spike_in_channel"][layer])
    if out_ch < 0 or in_ch < 0:
        return None
    return (layer, out_ch, in_ch)


def _weight_numpy(weight: mx.array) -> np.ndarray:
    """bf16/fp16 mlx arrays are not numpy-buffer-compatible; cast via float32."""
    return np.array(weight.astype(mx.float32))


def get_sw_value(model, coord: SWCoord) -> float:
    layer, r, c = coord
    layers = get_layers(model)
    lin, _ = get_down_proj(layers[layer])
    w = _weight_numpy(lin.weight)
    return float(w[r, c])


def set_sw_value(model, coord: SWCoord, value: float) -> None:
    layer, r, c = coord
    layers = get_layers(model)
    lin, _ = get_down_proj(layers[layer])
    dtype = lin.weight.dtype
    w = _weight_numpy(lin.weight)
    w[r, c] = value
    lin.weight = mx.array(w).astype(dtype)
    mx.eval(lin.weight)


def zero_sw(model, coords: Sequence[SWCoord]) -> Dict[SWCoord, float]:
    saved = {}
    for coord in coords:
        saved[coord] = get_sw_value(model, coord)
        set_sw_value(model, coord, 0.0)
    return saved


def restore_sw(model, saved: Dict[SWCoord, float]) -> None:
    for coord, val in saved.items():
        set_sw_value(model, coord, val)


def find_super_weights(
    model,
    tokenizer,
    max_sw: int = 6,
    prompts: Sequence[str] = DETECTION_PROMPTS,
) -> Tuple[List[SWCoord], dict]:
    """Iterate: scan -> propose -> zero -> re-scan. Cap at max_sw.

    Stop when spike score collapses (<10% of first hit) to avoid residual-echo
    false positives on the same input channel.
    """
    found: List[SWCoord] = []
    scans = []
    saved_all = {}
    first_score = None
    for _ in range(max_sw):
        scan = scan_down_proj_spikes(model, tokenizer, prompts)
        scans.append(scan)
        score = np.array(scan["max_abs_in"]) * np.array(scan["max_abs_out"])
        cur = float(score.max()) if score.size else 0.0
        if first_score is None:
            first_score = cur
        elif cur < 0.1 * max(first_score, 1.0):
            break
        prop = propose_sw_from_scan(scan)
        if prop is None:
            break
        if prop in found:
            break
        # reject late-layer echoes of an already-found super-activation channel
        if found:
            first_layer = found[0][0]
            if prop[0] > first_layer + 5 and prop[1] in {c[1] for c in found}:
                break
            if prop[0] > 15:
                break
        try:
            val = get_sw_value(model, prop)
        except Exception:
            break
        found.append(prop)
        saved_all[prop] = val
        set_sw_value(model, prop, 0.0)
    restore_sw(model, saved_all)
    return found, {"scans": scans, "values": {str(k): v for k, v in saved_all.items()}}


def protect_map_from_coords(coords: Sequence[SWCoord]) -> dict:
    """path -> list[(r,c)] for down_proj modules."""
    pm: dict = {}
    for layer, r, c in coords:
        key = f"layers.{layer}.mlp.down_proj"
        pm.setdefault(key, []).append((r, c))
    return pm


def detect_transformers_cpu(model_id: str, prompts: Sequence[str] = DETECTION_PROMPTS):
    """Fallback detection with HF transformers on CPU (validation only)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, trust_remote_code=True
    )
    model.eval()
    found: List[SWCoord] = []
    scans = []

    def scan_once():
        n_layers = len(model.model.layers)
        max_in = np.zeros(n_layers)
        max_out = np.zeros(n_layers)
        ch_in = [-1] * n_layers
        ch_out = [-1] * n_layers
        hooks = []
        store = {}

        def make_hook(i, which):
            def hook(mod, inp, out):
                t = inp[0] if which == "in" else out
                if isinstance(t, tuple):
                    t = t[0]
                abs_t = t.detach().float().abs()
                flat = abs_t.view(-1)
                idx = int(flat.argmax())
                unravel = np.unravel_index(idx, abs_t.shape)
                store.setdefault(i, {})[which] = (float(flat[idx]), int(unravel[-1]))

            return hook

        for i, layer in enumerate(model.model.layers):
            dp = layer.mlp.down_proj
            hooks.append(dp.register_forward_hook(make_hook(i, "out")))
            # also need input — use forward_pre_hook
            hooks.append(
                dp.register_forward_pre_hook(
                    lambda mod, inp, i=i: store.setdefault(i, {}).__setitem__(
                        "in",
                        (
                            float(inp[0].detach().float().abs().view(-1).max()),
                            int(
                                np.unravel_index(
                                    int(inp[0].detach().float().abs().view(-1).argmax()),
                                    inp[0].shape,
                                )[-1]
                            ),
                        ),
                    )
                )
            )
        with torch.no_grad():
            for p in prompts:
                inputs = tok(p, return_tensors="pt")
                model(**inputs)
        for h in hooks:
            h.remove()
        for i in range(n_layers):
            if "in" in store.get(i, {}):
                max_in[i], ch_in[i] = store[i]["in"]
            if "out" in store.get(i, {}):
                max_out[i], ch_out[i] = store[i]["out"]
        return {
            "max_abs_in": max_in.tolist(),
            "max_abs_out": max_out.tolist(),
            "spike_in_channel": ch_in,
            "spike_out_channel": ch_out,
        }

    saved = {}
    for _ in range(6):
        scan = scan_once()
        scans.append(scan)
        prop = propose_sw_from_scan(scan)
        if prop is None or prop in found:
            break
        layer, r, c = prop
        w = model.model.layers[layer].mlp.down_proj.weight
        saved[prop] = float(w.data[r, c].item())
        w.data[r, c] = 0.0
        found.append(prop)
    # restore
    for (layer, r, c), val in saved.items():
        model.model.layers[layer].mlp.down_proj.weight.data[r, c] = val
    return found, {"scans": scans, "values": {str(k): v for k, v in saved.items()}}, model, tok
