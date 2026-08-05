"""Multiple-choice knapsack: bits per layer minimizing sum KL under byte budget."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from .quantize import effective_bits_per_weight


def layer_bytes(n_weights: int, bits: int, group_size: int, n_protect: int = 0) -> float:
    ebpw = effective_bits_per_weight(bits, group_size, n_weights, n_fp16_outliers=n_protect)
    return ebpw * n_weights / 8.0


def solve_knapsack(
    items: List[dict],
    budget_bytes: float,
    bit_choices: Sequence[int] = (2, 3, 4, 8),
) -> Dict[str, int]:
    """Exact DP over discretized bytes.

    items: list of {name, n_weights, n_protect, kl_by_bits: {bits: kl}}
    Returns name -> bits.
    """
    # discretize to 0.25 KB units to keep DP tractable
    unit = 256.0  # bytes
    B = int(np.ceil(budget_bytes / unit))
    n = len(items)
    # dp[i][b] = min kl using items[:i] with <= b units
    INF = 1e18
    # rolling arrays
    prev = np.full(B + 1, INF)
    prev[0] = 0.0
    choice = [[None] * (B + 1) for _ in range(n)]

    for i, it in enumerate(items):
        cur = np.full(B + 1, INF)
        kl_map = it["kl_by_bits"]
        for bits in bit_choices:
            if bits not in kl_map:
                continue
            cost = int(
                np.ceil(
                    layer_bytes(it["n_weights"], bits, it.get("group_size", 64), it.get("n_protect", 0))
                    / unit
                )
            )
            kl = float(kl_map[bits])
            for b in range(B + 1):
                if prev[b] >= INF / 2:
                    continue
                nb = b + cost
                if nb > B:
                    continue
                val = prev[b] + kl
                if val < cur[nb]:
                    cur[nb] = val
                    choice[i][nb] = (b, bits)
        # also allow skipping? no — every layer must pick a bit width
        prev = cur

    # find best feasible
    best_b = int(np.argmin(prev))
    if prev[best_b] >= INF / 2:
        # fallback: all 2-bit
        return {it["name"]: 2 for it in items}

    alloc = {}
    b = best_b
    for i in range(n - 1, -1, -1):
        ch = choice[i][b]
        if ch is None:
            alloc[items[i]["name"]] = min(bit_choices)
            continue
        prev_b, bits = ch
        alloc[items[i]["name"]] = bits
        b = prev_b
    return alloc


def predicted_kl(alloc: Dict[str, int], items: List[dict]) -> float:
    total = 0.0
    by_name = {it["name"]: it for it in items}
    for name, bits in alloc.items():
        total += float(by_name[name]["kl_by_bits"][bits])
    return total


def total_eff_bits(alloc: Dict[str, int], items: List[dict]) -> float:
    tw = 0
    tb = 0.0
    by_name = {it["name"]: it for it in items}
    for name, bits in alloc.items():
        it = by_name[name]
        tw += it["n_weights"]
        tb += effective_bits_per_weight(
            bits, it.get("group_size", 64), it["n_weights"], it.get("n_protect", 0)
        ) * it["n_weights"]
    return tb / max(tw, 1)


def heuristic_down_first_last(
    names: Sequence[str],
    base_bits: int = 3,
    n_layers: int = 0,
) -> Dict[str, int]:
    """down_proj + first/last 2 layers at +1 bit."""
    alloc = {n: base_bits for n in names}
    for n in names:
        parts = n.split(".")
        try:
            li = int(parts[1])
        except Exception:
            continue
        bump = n.endswith("down_proj") or li < 2 or li >= n_layers - 2
        if bump:
            alloc[n] = min(8, base_bits + 1)
    return alloc


def random_alloc(
    names: Sequence[str],
    bit_choices: Sequence[int],
    target_eff_bits: float,
    items: List[dict],
    seed: int,
) -> Dict[str, int]:
    rng = np.random.default_rng(seed)
    # sample until near budget
    by_name = {it["name"]: it for it in items}
    budget = target_eff_bits * sum(it["n_weights"] for it in items) / 8.0
    best = None
    best_diff = 1e18
    for _ in range(2000):
        alloc = {n: int(rng.choice(list(bit_choices))) for n in names}
        used = sum(
            layer_bytes(
                by_name[n]["n_weights"],
                alloc[n],
                by_name[n].get("group_size", 64),
                by_name[n].get("n_protect", 0),
            )
            for n in names
        )
        diff = abs(used - budget)
        if diff < best_diff:
            best_diff = diff
            best = alloc
            if diff / max(budget, 1) < 0.02:
                break
    return best or {n: 4 for n in names}
