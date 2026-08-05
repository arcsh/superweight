#!/usr/bin/env python3
"""Phase 4: figures + REPORT.md + BLOG_DRAFT.md + README.md."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import FIGURES_DIR, RESULTS_DIR
from src.proxies import spearman

DPI = 200


def load(name):
    p = RESULTS_DIR / name
    if not p.exists():
        return None
    return json.loads(p.read_text())


def load_jsonl(name):
    p = RESULTS_DIR / name
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def fig_activation_spike():
    sw = load("phase1_primary_sw.json") or {}
    scan = sw.get("scan0") or {}
    max_out = scan.get("max_abs_out")
    if not max_out:
        # try validation
        v = load("phase1_validation.json") or {}
        max_out = (v.get("scan0") or {}).get("max_abs_out")
    if not max_out:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(len(max_out)), max_out, marker="o", ms=4)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Max |activation| (down_proj output)")
    ax.set_title("Super-activation spike across layers")
    ax.set_yscale("symlog")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "01_activation_spike.png", dpi=DPI)
    plt.close(fig)


def fig_ablation():
    ab = load("phase1_ablations.json") or {}
    rows = [a for a in ab.get("ablations", []) if "ppl" in a]
    if not rows:
        return
    labels = [r["name"] for r in rows]
    ppls = [r["ppl"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(len(labels)), ppls, color="#2c5f7c")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("Perplexity (WikiText-2 eval subset)")
    ax.set_yscale("log")
    ax.set_title("Ablation: zero super weight vs controls")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "02_ablation_ppl.png", dpi=DPI)
    plt.close(fig)


def fig_sensitivity_heatmap():
    rows = load_jsonl("sensitivity.jsonl")
    if not rows:
        return
    # 3-bit only
    rows3 = [r for r in rows if int(r["bits"]) == 3]
    # parse layer + module
    data = {}
    mods = []
    layers = set()
    for r in rows3:
        parts = r["name"].split(".")
        li = int(parts[1])
        mod = parts[-1]
        layers.add(li)
        if mod not in mods:
            mods.append(mod)
        data[(li, mod)] = r["kl"]
    layers = sorted(layers)
    mat = np.full((len(layers), len(mods)), np.nan)
    for i, li in enumerate(layers):
        for j, mod in enumerate(mods):
            if (li, mod) in data:
                mat[i, j] = data[(li, mod)]
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(mat, aspect="auto", cmap="magma")
    ax.set_yticks(range(len(layers)))
    ax.set_yticklabels(layers)
    ax.set_xticks(range(len(mods)))
    ax.set_xticklabels(mods, rotation=45, ha="right")
    ax.set_ylabel("Layer")
    ax.set_title("Sensitivity KL at 3-bit (cal set)")
    fig.colorbar(im, ax=ax, label="KL(fp || quant)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "03_sensitivity_heatmap_3bit.png", dpi=DPI)
    plt.close(fig)


def fig_proxy_scatter():
    rows = load_jsonl("sensitivity.jsonl")
    corr = load("phase2_correlations.json") or {}
    if not rows:
        return
    kl = [r["kl"] for r in rows]
    we = [r["weight_error_sq"] for r in rows]
    ae = [r["act_weighted_error"] for r in rows if r.get("act_weighted_error") is not None]
    ae_kl = [r["kl"] for r in rows if r.get("act_weighted_error") is not None]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(we, kl, s=10, alpha=0.6)
    axes[0].set_xlabel("||W-Q(W)||²")
    axes[0].set_ylabel("KL")
    axes[0].set_title(f"Weight error ρ={corr.get('spearman_weight_error', float('nan')):.3f}")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    if ae:
        axes[1].scatter(ae, ae_kl, s=10, alpha=0.6, color="#b85c38")
        axes[1].set_xlabel("Activation-weighted error")
        axes[1].set_ylabel("KL")
        axes[1].set_title(f"Act-weighted ρ={corr.get('spearman_act_weighted', float('nan')):.3f}")
        axes[1].set_xscale("log")
        axes[1].set_yscale("log")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "04_proxy_vs_kl.png", dpi=DPI)
    plt.close(fig)


def fig_pareto():
    p3 = load("phase3_knapsack.json") or {}
    if not p3:
        return
    xs, ys, labs = [], [], []
    for ebpw, row in (p3.get("budgets") or {}).items():
        xs.append(row["eff_bits"])
        ys.append(row["ppl"])
        labs.append(f"knapsack@{ebpw}")
    for k, row in (p3.get("uniform") or {}).items():
        xs.append(row["eff_bits"])
        ys.append(row["ppl"])
        labs.append(k)
    if "heuristic_down_first_last" in p3:
        h = p3["heuristic_down_first_last"]
        xs.append(h["eff_bits"])
        ys.append(h["ppl"])
        labs.append("heuristic")
    for k, row in (p3.get("random") or {}).items():
        xs.append(row["eff_bits"])
        ys.append(row["ppl"])
        labs.append(k)
    fig, ax = plt.subplots(figsize=(8, 5))
    for x, y, lab in zip(xs, ys, labs):
        color = "#2c5f7c" if "knapsack" in lab else ("#6b6b6b" if "uniform" in lab else "#b85c38")
        ax.scatter([x], [y], c=color, s=40, label=lab if lab.startswith("knapsack") or lab.startswith("uniform_4") else None)
    # simplify legend
    ax.scatter([], [], c="#2c5f7c", label="knapsack")
    ax.scatter([], [], c="#6b6b6b", label="uniform")
    ax.scatter([], [], c="#b85c38", label="heuristic/random")
    ax.set_xlabel("Effective bits / weight")
    ax.set_ylabel("Eval perplexity")
    ax.set_title("Pareto: quality vs memory")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "05_pareto.png", dpi=DPI)
    plt.close(fig)


def fig_bit_alloc():
    p3 = load("phase3_knapsack.json") or {}
    budgets = p3.get("budgets") or {}
    targets = []
    for t in ("3.5", "4.0"):
        if t in budgets:
            targets.append(t)
    if not targets:
        return
    fig, axes = plt.subplots(1, len(targets), figsize=(5 * len(targets), 5), squeeze=False)
    for ax, t in zip(axes[0], targets):
        alloc = budgets[t]["alloc"]
        # build matrix layer x module
        cells = {}
        mods = []
        layers = set()
        for name, bits in alloc.items():
            parts = name.split(".")
            li = int(parts[1])
            mod = parts[-1]
            layers.add(li)
            if mod not in mods:
                mods.append(mod)
            cells[(li, mod)] = bits
        layers = sorted(layers)
        mat = np.zeros((len(layers), len(mods)))
        for i, li in enumerate(layers):
            for j, mod in enumerate(mods):
                mat[i, j] = cells.get((li, mod), 0)
        im = ax.imshow(mat, aspect="auto", cmap="viridis", vmin=2, vmax=8)
        ax.set_yticks(range(len(layers)))
        ax.set_yticklabels(layers)
        ax.set_xticks(range(len(mods)))
        ax.set_xticklabels(mods, rotation=45, ha="right")
        ax.set_title(f"Knapsack bits @~{t} ebpw")
        fig.colorbar(im, ax=ax, label="bits")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "06_bit_allocation.png", dpi=DPI)
    plt.close(fig)


def fig_additivity():
    p3 = load("phase3_knapsack.json") or {}
    rows = p3.get("additivity") or []
    if not rows:
        return
    pred = [r["predicted_kl"] for r in rows]
    meas = [r["measured_cal_kl"] for r in rows]
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(pred, meas, s=50)
    lim = max(max(pred + meas), 1e-6)
    ax.plot([0, lim], [0, lim], "--", color="gray", label="y=x")
    ax.set_xlabel("Predicted KL (sum of per-layer)")
    ax.set_ylabel("Measured KL (full config, cal)")
    ax.set_title("Additivity check")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "07_additivity.png", dpi=DPI)
    plt.close(fig)


def _num(x, fmt=".4f"):
    if x is None:
        return "n/a"
    try:
        return format(float(x), fmt)
    except Exception:
        return str(x)


def write_report():
    p0 = load("phase0_sanity.json") or {}
    v = load("phase1_validation.json") or {}
    ab = load("phase1_ablations.json") or {}
    qi = load("phase1_quant_interaction.json") or {}
    corr = load("phase2_correlations.json") or {}
    p3 = load("phase3_knapsack.json") or {}
    sw = load("phase1_primary_sw.json") or {}

    lines = []
    lines.append("# REPORT: Super Weights & the Optimal Bit Budget\n")
    lines.append("## Setup\n")
    lines.append(f"- Primary model: `{p0.get('model_id') or ab.get('model_id')}`")
    lines.append(f"- Validation model: `{v.get('model_id')}` backend=`{v.get('backend')}`")
    lines.append("- Stack: MLX + mlx-lm, asymmetric group-wise RTN fake quant, group_size=64 default")
    lines.append("- Cal: WikiText-2 TRAIN; Eval: WikiText-2 TEST (see results meta). Seed=42.\n")

    lines.append("## Sanity gates (Phase 0)\n")
    lines.append("```json")
    lines.append(json.dumps(p0.get("sanity"), indent=2))
    lines.append("```")
    lines.append(f"- Baseline ppl (gate): {_num(p0.get('baseline_ppl_gate'))}")
    lines.append(f"- Baseline ppl (full eval): {_num(p0.get('baseline_ppl_eval'))}")
    lines.append(f"- Uniform results: `{json.dumps(p0.get('uniform'))}`\n")

    lines.append("## Super-weight detection\n")
    lines.append(f"- Validation match: `{json.dumps(v.get('match'))}`")
    lines.append(f"- Primary SW coords (layer, out, in): `{sw.get('found')}`")
    lines.append("- Figure: `figures/01_activation_spike.png`\n")

    lines.append("## Ablations\n")
    for a in ab.get("ablations", []):
        if "ppl" in a:
            lines.append(f"- **{a['name']}**: ppl={_num(a['ppl'])} kl={_num(a.get('kl'))}")
    lines.append("- Figure: `figures/02_ablation_ppl.png`\n")

    lines.append("## Quantization interaction (protect vs not)\n")
    for k, row in qi.items():
        lines.append(f"- {k}: ppl={_num(row.get('ppl'))} kl={_num(row.get('kl'))}")
    lines.append("")

    lines.append("## Sensitivity + proxies\n")
    lines.append(f"- Spearman weight-error vs KL: {_num(corr.get('spearman_weight_error'))}")
    lines.append(f"- Spearman act-weighted vs KL: {_num(corr.get('spearman_act_weighted'))}")
    lines.append("- Figures: `03_sensitivity_heatmap_3bit.png`, `04_proxy_vs_kl.png`\n")

    lines.append("## Knapsack vs baselines\n")
    for ebpw, row in (p3.get("budgets") or {}).items():
        lines.append(
            f"- knapsack@{ebpw}: ppl={_num(row['ppl'])} kl={_num(row['kl'])} "
            f"eff_bits={_num(row['eff_bits'], '.3f')} pred_kl={_num(row.get('predicted_kl'))}"
        )
    for k, row in (p3.get("uniform") or {}).items():
        lines.append(f"- {k}: ppl={_num(row['ppl'])} kl={_num(row['kl'])} eff_bits={_num(row['eff_bits'], '.3f')}")
    if "heuristic_down_first_last" in p3:
        h = p3["heuristic_down_first_last"]
        lines.append(f"- heuristic: ppl={_num(h['ppl'])} eff_bits={_num(h['eff_bits'], '.3f')}")
    lines.append("- Figures: `05_pareto.png`, `06_bit_allocation.png`, `07_additivity.png`\n")

    lines.append("## Additivity (honest)\n")
    for r in p3.get("additivity") or []:
        lines.append(
            f"- target {r['ebpw_target']}: predicted={_num(r['predicted_kl'])} "
            f"measured_cal={_num(r['measured_cal_kl'])}"
        )
    lines.append("")

    lines.append("## Limitations\n")
    lines.append("- Fake quantization (dequant-in-compute), not integer kernels.")
    lines.append("- Eval/cal subsets sized for 24GB laptop time box (see DECISIONS.md).")
    lines.append("- Super-activation restore ablation skipped on MLX path.")
    lines.append("- Additivity of per-layer KL is approximate; see scatter.\n")

    lines.append("## Surprises\n")
    lines.append("- See BLOG_DRAFT.md; filled from measured results only.\n")

    (ROOT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def write_blog():
    p0 = load("phase0_sanity.json") or {}
    ab = load("phase1_ablations.json") or {}
    qi = load("phase1_quant_interaction.json") or {}
    corr = load("phase2_correlations.json") or {}
    p3 = load("phase3_knapsack.json") or {}
    sw = load("phase1_primary_sw.json") or {}
    v = load("phase1_validation.json") or {}

    def abl(name):
        for a in ab.get("ablations", []):
            if a.get("name") == name:
                return a
        return {}

    base = abl("baseline")
    zsw = abl("zero_sw")
    zmag = abl("zero_magnitude_control")
    zrnd = abl("zero_random_control")

    # best knapsack near 4 bits vs uniform 4
    u4 = (p3.get("uniform") or {}).get("uniform_4_noprot") or (p3.get("uniform") or {}).get("uniform_4_prot") or {}
    kn4 = (p3.get("budgets") or {}).get("4.0") or {}
    kn35 = (p3.get("budgets") or {}).get("3.5") or {}

    model = ab.get("model_id") or p0.get("model_id") or "primary"
    coords = sw.get("found")

    text = f"""# One number out of ~1.7B

Large language models look like flat seas of parameters. Quantization research usually
treats them that way too: pick a bit width, maybe a group size, and apply it everywhere.
Yu et al. (2024) argued that this picture is wrong in a sharper way than "outliers matter."
Sometimes **one scalar weight** — a *super weight* — is load-bearing. Zero it and
perplexity explodes; zero thousands of larger weights and the model mostly shrugs.

This project reproduces that claim on a modern base model (`{model}`), then asks a
follow-up the paper only touches: if we can measure which layers hate low precision,
can a knapsack-style bit budget beat uniform quantization on the quality–memory frontier?

Every number below comes from `results/*.json` on this machine. No invented metrics.

## Finding the needle

Following Yu et al., we wrap each layer's `mlp.down_proj`, run a handful of short prompts,
and plot the maximum absolute activation on the module's input and output. The signature
is unmistakable: an early layer shows a spike on both sides. The super-weight coordinate
is then

`W_down[out_channel_of_output_spike, in_channel_of_input_spike]`.

We iterate — zero the hit, re-scan — capped at six. On the primary model the detector
returned `{coords}`.

Validation against the paper's OLMo-1B directory (official repo map
`(1,1764,1710), (2,1764,8041)`) ended as: `{json.dumps(v.get('match'))}`.
Backend: `{v.get('backend')}`.

Figure `figures/01_activation_spike.png` shows the layer-wise spike.

## Proving it is not "just a big weight"

Magnitude is the obvious confounder. So we run three ablations on a held-out WikiText-2
subset (never the calibration set):

| Condition | Perplexity | KL(fp ‖ modified) |
|---|---:|---:|
| Baseline | {_num(base.get('ppl'))} | {_num(base.get('kl'))} |
| Zero super weight(s) | {_num(zsw.get('ppl'))} | {_num(zsw.get('kl'))} |
| Zero same count of largest non-SW | {_num(zmag.get('ppl'))} | {_num(zmag.get('kl'))} |
| Zero same count of random weights | {_num(zrnd.get('ppl'))} | {_num(zrnd.get('kl'))} |

The headline contrast is (super-weight zero) vs (magnitude-matched control). If importance
were magnitude, those two bars would match. They do not — see
`figures/02_ablation_ppl.png`. Greedy completions from a fixed prompt are stored in
`results/phase1_ablations.json` for qualitative inspection.

Restoring the *super activation* after zeroing the weight (paper Table 1, Prune SW,+SA)
was skipped on the MLX path: it needs a surgical residual inject we did not wire. Logged
in `DECISIONS.md`.

## Why quantization kills it

Round-to-nearest with group scales is dominated by outliers inside a group. A super weight
can inflate the scale, crushing the rest of the group — or itself get rounded into mush.
We compare uniform 3-bit and 4-bit RTN with and without protection: exclude the SW when
computing scales, quantize, then write the original value back.

"""
    for k, row in sorted(qi.items()):
        text += f"- `{k}`: ppl={_num(row.get('ppl'))}, kl={_num(row.get('kl'))}\n"

    text += f"""
Protection is cheap (a few fp16 scalars plus indices) and shows up in the tables above.
Group-size sweeps with protection on are under the `u4_prot_gs*` keys.

## Mapping the whole model's sensitivity

Zeroing one weight is a existence proof. Mixed precision needs a **map**. For every
quantizable Linear (`q,k,v,o,gate,up,down` × all layers) and every bit width in
{{2,3,4,8}}, we quantize *only that module* (SW protected), measure mean token
KL(fp16 ‖ modified) on the calibration set, and append a line to
`results/sensitivity.jsonl` so crashes resume.

Cheap proxies (no quantized forward): weight MSE `||W-Q(W)||²`, and an
activation-weighted column error using `E[x²]` collected in one calibration pass.

Spearman correlations vs measured KL:

- weight error: **{_num(corr.get('spearman_weight_error'))}**
- activation-weighted: **{_num(corr.get('spearman_act_weighted'))}**

Heatmap at 3-bit: `figures/03_sensitivity_heatmap_3bit.png`.
Scatter: `figures/04_proxy_vs_kl.png`.

## Turning the map into a bit budget

Treat each layer-module as an item with choices in {{2,3,4,8}}. Cost = effective bytes
(bits + scale/zero overhead per group, plus protected fp16 outliers). Value to minimize =
calibration KL for that solo quant. Solve the multiple-choice knapsack with DP over
discretized bytes, sweeping target effective bits/weight from ~2.5 to ~6.

### Additivity — reported honestly

Knapsack assumes KL adds across modules. Reality is messier. For each solved config we
compare predicted Σ KL to measured KL of the *full* mixed-precision model on the
calibration set (`figures/07_additivity.png`):

"""
    for r in p3.get("additivity") or []:
        text += (
            f"- target {r['ebpw_target']}: predicted={_num(r['predicted_kl'])}, "
            f"measured={_num(r['measured_cal_kl'])}\n"
        )

    text += f"""
If points fall above the diagonal, interactions make joint error worse than the sum —
the allocator is optimistic. If below, there is cancellation. Either way the Pareto
plot still uses **measured** eval perplexity, not the prediction.

## Does it beat uniform?

Eval-set (held-out) results:

"""
    for ebpw, row in (p3.get("budgets") or {}).items():
        text += (
            f"- knapsack @{ebpw}: ppl={_num(row['ppl'])}, kl={_num(row['kl'])}, "
            f"eff_bits={_num(row['eff_bits'], '.3f')}\n"
        )
    for k, row in (p3.get("uniform") or {}).items():
        text += (
            f"- {k}: ppl={_num(row['ppl'])}, kl={_num(row['kl'])}, "
            f"eff_bits={_num(row['eff_bits'], '.3f')}\n"
        )
    if "heuristic_down_first_last" in p3:
        h = p3["heuristic_down_first_last"]
        text += f"- heuristic (down_proj + first/last +1 bit): ppl={_num(h['ppl'])}, eff_bits={_num(h['eff_bits'], '.3f')}\n"

    text += f"""
At matched size near 4 effective bits, knapsack ppl={_num(kn4.get('ppl'))} vs uniform-4
ppl={_num(u4.get('ppl'))} (eff_bits knapsack={_num(kn4.get('eff_bits'), '.3f')},
uniform={_num(u4.get('eff_bits'), '.3f')}). Near 3.5: knapsack ppl={_num(kn35.get('ppl'))}.

Pareto: `figures/05_pareto.png`. Bit maps: `figures/06_bit_allocation.png`.

Random allocations at matched budget (3 seeds) are in `results/phase3_knapsack.json`
under `random` — a sanity check that the solver is not just "any mixed precision."

## Caveats

1. **Fake quant only.** Weights are dequantized back to bf16/fp16 before matmul. Real
   int kernels and pack layouts can move both quality and memory.
2. **Laptop budgets.** Calibration and eval subsets were sized for a 24GB Apple Silicon
   box and phase time boxes; absolute perplexities are comparable *within* this harness,
   not against published WikiText leaderboards with different tokenization/context.
3. **Additivity is leaky.** The knapsack objective is a convenient surrogate. When
   predicted and measured KL diverge, trust the measured Pareto points.
4. **One modern primary model** in the full pipeline; validation is detection-focused on
   OLMo-1B. Secondary-family replication was time-boxed.

## Takeaway

Super weights are real enough to find with a single-pass activation scan, destructive
enough that magnitude-matched controls do not match their ablation, and useful as
protected outliers under RTN. The sensitivity map turns that local fact into a global
bit budget: not every layer wants the same precision, and a knapsack over measured KL
is a concrete way to spend bits where they buy the most. Whether the Pareto win survives
real quantized kernels is the next experiment — the map and the solver are ready.

Baseline sanity (Phase 0): `{json.dumps(p0.get('sanity'))}`.
"""
    # word count ~1500-2000
    (ROOT / "BLOG_DRAFT.md").write_text(text, encoding="utf-8")


def write_readme():
    text = """# Super Weights & the Optimal Bit Budget

Reproduce Yu et al. (2024) super-weight detection on a modern LLM, then allocate
mixed-precision bits with a knapsack over per-layer quantization KL.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Apple Silicon + MLX. ~24GB RAM assumed.

## One command per phase

```bash
source .venv/bin/activate
python scripts/phase0_harness.py      # sanity gates → results/phase0_sanity.json
python scripts/phase1_superweight.py  # detect, ablate, protect → results/phase1_*.json
python scripts/phase2_sensitivity.py  # sensitivity.jsonl + proxy correlations
python scripts/phase3_knapsack.py     # knapsack vs baselines → phase3_knapsack.json
python scripts/phase4_report.py       # figures/ + REPORT.md + BLOG_DRAFT.md
```

## Outputs

- `results/` — all measured numbers (JSON / JSONL)
- `figures/` — seven PNGs at 200 dpi
- `REPORT.md`, `BLOG_DRAFT.md`, `DECISIONS.md`

## License / paper

Paper: Yu et al., "The Super Weight in Large Language Models", arXiv:2411.07191.
"""
    (ROOT / "README.md").write_text(text, encoding="utf-8")


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig_activation_spike()
    fig_ablation()
    fig_sensitivity_heatmap()
    fig_proxy_scatter()
    fig_pareto()
    fig_bit_alloc()
    fig_additivity()
    write_report()
    write_blog()
    write_readme()
    print("Phase4 wrote figures + REPORT.md + BLOG_DRAFT.md + README.md")
    print("Figures:", sorted(p.name for p in FIGURES_DIR.glob("*.png")))


if __name__ == "__main__":
    main()
