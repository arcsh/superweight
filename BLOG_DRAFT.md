# One number out of ~1.7B — and a bit budget that ships

Large language models look like flat seas of parameters. Quantization research usually
treats them that way too: pick a bit width, maybe a group size, and apply it everywhere.
Yu et al. (2024) argued that this picture is wrong in a sharper way than "outliers matter."
Sometimes **one scalar weight** — a *super weight* — is load-bearing. Zero it and generation
collapses; zero thousands of larger weights and the model mostly shrugs.

This project reproduces that claim on a modern base model (`Qwen/Qwen3-1.7B-Base`), then asks
the follow-up that actually matters for deployment: if we measure which layers hate low
precision, can a knapsack-style bit budget beat uniform quantization **after** we pack the
weights into real MLX kernels — not just after fake round-to-nearest?

Every number below comes from `results/*.json` on this machine. No invented metrics.

## Finding the needle

Following Yu et al., we wrap each layer's `mlp.down_proj`, run a handful of short prompts,
and plot the maximum absolute activation on the module's input and output. The signature is
unmistakable: an early layer shows a spike on both sides. The super-weight coordinate is

`W_down[out_channel_of_output_spike, in_channel_of_input_spike]`.

We iterate — zero the hit, re-scan — and stop when the spike score collapses or late-layer
echoes of the same output channel appear (residual-stream ghosts). On the primary model the
detector returned `[[2, 1793, 1821]]`.

Validation against the paper's OLMo-1B directory used the official repo map
`(1,1764,1710), (2,1764,8041)`. Our detector's first two hits were exactly those coordinates
(`first_n_match=true`, `validated=true`). Extra lower-scoring hits after that are logged but
do not overturn the match. Backend was HuggingFace transformers on CPU because mlx-lm's OLMo
path hard-exits without `ai2-olmo`.

Figure `figures/01_activation_spike.png` shows the layer-wise spike on the primary model:
layer 2 lights up; the super activation then echoes through later layers at the same hidden
channel.

## Proving it is not "just a big weight"

Magnitude is the obvious confounder. So we run three ablations on a held-out WikiText-2
subset (never the calibration set):

| Condition | Perplexity | KL(fp ‖ modified) |
|---|---:|---:|
| Baseline | 10.6036 | 0.0000 |
| Zero super weight(s) | 23.9029 | 0.9026 |
| Zero same count of largest non-SW | 10.6243 | 0.0009 |
| Zero same count of random weights | 10.6243 | 0.0019 |

Zeroing the super weight more than **doubles** perplexity (about 10.6 → 23.9) and turns a
sensible greedy completion into digit salad. Zeroing a same-sized set of the largest
*non*-super weights leaves perplexity at 10.62 — visually identical completions. Random
zeros look the same. Importance is not magnitude. See `figures/02_ablation_ppl.png`.

Restoring the *super activation* after zeroing the weight (paper Table 1, Prune SW,+SA) was
skipped on the MLX path: it needs a surgical residual inject we did not wire. Logged in
`DECISIONS.md`.

## Mapping sensitivity, then spending bits

For every quantizable Linear (`q,k,v,o,gate,up,down` × 28 layers) and every bit width in
{2,3,4,8}, we quantize *only that module* (SW protected, fake RTN), measure mean token
KL(fp ‖ modified) on the calibration set, and append a line to `results/sensitivity.jsonl`.
That is 784 forward measurements.

Weight-error proxy Spearman vs KL: **0.8420**. The 3-bit heatmap
(`figures/03_sensitivity_heatmap_3bit.png`) is not flat.

Treat each module as a knapsack item with choices in {2,3,4,8}. Cost = effective bytes
(bits + scale/zero overhead). Objective = minimize Σ calibration KL. Sweep target effective
bits/weight from ~2.5 to ~6.

**Additivity is leaky** — at aggressive budgets predicted Σ KL underestimates joint damage.
The Pareto plot uses measured eval perplexity, not the prediction (`figures/07_additivity.png`).

### Fake-quant headline (research only)

Held-out 32×1024: uniform 4-bit (protect) ppl **12.802** at ~4.500 ebpw; knapsack @4.5
ppl **12.035** at ~4.499 ebpw — about **0.77 perplexity** better. Random allocations at
similar budgets land in the mid-40s to 50s. Mixed precision alone is not enough; *where*
the bits go matters.

That is a research result. Fake quant dequantizes before matmul. It does **not** prove
deployment wins. So we shipped the map through MLX.

## Making it real: packed MLX checkpoints

mlx-lm's `quantize_model` accepts a `quant_predicate` that returns either a bool or a dict
of `{bits, group_size, mode}` per module path. The knapsack alloc uses research names
`layers.N.*`; MLX wants `model.layers.N.*`. Remap, export, save.

Three checkpoints (rebuild with `python scripts/phase5_genuine_quant.py`):

| Tag | Disk size | MLX bits/weight | Packed? |
|---|---:|---:|---|
| Uniform INT4 | 979.7 MB | 4.501 | yes (`uint32`) |
| Knapsack @4.5 | 979.4 MB | 4.500 | yes — bits {3:46, 4:131, 8:20} |
| Uniform INT3 | 764.6 MB | 3.501 | yes |

Reload works. Remaining float Linears: zero. Embeddings sit at the uniform width (they were
never knapsack items). MLX affine kernels do **not** implement our SW protect — documented
discrepancy, closest faithful mapping.

## Does the win survive real kernels?

Identical hardware, backend, prompts, and WikiText-2 test chunks (32×1024, seed 43). Warmup
before throughput. Loading timed separately from inference. Medians over 5 trials.

| Method | PPL ↓ | KL ↓ | Prefill ↑ | Decode ↑ | TTFT ↓ | Peak mem |
|---|---:|---:|---:|---:|---:|---:|
| Uniform INT4 | 12.21 | 0.228 | 6431 tok/s | 218.9 | 80 ms | 1.66 GB |
| Knapsack @4.5 | **11.79** | **0.202** | 6275 | 216.7 | 82 ms | 1.66 GB |
| Uniform INT3 | 28.43 | 1.102 | 6258 | 250.1 | 82 ms | 1.42 GB |

At matched ~980 MB, knapsack still wins: **0.42 perplexity** and lower KL. Decode costs
about **1%** — mixed-bit dispatch is real but small. INT3 is smaller and faster on decode,
but quality collapses under MLX's 3-bit affine path (worse than our fake u3 — different
kernel, reported honestly).

Figures: `08_genuine_quality_vs_size.png`, `09_genuine_throughput.png`,
`10_genuine_memory.png`. Source: `results/phase6_benchmark.json`.

Fake vs genuine absolute ppls differ (12.80→12.21 for u4; 12.03→11.79 for knapsack). Ranking
holds. The fake-quant gap overstated the genuine gap slightly — expected when the allocator
was tuned on a surrogate objective.

## Is 0.42 just noise?

We doubled the eval set to 64 matched sequences and bootstrapped the perplexity gap 5000
times. Point estimate drops a bit (0.36) — different draw, same seed family — but the 95%
interval sits at **[0.27, 0.46]** with **zero** bootstrap samples where uniform wins.
Knapsack has lower mean NLL on about **80%** of sequences. Odd/even splits agree. The gap
is small; it is not a fluke.

## A second architecture

`HuggingFaceTB/SmolLM2-360M` is a Llama-family model, not a Qwen. Same recipe: calibrate,
estimate per-module KL, knapsack at 4.5 effective bits, pack with MLX, evaluate on identical
tokens. Checkpoints land at **207.187 MB** for both uniform INT4 and knapsack — as matched
as disk gets.

On 32 sequences the CI still kisses zero. On **64×1024** it does not: ΔPPL ≈ **0.18**,
CI **[0.06, 0.32]**. Same sign, smaller effect. Honest caveat: only about half the Smol
sequences improve; the mean moves, the majority vote is weak. Still a real cross-family
replication under genuine kernels.

## Random is not a strategy

Reshuffling knapsack's bit labels looks like a matched baseline until you notice module
sizes differ — high bits on fat layers bloat the checkpoint. The fair test targets the
**same byte budget**. Five budget-matched random allocations scored perplexities from
**22 to 40**. The weight-error proxy knapsack, under that same budget, lands near uniform
INT4 (**12.18**). Only the **KL** objective buys the **11.79**. Sensitivity guidance is
doing the work; magnitude-ish proxies are not enough.

The primary super-weight coordinate is stable across prompt leave-one-outs. The genuine
MLX path still never protects it. The quantization win does not depend on that single
scalar staying in fp16.

## Caveats

1. Fake-quant numbers are research; genuine numbers are deployment-relevant on MLX only.
2. Bootstrap assumes exchangeable sequences; not a leaderboard claim.
3. No SW protect in genuine path; embeddings force-quantized outside the knapsack.
4. Smol's gain is smaller and less consistent sequence-by-sequence than Qwen's.
5. Additivity remains a convenient lie with a known failure mode at low budgets.
6. We did not re-fit the knapsack on measured MLX damage, nor try GPTQ/AWQ.

## Takeaway

Super weights are real enough to find with an activation scan and destructive enough that
magnitude-matched controls do not match their ablation. The sensitivity map turns that local
fact into a global bit budget. On fake quant, the knapsack beat uniform 4-bit by ~0.77 ppl.
After exporting through MLX's packed affine kernels onto a 24GB Apple Silicon box, the same
allocation still beats uniform INT4 by ~0.4 ppl at essentially identical disk size, with a
~1% decode tax — and the gap survives bootstrap, a second architecture, and budget-matched
random controls that completely fall apart.

That is the bar we care about: not a prettier Pareto of dequantized floats, but a checkpoint
you can reload, measure, and run.

```bash
python scripts/phase5_genuine_quant.py
python scripts/phase6_benchmark.py
python scripts/check_genuine.py
# extension
./watchdog/run.sh python scripts/phase8_stats.py --n 64
./watchdog/run.sh python scripts/phase9_second_model.py
./watchdog/run.sh python scripts/phase10b_budget_random.py
```
