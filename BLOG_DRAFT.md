# One number out of ~1.7B

Large language models look like flat seas of parameters. Quantization research usually
treats them that way too: pick a bit width, maybe a group size, and apply it everywhere.
Yu et al. (2024) argued that this picture is wrong in a sharper way than "outliers matter."
Sometimes **one scalar weight** — a *super weight* — is load-bearing. Zero it and generation
collapses; zero thousands of larger weights and the model mostly shrugs.

This project reproduces that claim on a modern base model (`Qwen/Qwen3-1.7B-Base`), then asks
a follow-up the paper only touches: if we can measure which layers hate low precision, can a
knapsack-style bit budget beat uniform quantization on the quality–memory frontier?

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
`DECISIONS.md`. On Llama-7B the paper saw only partial recovery anyway — both the weight and
the activation deserve care.

## Why quantization kills it (and what protection buys)

Round-to-nearest with group scales is dominated by outliers inside a group. A super weight
can inflate the scale, crushing the rest of the group — or itself get rounded into mush.
We compare uniform 3-bit and 4-bit RTN with and without protection: exclude the SW when
computing scales, quantize, then write the original value back.

- `u3_noprot`: ppl=22.1914, kl=0.7849
- `u3_prot`: ppl=22.1048, kl=0.7827
- `u4_noprot`: ppl=12.7055, kl=0.1971
- `u4_prot`: ppl=12.7055, kl=0.1970
- `u4_prot_gs128`: ppl=13.0453, kl=0.2373
- `u4_prot_gs256`: ppl=14.3078, kl=0.3383
- `u4_prot_gs64`: ppl=12.7055, kl=0.1970

On this model at group size 64, protection alone moves 3/4-bit perplexity only a little —
the SW is critical when *zeroed*, but a single protected outlier is not enough to fix
uniform low-bit RTN. Larger groups with protection still degrade (`u4_prot_gs256` is worse
than `gs64`), which matches the paper's intuition that block size and outlier handling
interact. The bigger lever turns out to be **which layers** get bits, not only whether one
scalar is held out.

## Mapping the whole model's sensitivity

Zeroing one weight is an existence proof. Mixed precision needs a **map**. For every
quantizable Linear (`q,k,v,o,gate,up,down` × 28 layers) and every bit width in {2,3,4,8},
we quantize *only that module* (SW protected), measure mean token KL(fp ‖ modified) on the
calibration set, and append a line to `results/sensitivity.jsonl` so crashes resume.
That is 784 forward measurements.

Cheap proxies (no quantized forward): weight MSE `||W−Q(W)||²`, and an activation-weighted
column error using `E[x²]` collected in one calibration pass.

Spearman correlations vs measured KL:

- weight error: **0.8420**
- activation-weighted: **0.6214**

Weight error alone is a strong ranker (ρ≈0.84). The heatmap at 3-bit
(`figures/03_sensitivity_heatmap_3bit.png`) is not flat: some `down_proj` and late MLP
blocks hurt far more than early attention projections. Scatter:
`figures/04_proxy_vs_kl.png`.

## Turning the map into a bit budget

Treat each layer-module as an item with choices in {2,3,4,8}. Cost = effective bytes
(bits + scale/zero overhead per group, plus protected fp16 outliers). Objective = minimize
the sum of calibration KLs. Solve the multiple-choice knapsack with DP over discretized
bytes, sweeping target effective bits/weight from ~2.5 to ~6.

### Additivity — reported honestly

Knapsack assumes KL adds across modules. Reality is messier. For each solved config we
compare predicted Σ KL to measured KL of the *full* mixed-precision model on the
calibration set (`figures/07_additivity.png`):

- target 2.5: predicted=3.6310, measured=8.9297
- target 3.0: predicted=1.7667, measured=2.7930
- target 3.5: predicted=0.9970, measured=0.6172
- target 4.0: predicted=0.6564, measured=0.2882
- target 4.5: predicted=0.5051, measured=0.1536
- target 5.0: predicted=0.4414, measured=0.1060
- target 6.0: predicted=0.3829, measured=0.0753

At aggressive budgets the predictor is optimistic (joint error larger than the sum). At
milder budgets the gap shrinks. Either way the Pareto plot uses **measured** eval
perplexity, not the prediction. That honesty matters: an allocator that trusts additivity
blindly will over-claim.

## Does it beat uniform?

Held-out eval results (32×1024 WikiText-2 test chunks):

- knapsack @2.5: ppl=91782.321, kl=9.1445, eff_bits=2.500
- knapsack @3.0: ppl=172.862, kl=2.8452, eff_bits=2.999
- knapsack @3.5: ppl=18.858, kl=0.6111, eff_bits=3.499
- knapsack @4.0: ppl=13.632, kl=0.2701, eff_bits=3.999
- knapsack @4.5: ppl=12.035, kl=0.1452, eff_bits=4.499
- knapsack @5.0: ppl=11.458, kl=0.0897, eff_bits=4.999
- knapsack @6.0: ppl=11.127, kl=0.0577, eff_bits=5.997
- uniform_2_noprot: ppl=91961.934, kl=9.1504, eff_bits=2.500
- uniform_2_prot: ppl=91782.321, kl=9.1445, eff_bits=2.500
- uniform_3_noprot: ppl=21.986, kl=0.7810, eff_bits=3.500
- uniform_3_prot: ppl=21.922, kl=0.7794, eff_bits=3.500
- uniform_4_noprot: ppl=12.815, kl=0.1963, eff_bits=4.500
- uniform_4_prot: ppl=12.802, kl=0.1960, eff_bits=4.500
- uniform_8_noprot: ppl=10.705, kl=0.0049, eff_bits=8.500
- uniform_8_prot: ppl=10.700, kl=0.0047, eff_bits=8.500
- heuristic (down_proj + first/last +1 bit): ppl=16.779, eff_bits=3.857

**Matched-size headline:** uniform 4-bit (with protection) sits at ~4.500
effective bits/weight with ppl **12.802**. Knapsack at target 4.5
uses ~4.499 bits with ppl **12.035** —
about **0.77 perplexity better** at the same memory.
At ~3.5 ebpw the gap vs uniform-3 is larger still (knapsack 18.9 vs
uniform-3 21.9).

Random allocations at similar budgets land in the mid-40s to 50s perplexity — mixed precision
alone is not enough; *where* the bits go matters. The simple heuristic (boost down_proj and
edge layers) helps versus uniform-3 but loses to the knapsack. Pareto:
`figures/05_pareto.png`. Bit maps at ~3.5 and ~4 ebpw: `figures/06_bit_allocation.png`.

Sanity gates on the harness itself (Phase 0): baseline ppl on full eval was
10.00; uniform 8-bit stayed within ~1% with near-zero KL; ordering
`ppl(8)<ppl(4)<ppl(3)<ppl(2)` held; re-runs matched. Those gates are what make the Pareto
numbers trustworthy inside this repo.

## Caveats

1. **Fake quant only.** Weights are dequantized back to bf16 before matmul. Real int kernels
   and pack layouts can move both quality and memory.
2. **Laptop budgets.** Calibration and eval subsets were sized for a 24GB Apple Silicon box
   and phase time boxes; absolute perplexities are comparable *within* this harness, not
   against published WikiText leaderboards with different tokenization or context.
3. **Additivity is leaky.** The knapsack objective is a convenient surrogate. When predicted
   and measured KL diverge, trust the measured Pareto points.
4. **One modern primary model** in the full pipeline; validation is detection-focused on
   OLMo-1B. A second modern family was time-boxed out of the full knapsack loop.
5. **Protection ≠ allocation.** Holding out the SW helps the paper's RTN story; on Qwen3-1.7B
   at gs=64 the bigger win was spending bits according to the sensitivity map.

## Takeaway

Super weights are real enough to find with a single-pass activation scan, destructive enough
that magnitude-matched controls do not match their ablation, and useful as protected outliers
under RTN. The sensitivity map turns that local fact into a global bit budget: not every layer
wants the same precision, and a knapsack over measured KL is a concrete way to spend bits
where they buy the most. On this run, that allocator beats uniform 4-bit at matched effective
size by roughly three-quarters of a perplexity point — and beats careless mixed precision by
a mile. Whether the Pareto win survives real quantized kernels is the next experiment; the
map and the solver are ready.

Phase 0 sanity: `{"baseline_plausible": true, "u8_near_baseline": true, "ordering": true, "repro": true}`.


## What we would do next

Export the knapsack bit map through mlx-lm's quantization predicate and measure *real*
resident memory and decode tokens/s against uniform 4-bit — Phase 3 left that optional
path on the table once the fake-quant Pareto was clear. Re-run the sensitivity sweep on a
second modern family (we kept SmolLM2-360M as a candidate) to see whether the same modules
stay expensive. And wire the paper's super-activation restore ablation properly: if restoring
the spike recovers only part of the loss here as it did for Llama-7B, that strengthens the
claim that super weights do more than mint one huge activation.
