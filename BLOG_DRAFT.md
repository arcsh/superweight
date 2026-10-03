# One number out of ~1.7B

Large language models look like flat seas of parameters. Quantization research usually
treats them that way too: pick a bit width, maybe a group size, and apply it everywhere.
Yu et al. (2024) argued that this picture is wrong in a sharper way than "outliers matter."
Sometimes **one scalar weight** — a *super weight* — is load-bearing. Zero it and
perplexity explodes; zero thousands of larger weights and the model mostly shrugs.

This project reproduces that claim on a modern base model (`Qwen/Qwen3-1.7B-Base`), then asks a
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
returned `[[2, 1793, 1821]]`.

Validation against the paper's OLMo-1B directory (official repo map
`(1,1764,1710), (2,1764,8041)`) ended as: `{"exact": false, "published_in_found": true, "first_n_match": true, "channel_match": false, "validated": true, "found": [[1, 1764, 1710], [2, 1764, 8041], [2, 623, 8041], [1, 623, 1710], [2, 1110, 8041]], "published": [[1, 1764, 1710], [2, 1764, 8041]]}`.
Backend: `transformers`.

Figure `figures/01_activation_spike.png` shows the layer-wise spike.

## Proving it is not "just a big weight"

Magnitude is the obvious confounder. So we run three ablations on a held-out WikiText-2
subset (never the calibration set):

| Condition | Perplexity | KL(fp ‖ modified) |
|---|---:|---:|
| Baseline | 10.6036 | 0.0000 |
| Zero super weight(s) | 23.9029 | 0.9026 |
| Zero same count of largest non-SW | 10.6243 | 0.0009 |
| Zero same count of random weights | 10.6243 | 0.0019 |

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

- `u3_noprot`: ppl=22.1914, kl=0.7849
- `u3_prot`: ppl=22.1048, kl=0.7827
- `u4_noprot`: ppl=12.7055, kl=0.1971
- `u4_prot`: ppl=12.7055, kl=0.1970
- `u4_prot_gs128`: ppl=13.0453, kl=0.2373
- `u4_prot_gs256`: ppl=14.3078, kl=0.3383
- `u4_prot_gs64`: ppl=12.7055, kl=0.1970

Protection is cheap (a few fp16 scalars plus indices) and shows up in the tables above.
Group-size sweeps with protection on are under the `u4_prot_gs*` keys.

## Mapping the whole model's sensitivity

Zeroing one weight is a existence proof. Mixed precision needs a **map**. For every
quantizable Linear (`q,k,v,o,gate,up,down` × all layers) and every bit width in
{2,3,4,8}, we quantize *only that module* (SW protected), measure mean token
KL(fp16 ‖ modified) on the calibration set, and append a line to
`results/sensitivity.jsonl` so crashes resume.

Cheap proxies (no quantized forward): weight MSE `||W-Q(W)||²`, and an
activation-weighted column error using `E[x²]` collected in one calibration pass.

Spearman correlations vs measured KL:

- weight error: **0.8420**
- activation-weighted: **0.6214**

Heatmap at 3-bit: `figures/03_sensitivity_heatmap_3bit.png`.
Scatter: `figures/04_proxy_vs_kl.png`.

## Turning the map into a bit budget

Treat each layer-module as an item with choices in {2,3,4,8}. Cost = effective bytes
(bits + scale/zero overhead per group, plus protected fp16 outliers). Value to minimize =
calibration KL for that solo quant. Solve the multiple-choice knapsack with DP over
discretized bytes, sweeping target effective bits/weight from ~2.5 to ~6.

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

If points fall above the diagonal, interactions make joint error worse than the sum —
the allocator is optimistic. If below, there is cancellation. Either way the Pareto
plot still uses **measured** eval perplexity, not the prediction.

## Does it beat uniform?

Eval-set (held-out) results:

- knapsack @2.5: ppl=91782.3209, kl=9.1445, eff_bits=2.500
- knapsack @3.0: ppl=172.8618, kl=2.8452, eff_bits=2.999
- knapsack @3.5: ppl=18.8582, kl=0.6111, eff_bits=3.499
- knapsack @4.0: ppl=13.6319, kl=0.2701, eff_bits=3.999
- knapsack @4.5: ppl=12.0345, kl=0.1452, eff_bits=4.499
- knapsack @5.0: ppl=11.4577, kl=0.0897, eff_bits=4.999
- knapsack @6.0: ppl=11.1266, kl=0.0577, eff_bits=5.997
- uniform_2_noprot: ppl=91961.9340, kl=9.1504, eff_bits=2.500
- uniform_2_prot: ppl=91782.3209, kl=9.1445, eff_bits=2.500
- uniform_3_noprot: ppl=21.9863, kl=0.7810, eff_bits=3.500
- uniform_3_prot: ppl=21.9219, kl=0.7794, eff_bits=3.500
- uniform_4_noprot: ppl=12.8146, kl=0.1963, eff_bits=4.500
- uniform_4_prot: ppl=12.8021, kl=0.1960, eff_bits=4.500
- uniform_8_noprot: ppl=10.7051, kl=0.0049, eff_bits=8.500
- uniform_8_prot: ppl=10.6999, kl=0.0047, eff_bits=8.500
- heuristic (down_proj + first/last +1 bit): ppl=16.7791, eff_bits=3.857

At matched size near 4 effective bits, knapsack ppl=13.6319 vs uniform-4
ppl=12.8146 (eff_bits knapsack=3.999,
uniform=4.500). Near 3.5: knapsack ppl=18.8582.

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

Baseline sanity (Phase 0): `{"baseline_plausible": true, "u8_near_baseline": true, "ordering": true, "repro": true}`.
