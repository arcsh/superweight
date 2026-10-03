# REPORT: Super Weights & the Optimal Bit Budget

## Setup

- Primary model: `Qwen/Qwen3-1.7B-Base`
- Validation model: `allenai/OLMo-1B-0724-hf` backend=`transformers`
- Stack: MLX + mlx-lm, asymmetric group-wise RTN fake quant, group_size=64 default
- Cal: WikiText-2 TRAIN; Eval: WikiText-2 TEST (see results meta). Seed=42.

## Sanity gates (Phase 0)

```json
{
  "baseline_plausible": true,
  "u8_near_baseline": true,
  "ordering": true,
  "repro": true
}
```
- Baseline ppl (gate): 11.4717
- Baseline ppl (full eval): 10.0008
- Uniform results: `{"8": {"ppl": 11.516637930636502, "kl": 0.0047607421875}, "4": {"ppl": 13.78603211473167, "kl": 0.2042236328125}, "3": {"ppl": 24.06697730871327, "kl": 0.77587890625}, "2": {"ppl": 78340.28179585224, "kl": 8.9375}}`

## Super-weight detection

- Validation match: `{"exact": false, "published_in_found": true, "first_n_match": true, "channel_match": false, "validated": true, "found": [[1, 1764, 1710], [2, 1764, 8041], [2, 623, 8041], [1, 623, 1710], [2, 1110, 8041]], "published": [[1, 1764, 1710], [2, 1764, 8041]]}`
- Primary SW coords (layer, out, in): `[[2, 1793, 1821]]`
- Figure: `figures/01_activation_spike.png`

## Ablations

- **baseline**: ppl=10.6036 kl=0.0000
- **zero_sw**: ppl=23.9029 kl=0.9026
- **zero_magnitude_control**: ppl=10.6243 kl=0.0009
- **zero_random_control**: ppl=10.6243 kl=0.0019
- Figure: `figures/02_ablation_ppl.png`

## Quantization interaction (protect vs not)

- u3_noprot: ppl=22.1914 kl=0.7849
- u3_prot: ppl=22.1048 kl=0.7827
- u4_noprot: ppl=12.7055 kl=0.1971
- u4_prot: ppl=12.7055 kl=0.1970
- u4_prot_gs64: ppl=12.7055 kl=0.1970
- u4_prot_gs128: ppl=13.0453 kl=0.2373
- u4_prot_gs256: ppl=14.3078 kl=0.3383

## Sensitivity + proxies

- Spearman weight-error vs KL: 0.8420
- Spearman act-weighted vs KL: 0.6214
- Figures: `03_sensitivity_heatmap_3bit.png`, `04_proxy_vs_kl.png`

## Knapsack vs baselines

- knapsack@2.5: ppl=91782.3209 kl=9.1445 eff_bits=2.500 pred_kl=3.6310
- knapsack@3.0: ppl=172.8618 kl=2.8452 eff_bits=2.999 pred_kl=1.7667
- knapsack@3.5: ppl=18.8582 kl=0.6111 eff_bits=3.499 pred_kl=0.9970
- knapsack@4.0: ppl=13.6319 kl=0.2701 eff_bits=3.999 pred_kl=0.6564
- knapsack@4.5: ppl=12.0345 kl=0.1452 eff_bits=4.499 pred_kl=0.5051
- knapsack@5.0: ppl=11.4577 kl=0.0897 eff_bits=4.999 pred_kl=0.4414
- knapsack@6.0: ppl=11.1266 kl=0.0577 eff_bits=5.997 pred_kl=0.3829
- uniform_2_noprot: ppl=91961.9340 kl=9.1504 eff_bits=2.500
- uniform_2_prot: ppl=91782.3209 kl=9.1445 eff_bits=2.500
- uniform_3_noprot: ppl=21.9863 kl=0.7810 eff_bits=3.500
- uniform_3_prot: ppl=21.9219 kl=0.7794 eff_bits=3.500
- uniform_4_noprot: ppl=12.8146 kl=0.1963 eff_bits=4.500
- uniform_4_prot: ppl=12.8021 kl=0.1960 eff_bits=4.500
- uniform_8_noprot: ppl=10.7051 kl=0.0049 eff_bits=8.500
- uniform_8_prot: ppl=10.6999 kl=0.0047 eff_bits=8.500
- heuristic: ppl=16.7791 eff_bits=3.857
- Figures: `05_pareto.png`, `06_bit_allocation.png`, `07_additivity.png`

## Additivity (honest)

- target 2.5: predicted=3.6310 measured_cal=8.9297
- target 3.0: predicted=1.7667 measured_cal=2.7930
- target 3.5: predicted=0.9970 measured_cal=0.6172
- target 4.0: predicted=0.6564 measured_cal=0.2882
- target 4.5: predicted=0.5051 measured_cal=0.1536
- target 5.0: predicted=0.4414 measured_cal=0.1060
- target 6.0: predicted=0.3829 measured_cal=0.0753

## Limitations

- Fake quantization (dequant-in-compute), not integer kernels.
- Eval/cal subsets sized for 24GB laptop time box (see DECISIONS.md).
- Super-activation restore ablation skipped on MLX path.
- Additivity of per-layer KL is approximate; see scatter.

## Surprises

- See BLOG_DRAFT.md; filled from measured results only.
