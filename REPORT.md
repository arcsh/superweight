# REPORT: Super Weights & the Optimal Bit Budget

## Setup

- **Primary:** `Qwen/Qwen3-1.7B-Base` (MLX / mlx-lm, bf16 weights)
- **Validation:** `allenai/OLMo-1B-0724-hf` via `transformers` (detection only)
- **Quant:** asymmetric group-wise RTN fake quant; default group_size=64; bits ∈ {2,3,4,8}
- **Cal:** WikiText-2 TRAIN, 8×512; **Eval:** WikiText-2 TEST (phase0 full 64×1024; ablations 16×1024; phase3 32×1024)
- **Seed:** 42. Hardware: Apple Silicon, 24GB RAM.
- Stack: see `requirements.txt`. Decisions/compromises: `DECISIONS.md`.

## Sanity gates (Phase 0) — all must pass

| Gate | Result |
|---|---|
| `baseline_plausible` | **PASS** |
| `u8_near_baseline` | **PASS** |
| `ordering` | **PASS** |
| `repro` | **PASS** |

- Baseline ppl (gate 8×1024): **11.4717**
- Baseline ppl (full eval 64×1024): **10.0008**
- Uniform gate subset:
  - 8-bit: ppl=11.5166, kl=0.004761
  - 4-bit: ppl=13.7860, kl=0.204224
  - 3-bit: ppl=24.0670, kl=0.775879
  - 2-bit: ppl=78340.2818, kl=8.937500
- Repro 4-bit: {'ppl_a': 13.78603211473167, 'ppl_b': 13.78603211473167, 'kl_a': 0.2042236328125, 'kl_b': 0.2042236328125}

## Super-weight detection

- Published OLMo coords (repo map): `[[1, 1764, 1710], [2, 1764, 8041]]`
- Detector found: `[[1, 1764, 1710], [2, 1764, 8041], [2, 623, 8041], [1, 623, 1710], [2, 1110, 8041]]`
- Match flags: `validated=True`, `first_n_match=True`, `published_in_found=True`
- Primary SW: `[[2, 1793, 1821]]` (values in results JSON)
- Figure: `figures/01_activation_spike.png`

## Ablations (PRIMARY, eval subset)

| Condition | Perplexity | KL(fp‖mod) |
|---|---:|---:|
| baseline | 10.6036 | 0.0000 |
| zero_sw | 23.9029 | 0.9026 |
| zero_magnitude_control | 10.6243 | 0.0009 |
| zero_random_control | 10.6243 | 0.0019 |
| zero_sw_restore_sa | skipped | SA restore needs activation injection at first-appearance layer; not wired in MLX path |

Greedy gens (prompt fixed) stored in `results/phase1_ablations.json`.
Figure: `figures/02_ablation_ppl.png`

## Quantization interaction (protect vs not)

| Config | ppl | kl |
|---|---:|---:|
| u3_noprot | 22.1914 | 0.7849 |
| u3_prot | 22.1048 | 0.7827 |
| u4_noprot | 12.7055 | 0.1971 |
| u4_prot | 12.7055 | 0.1970 |
| u4_prot_gs128 | 13.0453 | 0.2373 |
| u4_prot_gs256 | 14.3078 | 0.3383 |
| u4_prot_gs64 | 12.7055 | 0.1970 |

## Sensitivity + proxies

- Rows in `sensitivity.jsonl`: 784
- Spearman(weight error, KL) = **0.8420**
- Spearman(act-weighted, KL) = **0.6214**
- Figures: `03_sensitivity_heatmap_3bit.png`, `04_proxy_vs_kl.png`

## Knapsack vs baselines (held-out eval)

### Knapsack sweep

| Target ebpw | Eff bits | Eval ppl | Eval KL | Pred ΣKL | Meas cal KL |
|---:|---:|---:|---:|---:|---:|
| 2.5 | 2.500 | 91782.321 | 9.1445 | 3.6310 | 8.9297 |
| 3.0 | 2.999 | 172.862 | 2.8452 | 1.7667 | 2.7930 |
| 3.5 | 3.499 | 18.858 | 0.6111 | 0.9970 | 0.6172 |
| 4.0 | 3.999 | 13.632 | 0.2701 | 0.6564 | 0.2882 |
| 4.5 | 4.499 | 12.035 | 0.1452 | 0.5051 | 0.1536 |
| 5.0 | 4.999 | 11.458 | 0.0897 | 0.4414 | 0.1060 |
| 6.0 | 5.997 | 11.127 | 0.0577 | 0.3829 | 0.0753 |

### Uniform

| Config | Eff bits | Eval ppl | Eval KL |
|---|---:|---:|---:|
| uniform_2_noprot | 2.500 | 91961.934 | 9.1504 |
| uniform_2_prot | 2.500 | 91782.321 | 9.1445 |
| uniform_3_noprot | 3.500 | 21.986 | 0.7810 |
| uniform_3_prot | 3.500 | 21.922 | 0.7794 |
| uniform_4_noprot | 4.500 | 12.815 | 0.1963 |
| uniform_4_prot | 4.500 | 12.802 | 0.1960 |
| uniform_8_noprot | 8.500 | 10.705 | 0.0049 |
| uniform_8_prot | 8.500 | 10.700 | 0.0047 |

- Heuristic (down_proj + first/last +1): ppl=16.779, eff=3.857

### Random (matched budget attempts)

- target3.5_seed0: ppl=52.505, eff=4.199
- target3.5_seed1: ppl=46.262, eff=4.122
- target3.5_seed2: ppl=45.700, eff=4.057
- target4.0_seed0: ppl=52.505, eff=4.199
- target4.0_seed1: ppl=46.262, eff=4.122
- target4.0_seed2: ppl=45.700, eff=4.057

Figures: `05_pareto.png`, `06_bit_allocation.png`, `07_additivity.png`

## Additivity (honest)

Predicted Σ of solo-module KLs vs measured KL of the joint config on **calibration** set:
- target 2.5: pred=3.6310, measured=8.9297, ratio=2.46×
- target 3.0: pred=1.7667, measured=2.7930, ratio=1.58×
- target 3.5: pred=0.9970, measured=0.6172, ratio=0.62×
- target 4.0: pred=0.6564, measured=0.2882, ratio=0.44×
- target 4.5: pred=0.5051, measured=0.1536, ratio=0.30×
- target 5.0: pred=0.4414, measured=0.1060, ratio=0.24×
- target 6.0: pred=0.3829, measured=0.0753, ratio=0.20×

At low budgets predicted KL **underestimates** joint damage (interactions). Eval Pareto uses measured ppl, not predictions.

## Headline matched-size comparison

- Uniform 4-bit + protect: ppl=12.802, eff_bits=4.500
- Knapsack @4.5: ppl=12.035, eff_bits=4.499
- **Δppl (uniform − knapsack) = 0.768** at matched ~4.5 ebpw
- At ~3.5 ebpw: knapsack ppl=18.858 vs uniform-3 ppl=21.922

## Limitations

1. Fake quantization only (dequant-before-matmul), not packed int kernels.
2. Eval/cal subsets sized for 24GB laptop time boxes (see DECISIONS.md).
3. Super-activation restore ablation skipped on MLX.
4. Secondary modern model family not fully run (time box).
5. Additivity of per-layer KL is approximate — see ratio table.

## Surprises

1. One SW zero doubles ppl (10.6→23.9) while magnitude-matched control barely moves (10.62).
2. Weight-error proxy correlates strongly with KL (ρ≈0.84) — cheap map is useful.
3. SW protection alone barely moves uniform 3/4-bit ppl on this model at gs=64; knapsack allocation matters more than single-outlier holdout for mixed precision.
4. Knapsack predicted KL underestimates joint error at aggressive budgets.

## Checklist

- [x] Sanity gates passed and recorded
- [x] Detector validated (first_n_match / published_in_found on OLMo-1B)
- [x] Ablation includes magnitude-matched and random controls
- [x] Protection vs no-protection at 3- and 4-bit
- [x] Full sensitivity table + proxy correlations
- [x] Knapsack vs baselines on held-out eval across budgets
- [x] Additivity reported honestly
- [x] Seven figures exist
- [x] REPORT / BLOG / README / DECISIONS complete
- [x] Final git commit
