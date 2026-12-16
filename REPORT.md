# REPORT: Super Weights & the Optimal Bit Budget

## Setup

- **Primary:** `Qwen/Qwen3-1.7B-Base` (MLX / mlx-lm, bf16 weights)
- **Validation:** `allenai/OLMo-1B-0724-hf` via `transformers` (detection only)
- **Fake quant (phases 0–3):** asymmetric group-wise RTN; default group_size=64; bits ∈ {2,3,4,8}; SW protect where noted
- **Genuine quant (phases 5–6):** MLX affine packed kernels via `quant_predicate`; group_size=64; no SW protect
- **Cal:** WikiText-2 TRAIN, 8×512; **Eval:** WikiText-2 TEST (phase0 full 64×1024; ablations 16×1024; phase3/6 32×1024)
- **Seed:** 42. Hardware: Apple Silicon, 24GB unified memory.
- Stack: see `requirements.txt`. Decisions/compromises: `DECISIONS.md`.

---

# Part A — Fake-quant research (phases 0–4)

These numbers use dequant-before-matmul. They are **not** deployment measurements.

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

## Knapsack vs baselines (held-out eval, fake-quant)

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

## Headline matched-size comparison (fake-quant)

- Uniform 4-bit + protect: ppl=12.802, eff_bits=4.500
- Knapsack @4.5: ppl=12.035, eff_bits=4.499
- **Δppl (uniform − knapsack) = 0.768** at matched ~4.5 ebpw
- At ~3.5 ebpw: knapsack ppl=18.858 vs uniform-3 ppl=21.922

---

# Part B — Genuine MLX mixed-precision (phases 5–7)

Implementation: `src/mlx_quant.py`, `scripts/phase5_genuine_quant.py`, `scripts/phase6_benchmark.py`.  
Source of truth: `results/phase5_genuine_quant.json`, `results/phase6_benchmark.json`.

## Mapping from knapsack → MLX

- Research alloc keys `layers.N.module` remapped to `model.layers.N.module`.
- Predicate returns `{bits, group_size: 64, mode: "affine"}` per module.
- Embeddings quantized at 4-bit for u4/knapsack (3-bit for u3); embeddings were **not** knapsack items.
- **Discrepancy:** MLX affine quant has no per-weight SW protect. Fake-quant phases did.
- Weights verified as packed `uint32` `QuantizedLinear` / `QuantizedEmbedding` (not float fake-quant).

## Checkpoints (disk)

| Tag | Path | Bytes | MB | MLX bpw | Bit hist |
|---|---|---:|---:|---:|---|
| uniform_int4 | `checkpoints/qwen3-1.7b-uniform-int4` | 979,676,996 | 979.7 | 4.501 | {4: 197} |
| knapsack_4_5 | `checkpoints/qwen3-1.7b-knapsack-4.5` | 979,422,930 | 979.4 | 4.500 | {3: 46, 4: 131, 8: 20} |
| uniform_int3 | `checkpoints/qwen3-1.7b-uniform-int3` | 764,591,844 | 764.6 | 3.501 | {3: 197} |

All three reload successfully. Knapsack and uniform INT4 match size within **0.03%**.

## Quality (identical 32×1024 WikiText-2 test)

FP16 baseline ppl on same eval: **9.777**

| Method | PPL ↓ | KL(fp‖q) ↓ |
|---|---:|---:|
| Uniform INT4 | 12.2123 | 0.2277 |
| Knapsack @4.5 | **11.7929** | **0.2022** |
| Uniform INT3 | 28.4318 | 1.1021 |

- **Δppl (uniform INT4 − knapsack) = 0.419** at matched ~980 MB
- Ranking matches fake-quant (knapsack better than uniform-4). Absolute ppls differ (expected: different kernels, no SW protect).
- Uniform INT3 genuine is **worse** than fake u3 (28.4 vs 21.9) — MLX 3-bit affine ≠ our fake RTN; still useful as a smaller/faster baseline.

## Throughput (median of 5 trials after 1 warmup; 512 prompt + 128 gen)

| Method | Prefill tok/s ↑ | Decode tok/s ↑ | TTFT ms ↓ | Peak mem GB ↓ |
|---|---:|---:|---:|---:|
| Uniform INT4 | 6430.8 | 218.9 | 80.0 | 1.66 |
| Knapsack @4.5 | 6274.8 | 216.7 | 82.0 | 1.66 |
| Uniform INT3 | 6257.6 | 250.1 | 82.3 | 1.42 |

Knapsack prefill ~2.4% slower, decode ~1.0% slower vs uniform INT4 — small mixed-precision dispatch cost. INT3 decode is faster and uses less peak memory.

Load RSS deltas (process RSS after load − before): FP16 ~3.60 GB; u4 ~0.29 GB; peak MLX during load ~0.97 GB for u4.

## Fake vs genuine consistency

| Method | Fake ppl | Genuine ppl | Fake KL | Genuine KL | Size (MB) |
|---|---:|---:|---:|---:|---:|
| Uniform 4-bit | 12.8021 | 12.2123 | 0.1960 | 0.2277 | 979.7 |
| Knapsack @4.5 | 12.0345 | 11.7929 | 0.1452 | 0.2022 | 979.4 |
| Uniform 3-bit | 21.9219 | 28.4318 | 0.7794 | 1.1021 | 764.6 |

Figures: `08_genuine_quality_vs_size.png`, `09_genuine_throughput.png`, `10_genuine_memory.png`.

## Verdict

**Sensitivity-guided knapsack allocation translates into a practically useful genuine quantized system on this model:** at essentially identical checkpoint size (~980 MB), knapsack packed mixed precision beats uniform INT4 on perplexity and KL, with only a ~1% decode throughput penalty. The original fake-quant advantage was directionally correct; the genuine gap is smaller (~0.42 vs ~0.77 ppl) but still real and measured.

---

---

# Part C — Autonomous extension (phases 8–12)

Source of truth: `results/phase8_stats.json`, `phase9_*.json`, `phase10*.json`, `phase12_sw_stability.json`.  
Execution log: `AUTONOMOUS_RUN.md`. Correctness audit: `FINAL_AUDIT.md`.

## Statistical validation (Qwen3-1.7B, genuine)

Matched WikiText-2 test tokens, seed 43. Per-sequence mean NLL; 5000× bootstrap on ΔPPL = PPL(u4) − PPL(kn).

| Eval | FP16 | U4 | KN | ΔPPL | 95% CI | P(Δ≤0) | Seq win frac |
|---|---:|---:|---:|---:|---|---:|---:|
| N=64×1024 | 9.978 | 12.443 | 12.082 | **0.361** | [0.268, 0.459] | **0.0** | 0.797 |
| Phase6 N=32×1024 (prior) | 9.777 | 12.212 | 11.793 | 0.419 | — | — | — |

Odd/even splits and smaller subsets all have CIs excluding 0. **The ~0.4 PPL gain is statistically robust on this model.**

## Second architecture (SmolLM2-360M, Llama, genuine MLX)

Full pipeline: sensitivity → knapsack@4.5 → packed checkpoints → matched eval.

| Method | MB | PPL (N=32) |
|---|---:|---:|
| FP16 | — | 12.74 |
| Uniform INT4 | 207.187 | 17.18 |
| Knapsack @4.5 | 207.187 | 16.99 |
| Uniform INT3 | (smaller) | 68.20 |

Size match essentially exact (rel diff ~3×10⁻⁷).

Larger eval (`phase9b_smol_stats.json`):

| Eval | ΔPPL | 95% CI | P(Δ≤0) | Win frac |
|---|---:|---|---:|---:|
| N=32×1024 | 0.191 | [−0.008, 0.406] | 0.032 | 0.50 |
| **N=64×1024** | **0.184** | **[0.062, 0.320]** | **0.0014** | 0.47 |
| N=128×512 | 0.355 | [0.218, 0.493] | 0.0 | 0.63 |

**Direction replicates.** Caveat: on Smol, mean PPL improves but only ~half of sequences improve at N=64.

## Stronger genuine baselines (Qwen)

### Bit-multiset reshuffle (phase10) — size not preserved

Same *counts* of {3,4,8}-bit modules as knapsack, randomly / greedily reassigned. Unequal module sizes ⇒ checkpoint MB drifts (991–1093 MB vs knapsack 979).

| Method | MB | PPL |
|---|---:|---:|
| Knapsack | 979.4 | **11.79** |
| Uniform INT4 | 979.7 | 12.21 |
| Best of 5 label-random | ≥991 | 12.41 |
| Magnitude rank | 1093 | 12.65 |
| Weight-error rank | 1093 | 12.71 |
| KL@3 rank (no byte DP) | 1071 | 11.62† |
| Heuristic down/first/last | 866 | 15.66 |

†Better PPL but **+9% size** — not a matched-size win.

### Byte-budget matched (phase10b) — fair

`random_alloc` / proxy knapsack under the same ~4.5 ebpw byte budget; measured disk ~964–994 MB.

| Method | MB | PPL |
|---|---:|---:|
| Knapsack (KL objective) | 979.4 | **11.79** |
| Uniform INT4 | 979.7 | 12.21 |
| Weight-error proxy knapsack | 979.2 | 12.18 |
| Best of 5 budget-random | ~994 | **21.68** |
| Mean budget-random | — | 30.93 |

**Knapsack beats all budget-matched random seeds by a large margin.** KL as the knapsack cost beats weight-error proxy at matched size.

## Super-weight detection stability (phase12)

Primary SW `(2, 1793, 1821)` stable under leave-one-out prompts and random 2-prompt subsets (overlap 1.0). Genuine MLX path still has **no SW protect** — the knapsack gain does not require protecting that coordinate in the kernel.

## Systems

Phase6 throughput/memory stand. No custom Metal kernels. Watchdog used; swap % often high historically, available RAM ~12 GB, no thermal critical stops.

## Updated limitations

1. Fake quantization (Part A) ≠ packed kernels.
2. Bootstrap assumes sequence-level exchangeability.
3. Super-activation restore still skipped on MLX.
4. Additivity of per-layer KL remains approximate.
5. Genuine path: no SW protect; embeddings outside knapsack.
6. Smol win is smaller and sequence-level less consistent than Qwen.
7. Group-size / genuine-damage objective not re-optimized.
8. Models ≥7B not attempted on 24 GB.

## Updated surprises

1–6 as in Part B, plus:
7. Budget-matched random collapses (PPL 22–40) — sensitivity guidance is not optional.
8. Weight-error proxy knapsack ≈ uniform INT4; KL objective is what buys the 0.4 PPL.
9. Second architecture confirms sign; effect size roughly half of Qwen’s.

## Checklist (extension)

- [x] Bootstrap CIs on Qwen N=64
- [x] Second-model genuine MLX pipeline (SmolLM2-360M)
- [x] Size-matched cross-model eval + larger-N stats
- [x] Budget-matched random + proxy knapsack
- [x] SW detection stability
- [x] Figures 11–19 / 13b
- [x] FINAL_AUDIT / AUTONOMOUS_RUN
- [x] REPORT / BLOG / README / DECISIONS updated
- [x] Git commit + push
