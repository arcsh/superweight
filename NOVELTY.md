# Novelty checks (paper extension)

Protocol: arXiv API + opened HTML/PDF abstracts + general web search.  
**Do not invent arXiv IDs.** Parallel-cli unavailable (billing). Semantic Scholar 429 — used sparingly.

---

## Family P0 — Calibration leak + strong baselines

### Queries run

1. arXiv: `all:knapsack AND all:quantization AND all:LLM`
2. arXiv: `all:"fake quantization" AND all:LLM`
3. Web: mixed-precision quantization LLM knapsack sensitivity HAWQ LLM-MQ SliM-LLM
4. Web: IMPQ / CoopQ Shapley 2509.15455
5. Web: BAQ ScaleBITS SignRoundV2 FAMPWQ MXSens Beyond Scalar Sensitivity
6. Installed mlx-lm 0.32.2 CLI: `dynamic_quant`, `gptq`, `awq`, `dwq`, `convert --quant-predicate mixed_*`

### Papers opened (title · id · one line · overlap)

| Paper | arXiv | What it does | Overlap w/ P0 |
|---|---|---|---|
| Survey: Mixed-Precision Quantization for LMs | 2510.16805 | Taxonomy of MPQ for LMs; covers LLM-MQ etc. | Background; we cite for positioning |
| LLM-MQ | (in survey; PDF opened via NICS) | Grad sensitivity + outlier protect + CUDA GEMV | Closest method class; **CUDA not MLX**; we need Apple-Silicon packed baseline gauntlet |
| SliM-LLM | (PMLR / Huang et al.) | Salience-driven group-wise MPQ | Related allocator; different stack |
| CoopQ / IMPQ | 2509.15455 | Shapley interaction-aware layer MPQ (2/4 bit) | Overlaps **P2** more than P0; note for later |
| BAQ | 2506.05664 | Hessian-proxy convex bit allocation | Related; not Apple deploy |
| SignRoundV2 | 2512.04746 | Grad+deviation sensitivity; closes low-bit PTQ gap | Baseline competitor class; Intel auto-round |
| ScaleBITS | 2602.17698 | Hardware-aligned block bitwidth search | Systems angle; different HW |
| MXSens | 2607.17733 | MXINT mixed mantissa by sensitivity | Format-specific; not our affine MLX path |
| Beyond Scalar Sensitivity (CASA) | 2609.25916 | Kronecker Hessian + cross-layer refine MCKP | Strong related for **P1/P2**; proves scalar proxy distortion |
| RAM / spectral-flat probe | 2609.33923 | Data-free probe sensitivity + knapsack byte budget | Closest to our knapsack framing; **data-free**, not C4-cal / MLX packed |
| Yu et al. Super Weight | 2411.07191 | Super-weight detection | Our prior work; detection reused |
| FAMPWQ | 2608.24945 | Fisher-Δ under exact b-bit noise + RL bit alloc | Related sensitivity; GPU/AWQ pipeline |
| Beyond Outliers / NSDS (LMPQ) | 2603.17354 | Data-free dual sensitivity (kurtosis+SVD) → 2/4 layer bits | Data-free competitor; not MLX packed |

### Decision for P0

- **P0a (C4 cal → multi-domain eval):** **NOVEL / INCREMENTAL-BUT-NEEDED.** Calibration–eval distribution mismatch is a known methodology critique; few MPQ papers stress-test **cross-domain survival of a knapsack allocation on genuine packed Apple MLX kernels**. Reframe as robustness of KL-knapsack under cal domain shift, not “first ever cal leak fix.”
- **P0b (mlx dynamic_quant / mixed recipes / GPTQ/AWQ/DWQ / llama.cpp K-quants+imatrix):** **INCREMENTAL-BUT-NEEDED.** Required baselines for a paper; mlx-lm’s own `dynamic_quant` is the critical GO/NO-GO competitor on the same stack. llama.cpp Metal is the cross-runtime relative-degradation baseline.
- **Not claiming:** inventing MPQ or knapsack allocation (HAWQ/LLM-MQ/RAM/CASA already do). Claiming **measured** size-matched gains (or losses) on **genuine MLX affine** vs those baselines under **held-out-domain** eval.

### Gate note

If we lose to `mlx_lm.dynamic_quant` or imatrix K-quants at matched size, main story → analysis (P1/P2 simulation–deployment gap / non-additivity), not “method wins.”

---

## Family P1 — Simulation-to-deployment gap (checked 2026-12-16 before full sweep)

### Queries run
1. Web: fake quantization vs real quantization sensitivity mixed precision LLM MLX Apple Silicon
2. Opened: mlx-lm `dynamic_quant.py` (grad·Δw sensitivity); mlx-optiq sensitivity docs; oQ / axquant Apple MPQ notes; prior CASA/RAM from P0

### Papers / systems opened
| Source | What | Overlap |
|---|---|---|
| mlx-lm dynamic_quant | Grad × (low_q−high_q) alignment sensitivity → target bpw | Same stack competitor; **not** fake-RTN vs QuantizedLinear KL rank study |
| mlx-optiq | Per-layer KL via **simulate** quantize→dequantize (fake round-trip) | Closest measurement; still simulated dequant, not deployed `QuantizedLinear` forward |
| oQ / axquant | Data-driven MPQ on Apple; MSE sensitivity / heuristics | Method competitors; no fake-vs-genuine rank-flip audit |
| CASA 2609.25916 | Scalar proxy distortion + cross-layer refine | Related theory; CUDA/Hessian, not MLX kernel gap |
| RAM 2609.33923 | Data-free probe + knapsack | Related allocator; not sim-vs-deploy |

### Decision
**NOVEL (measurement).** Framing: *kernel-faithful* sensitivity (genuine MLX affine `QuantizedLinear` forward KL) vs fake-RTN KL on the same model/load; report Spearman/Kendall + rank flips by module type/depth + recon MSE explaining INT3 gaps. Not claiming inventing MPQ.

---

## Family P2 — Non-additivity / iterative re-linearization

_Deferred detailed check until after P0/P1. Must position vs IMPQ/CoopQ (2509.15455) and CASA (2609.25916)._

---

## Families P3–P8

_Novelty entries written immediately before each family starts._


## Verified arXiv IDs (overnight make-it-a-paper)

Protocol: opened via arXiv API export query. Only cite IDs listed here as verified.

| key | arXiv | verified |
|---|---|---|
| yu2024superweight | 2411.07191 | yes (prior) |
| hawqv3 | 2011.10680 | yes |
| haq2019 | 1811.08886 | yes |
| gptq | 2210.17323 | yes |
| awq | 2306.00978 | yes |
| impq2025 | 2509.15455 | yes |
| baq2025 | 2506.05664 | yes |
| mpqsurvey2025 | 2510.16805 | yes (API title+authors) |
| casa2026 | 2609.25916 | yes |
| nsds2026 | 2603.17354 | yes |
| scalebits2026 | 2602.17698 | yes |
| ram2026 / 2609.33923 | 2609.33923 | **dropped from bib** (title mismatch vs NOVELTY "RAM"; not cited) |
| fampwq2026 | 2608.24945 | **dropped** (API timeout; not cited) |

