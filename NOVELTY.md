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

## Family P1 — Simulation-to-deployment gap (pending full write-up before run)

_Stub: will expand with dedicated queries before P1 starts. Known overlap: CASA (2609.25916) on scalar-proxy distortion; RAM (2609.33923) on knapsack; nobody we opened measures **fake-RTN vs MLX `nn.quantize` per-module KL rank flip on Apple Silicon**._

**Preliminary decision:** likely **NOVEL** as systems/measurement contribution if framed as kernel-faithful sensitivity vs fake RTN.

---

## Family P2 — Non-additivity / iterative re-linearization

_Deferred detailed check until after P0/P1. Must position vs IMPQ/CoopQ (2509.15455) and CASA (2609.25916)._

---

## Families P3–P8

_Novelty entries written immediately before each family starts._
