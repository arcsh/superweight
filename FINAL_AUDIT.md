# FINAL AUDIT — Superweight autonomous extension

**Audit date:** 2026-12-16  
**Base commit before run:** `22e30853bc349bc048a7b7d2dc1c63188c40da0a`  
**Hardware:** Apple M5 Pro, 24 GB unified memory, macOS  
**Watchdog:** used for all intensive jobs (`./watchdog/run.sh`)

## Methodology checks

| Check | Status | Evidence |
|---|---|---|
| Genuine packed uint weights | PASS | `check_genuine.py`; phase5/9 `packed_uint_weights` |
| Matched eval tokens across methods | PASS | Shared `tokenize_chunks(..., seed=SEED+1)` per experiment |
| Matched checkpoint size (Qwen u4 vs kn) | PASS | 979.7 vs 979.4 MB (0.03%) |
| Matched size (Smol u4 vs kn) | PASS | 207.186913 vs 207.186857 MB |
| No fabricated numbers | PASS | All tables cite `results/*.json` |
| Fake vs genuine distinguished | PASS | REPORT Part A vs B/C |
| Bootstrap CIs reported | PASS | phase8, phase9b, phase10 |
| Byte-budget vs bit-label random distinguished | PASS | phase10 vs phase10b notes |
| SW protect in genuine MLX | N/A / documented gap | Affine kernels; no per-weight protect |
| Concurrent heavy jobs | PASS | Sequential only |
| Deleted checkpoints | PASS | None deleted |

## Number verification (spot-check vs raw JSON)

| Claim | Raw source | Value |
|---|---|---|
| Phase6 ΔPPL | `phase6_benchmark.json` summary | 0.4194 |
| Phase8 N=64 ΔPPL / CI / p≤0 | `phase8_stats.json` | 0.3607 / [0.268, 0.459] / 0.0 |
| Smol N=64 ΔPPL / CI | `phase9b_smol_stats.json` | 0.1839 / [0.062, 0.320] |
| Budget random best PPL | `phase10b_budget_baselines.json` | 21.68 |
| WE-proxy knapsack PPL | same | 12.18 @ 979.2 MB |
| Knapsack PPL (phase6/10b) | same / phase6 | 11.7929 |

## Known caveats (do not overclaim)

1. Phase8 "first32 of N=64" ≠ independent phase6 N=32 draw (`rng.choice` size differs). Sign and CI robust; point estimates vary ~0.36–0.45.
2. Phase10 bit-multiset reshuffles do **not** preserve bytes (unequal module sizes). Use phase10b for budget-matched random.
3. SmolLM N=32 CI includes 0; N=64 excludes 0. Per-seq win fraction on Smol ~0.47 (mean win, not majority).
4. `kl3_rank_multiset` (phase10) reached PPL 11.62 but at **1071 MB** — not size-matched; not a fair win over knapsack@979 MB.
5. Swap % often above watchdog DANGER threshold (historical compressed memory); available RAM stayed ~11–12 GB; no thermal critical; no experiment killed.
6. Additivity of solo-module KL remains poor at high budgets (phase3); knapsack still works as heuristic.

## Deliverable inventory

- Scripts: `phase8_stats`, `phase9_second_model`, `phase9b_smol_stats`, `phase10_baselines`, `phase10b_budget_random`, `phase11_figures`, `phase12_sw_stability`
- Results JSON/JSONL under `results/` (logits dir gitignored)
- Figures 11–19 + 13b
- Docs: `AUTONOMOUS_RUN.md`, this file, updated REPORT/BLOG/README/DECISIONS

## Reproducibility commands (extension)

```bash
source .venv/bin/activate
./watchdog/run.sh python scripts/phase8_stats.py --n 64
./watchdog/run.sh python scripts/phase9_second_model.py
./watchdog/run.sh python scripts/phase9b_smol_stats.py
./watchdog/run.sh python scripts/phase10_baselines.py --n-random 5
./watchdog/run.sh python scripts/phase10b_budget_random.py
./watchdog/run.sh python scripts/phase12_sw_stability.py
python scripts/phase11_figures.py
python scripts/check_genuine.py
```

## Final assessment answers

1. **Does knapsack beat uniform INT4?** Yes on Qwen3-1.7B genuine MLX at matched ~980 MB (ΔPPL≈0.42 on N=32; ≈0.36 on N=64).
2. **Statistically robust?** Yes on Qwen N=64: 95% bootstrap CI [0.27, 0.46], P(Δ≤0)=0; wins 80% of sequences.
3. **Generalize to another arch?** Yes on SmolLM2-360M (Llama): size-matched; N=64 ΔPPL≈0.18, CI excludes 0.
4. **Beat random / simpler baselines?** Yes vs budget-matched random (best random PPL≈22). KL knapsack beats weight-error proxy knapsack at matched ~979 MB (11.79 vs 12.18). Bit-label random also worse and usually larger.
5. **Strongest quality/size trade-off measured?** Qwen knapsack@4.5: **11.79 PPL @ 979.4 MB** (vs u4 12.21 @ 979.7; u3 28.4 @ 764.6).
6. **Important negatives?** SW protect unused in genuine path; SW not required for knapsack gain; additivity fails; Smol per-seq win rate ~50%; INT3 genuine much worse than fake; simple KL-rank without byte DP can look better only by spending more size.
7. **Unproven?** Larger models; other quants (GPTQ/AWQ); SW protect inside Metal kernels; whether measured genuine damage as knapsack objective beats fake KL; calibration-set dependence beyond light SW prompt LOO.
8. **Credible contribution?** Yes: genuine MLX mixed-precision + size-matched evidence + bootstrap + second architecture + budget-matched random/proxy controls.
9. **Final commit hash?** `2178a9d17d7be25d01d70d528fa8d00bfe6817ac` on `origin/main` (plus any docs tip-fix).
10. **Worthwhile work left?** Genuine-damage objective; GPTQ/AWQ comparison; ≥7B if memory allows; formal test beyond bootstrap; group-size sweep on genuine path.
