# SUMMARY_FOR_HUMAN (final)

**PDF:** `paper/main.pdf`  
**Framing:** method+analysis (kernel-faithful sensitivity allocation) — `results/p0b_gate.json` `ours_wins_matched=true`.

## What ran
| Job | Status |
|---|---|
| p1_sweep (1960 rows) | done |
| p1_analyze / p1_pack_eval | done |
| p0b_llamacpp / p0b_eval | done |
| p4_qwen4b (cal 4×256) | done |
| p2_relin | done (additivity_gap≈−0.56) |
| p6_sw | done |
| paper_assets | done → PDF |

## Skipped / failed deps
- **p0b_dynamic:** SKIPPED (swap_growth rc=127 × attempts)
- **p4_llama3b:** SKIPPED (HF 401 gated, no token)
- **p5_downstream:** ran but `lm_eval` missing → no accuracies; future work
- **p8_seeds / gs search / 8B / GPTQ-AWQ / GSM8K:** cut by plan (future work)

## Headline results (from `results/paper_numbers.json` + tables)
- P1 Spearman fake↔genuine: b3≈**0.775**, b4≈**0.414**, b5≈**0.349**, b6≈**0.188**, b8≈**0.354**
- P0b: ours beats uniform INT4 on WikiText ΔPPL≈**0.536** CI [0.442, 0.645]; beats mixed_3_4 / mixed_3_6; **loses** to mixed_4_6 (Δ≈−0.49). Exclude broken mixed_2_6 (Δ∼10⁴).
- Code-domain ≈ null vs uniform at matched size (win frac ∼0.55).
- P2: predicted KL sum ≠ joint (gap ≠ 0) — additive assumption imperfect.

## Watchdog (trips.log lifetime)
- Thermal serious pauses + swap kills under 24GB; fair ignored per v3.
- Session: supervisor single tree; orphans from stalled p2 killed once.

## Venue
Workshop / short paper: Apple Silicon MPQ measurement (MLSys / ENLSP-style).

## Top 3 next steps
1. Install `lm_eval` and re-run P5 downstream.
2. Accept Llama license / HF token; run p4_llama3b + dynamic_quant off-machine or with lower mem.
3. Group-size search + latency-aware knapsack; 8B scale.

## Path
`/Users/arcsh/super-weight/paper/main.pdf`
