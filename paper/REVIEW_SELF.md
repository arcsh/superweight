# Hostile self-review (draft → finalize in Phase 6)

1. **Cal size for P4 (4×256) ≠ P1 (8×512).** Fixed: state explicitly in Limitations; do not claim cross-model cal parity.
2. **Llama-3.2-3B SKIPPED (HF gate).** Fixed: remove scale claims for Llama; future work.
3. **dynamic_quant SKIPPED (swap kill).** Fixed: baselines = mlx mixed + llama.cpp only; say so in P0b.
4. **P1 Spearman weak at 5–6 bit — is knapsack still justified?** Address: report null/weak agreement honestly; show where ranks flip; allocator as probe even when method framing wins on other axes.
5. **Size-matched 0.5% — verify every comparison.** Audit via `p0b_eval.json` sizes.matched; drop unmatched from “beats” claims.
6. **mixed_2_6 absurd ΔPPL (~10k)** — likely broken recipe/checkpoint. Fixed: exclude or flag as failed baseline in text.
7. **Code-domain null** — do not bury; put in abstract/results as negative result.
8. **Watchdog pauses** — report count; argue they do not bias ranking (same pause policy for all jobs).
9. **No latency numbers** — Limitations; latency-aware knapsack future work.
10. **Citation integrity** — only opened arXiv IDs in refs.bib; software cites for mlx-lm / llama.cpp.

## Still open until Phase 6
- Trace every number in main.tex to paper_numbers.json.
- Confirm PDF compile or main.md fallback.
