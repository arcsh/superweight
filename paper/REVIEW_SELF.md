# Hostile self-review (final)

1. **Cal size for P4 (4×256) ≠ P1 (8×512).** Fixed: Limitations + DECISIONS; no cross-model cal parity claim.
2. **Llama-3.2-3B SKIPPED (HF gate).** Fixed: removed scale claims for Llama; future work.
3. **dynamic_quant SKIPPED (swap kill).** Fixed: baselines = mlx mixed + llama.cpp only.
4. **P1 Spearman weak at 5–6 bit.** Addressed honestly in Results; allocator still probe.
5. **Size-matched 0.5%.** Gate/comparisons use matched eval harness; unmatched excluded from framing.
6. **mixed_2_6 absurd ΔPPL (~10k).** Flagged broken; excluded from win narrative.
7. **Code-domain null.** Stated in Results + Limitations.
8. **Watchdog pauses.** Policy documented; same guard for all compute jobs.
9. **No latency / no P5 scores.** Limitations; `lm_eval` missing → Table p5 status-only.
10. **Citation integrity.** refs.bib keys resolve; only verified IDs / software cites.

## Fixes applied in Phase 6
- Escaped underscores in generated tables; tectonic PDF builds.
- Downstream section rewritten to not invent accuracies.
- FINAL_AUDIT_2: 0 untraced table numbers vs results JSON / structural budgets.
