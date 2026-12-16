# Interim SUMMARY (mid-run) — 2026-12-16 ~17:40Z

## Status
Supervisor alive. Phase 5. Deadline 2026-12-17T08:50:56Z.

## Done
- P1 sweep: 1960/1960 rows (~1 row/s soak).
- P1 analyze: Spearman fake↔genuine e.g. b3≈0.77, b4≈0.41, b6≈0.19.
- P1 pack+eval @3.5/4.0/4.5 fake & genuine vs uniform INT4.
  - WikiText genuine@4.5 PPL≈12.15 vs uniform≈12.44 (slight win); fake@4.5≈11.91.
  - Code domain near-null at 4.5 (all ~3.05–3.06).
- P0b llama.cpp K-quants + imatrix done.
- P0b eval gate: **method+analysis (kernel-faithful allocation)**; ours beats several matched mlx mixed recipes; mixed_4_6 competitive/loss on WikiText.

## Running / pending
- p4_qwen4b: downloading Qwen3-4B (~6.6G cache so far).
- Then: p4_llama3b, p5, p2, p6 (outputs may already validate), paper_assets.
- p0b_dynamic: failed×2 (swap growth rc=127) → will SKIPPED; future work.

## Watchdog
- Detach via `start_new_session` required (agent shell was killing nohup).
- Thermal serious pauses observed; fair ignored; dead-man warns on stale+alive guard.

## Venue lean
Workshop / short paper on Apple Silicon MPQ measurement (MLSys / ENLSP / Apple-focused venue).

## Next steps after run
1. Finish PDF + FINAL_AUDIT_2.
2. Optional: retry dynamic_quant with lower memory / off-machine.
3. Group-size search / 8B / GSM8K as listed future work.
