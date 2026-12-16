# STATE_AT_RESUME — Phase 1 inventory

Generated: 2026-12-16T15:52:48Z (UTC)
Branch: `paper-extension`
Host: macOS Darwin, AC power 100%, disk 708 GiB free

## git log --oneline -15

```
6b48664 chore: paper scaffold, queue keepalive, P1-first over sidecar
70722da fix: dead-man only trips when guard PID is dead
977f9d9 fix: queue runs in explicit order; reject smoke analyze artifact
8d62946 feat: experiment queue + P1/P0b/P2/P4/P5/P6 scripts
0accfcf feat: airtight watchdog + in-process safety (selftests PASS)
8dd9ab1 docs: log K=16 full-tier budget choice at t0
cc95ee1 chore: commit run ledger leftovers; ignore data/ and logs/
f5a4950 feat: P0a C4-cal knapsack survives WikiText/C4 eval
10f3984 feat: paper-extension guard, C4 cal P0a pipeline, novelty ledger
247a44d docs: record pushed commit hash in audit ledger
2178a9d feat: statistical validation, SmolLM cross-model, budget baselines
22e3085 feat: genuine MLX mixed-precision checkpoints and benchmarks
90e82a2 docs: present project as reproducible research repo
0e40728 chore: tighten ignore rules for weights, caches, and secrets
afadd92 chore: log final time-box decisions
```

## results/*.jsonl (wc -l)

| File | Lines |
|---|---:|
| results/p1_sensitivity_p1_c4_2x128.jsonl | 8 |
| results/p1_sensitivity_p1_c4_8x512.jsonl | **343** (target ~1960) |
| results/sensitivity.jsonl | 784 |
| results/sensitivity_c4_8x512.jsonl | 784 |
| results/sensitivity_smollm2-360m.jsonl | 896 |
| **total** | 2815 |

## Key results/*.json (mtime local)

- `p1_sweep_partial.json` — Dec 16 21:10 — `{"n_done":343}`
- `queue_state.json` — was MANUAL STOP / p1_sweep failed; reset in Phase 1
- `p0b_mixed_recipes.json` — Dec 16 20:41
- `p6_superweight.json` / `p6_smoke_ok.json` — Dec 16 20:35
- `p0b_mlx_optiq.json` — Dec 16 20:04
- `p0a_multidomain_eval.json` — Dec 16 19:56 (**keep**)
- Prior phase0–12 JSONs present (phase1–12, baselines, etc.)

## checkpoints/

Total ~22G. Includes qwen3-1.7b mixed_2_6 / 3_4 / 3_6 / 4_6, knapsack, uniform int3/int4, plus SmolLM2-360m variants.

## Resources

- `df -h /`: 926Gi total, 708Gi avail (2% used on system volume)
- `vm_stat` avail ≈ 9.7 GB (free+inactive+purgeable)
- `pmset -g batt`: AC Power, 100% charged

## Quiesce

- `pgrep` after kill: **CLEAN**
- No T-state superweight procs
- Babysitters moved to `scripts/_retired/`
- `watchdog/job.lock` removed
