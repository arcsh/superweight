# AUTONOMOUS RUN — Superweight Maximum Mac Edition

**Start:** 2026-12-16  
**Base commit:** `22e30853bc349bc048a7b7d2dc1c63188c40da0a`  
**Host:** Apple M5 Pro, 24 GB unified, macOS  
**Watchdog:** `./watchdog/run.sh <cmd>`

## Machine snapshot (t0)

| Resource | Status |
|---|---|
| Disk free | ~728 GB |
| RAM | 24 GB unified; compressor active historically |
| Swap | Large lifetime swapins/outs; monitor growth not just size |
| Checkpoints | u4 / knapsack-4.5 / u3 present (~1 GB each) |
| Untracked | `watchdog/` (new) |

## Established result (do not redo)

| Method | Size | PPL (32×1024) |
|---|---:|---:|
| FP16 | — | 9.78 |
| Uniform INT4 | 979.7 MB | 12.21 |
| Knapsack 4.5 | 979.4 MB | 11.79 |
| Uniform INT3 | 764.6 MB | 28.43 |

ΔPPL ≈ 0.42 at matched size. Genuine MLX packed. Decode ~1% slower.

## Priority queue

| Pri | Work | Status |
|---|---|---|
| A | Statistical validation: per-seq NLL, bootstrap CI, larger matched eval | **DONE** |
| B | Second architecture genuine MLX pipeline | **DONE** (sign robust at N=64) |
| C | Stronger genuine baselines (random×seeds, magnitude, act-weighted, heuristic) | **DONE** |
| D | Method improvements only if A–C show value | **PARTIAL** (WE-proxy knapsack control) |
| E | Super-weight investigation (honest limits) | **DONE** (stability; no protect needed) |
| F | Systems profiling extras | **SKIP** (phase6 sufficient; no Metal kernels) |
| Z | Docs, figures, FINAL_AUDIT, commit+push | **IN PROGRESS** |

## Experiment ledger

| ID | Hypothesis | Config | Est. resources | Result |
|---|---|---|---|---|
| A1 | ΔPPL 0.42 robust under bootstrap + larger N | Qwen3-1.7B; matched tokens; N=64×1024; seed 43; 5000 boot | ~1 model; ~1 min | **PASS** Δ=0.361 CI[0.268,0.459] p_le0=0; win 79.7% seqs |
| B1 | Knapsack advantage transfers to different arch | SmolLM2-360M Llama; genuine MLX | ~265s | **YES** N64 Δ=0.184 CI[0.062,0.320] p=0.0014; size match ~0 |
| B1b | Larger Smol eval | N=64/128, L=1024/512 | ~37s | CI excludes 0 at N≥64; win_frac only ~0.47–0.63 |
| C1 | Bit-multiset reshuffle baselines | phase10; size drifts | — | DONE (knapsack best among near-size; kl3_rank better PPL at +9% MB) |
| C1b | Byte-budget random + WE proxy KN | phase10b | ~3 min/ckpt ×6 | **DONE** kn≪random; kn beats WE-proxy (11.79 vs 12.18) |
| E1 | SW detection stability | phase12 prompt LOO | ~8s | Stable `(2,1793,1821)`; genuine path still no protect |

## Decisions this run

- Prefer sequential watchdog-wrapped experiments.
- Skip re-running phase5 for existing Qwen ckpts unless corrupted.
- For A: per-sequence NLL + bootstrap; KL only where baseline logits exist (32) to avoid RAM blowup.
- For B: try `HuggingFaceTB/SmolLM2-360M` first (config SECONDARY); fall back to other small Llama-family if MLX load fails.
- Never delete existing Qwen checkpoints.

## Progress log

### 2026-12-16 — inspect

- Repo at `22e3085`; main synced with origin.
- Phases 0–7 complete for Qwen3-1.7B genuine path.
- Gaps: stats CI, second model, genuine random/magnitude baselines, watchdog untracked.

### 2026-12-16 — A1 stats

- Script: `scripts/phase8_stats.py`. Output: `results/phase8_stats.json`.
- N=64 matched WikiText-2 test, seed 43. FP16 PPL=9.98; U4=12.44; KN=12.08; U3=28.72.
- Bootstrap ΔPPL(U4−KN)=0.361, 95% CI [0.268, 0.459], P(Δ≤0)=0/5000.
- Per-seq knapsack lower NLL on 51/64 (79.7%). Odd/even/n16 subsets all CI exclude 0.
- Note: subset "first32 of N=64" ≠ phase6's independent N=32 draw (rng.choice size differs). Point estimate ~0.36–0.45 depending on set; sign robust.
- Watchdog: swap % high (DANGER threshold) but avail RAM ~12GB; no thermal critical. Proceed sequential.

### 2026-12-16 — B1 SmolLM2-360M

- Full pipeline `phase9_second_model.py` → `results/phase9_smollm2-360m.json`.
- Size match: u4=kn=207.187 MB (rel diff ~3e-7).
- N=32: ΔPPL=0.192, CI includes 0 (p_le0=0.036) — underpowered.
- `phase9b_smol_stats.py`: N=64 L=1024 → Δ=0.184 CI[0.062,0.320] p=0.0014. **Replicates.**
- N=128 L=512 → Δ=0.355 CI[0.218,0.493] p=0. Honest caveat: per-seq win_frac ≈0.47 on N64 (mean win, not majority).

### 2026-12-16 — C1 / C1b baselines

- Phase10: bit-label reshuffle sizes 991–1093 MB (not byte-matched). Knapsack still best among ≤980 MB class; `kl3_rank` PPL 11.62 @ 1071 MB (unfair size).
- Phase10b: budget-matched random PPL 22–40; WE-proxy knapsack 12.18 @ 979.2 MB; KL knapsack 11.79 @ 979.4 MB.

### 2026-12-16 — E1 SW stability

- Coordinate stable across LOO and 2-prompt subsets. Knapsack gain does not use SW protect in MLX.

### 2026-12-16 — deliverables

- Figures 11–19 + 13b via `phase11_figures.py`.
- `FINAL_AUDIT.md`, updated REPORT/BLOG/README/DECISIONS.
- Next: commit + push `origin/main`; record final hash here.

## Final assessment (pre-commit)

1. Knapsack beats uniform INT4 on Qwen genuine — **yes**.
2. Statistically robust on N=64 — **yes** (CI excludes 0).
3. Generalizes to SmolLM2-360M — **yes** (smaller effect; N=64 CI excludes 0).
4. Beats budget-matched random and WE-proxy — **yes**.
5. Strongest measured trade-off: **11.79 PPL @ 979.4 MB** (Qwen knapsack@4.5).
6. Negatives: additivity fail; Smol weak per-seq win rate; INT3 genuine harsh; no SW protect in deploy path; label-random ≠ size-matched.
7. Unproven: larger models; GPTQ/AWQ; genuine-damage objective; group-size sweep.
8. Credible contribution — **yes**.
9. Final commit hash — `2178a9d17d7be25d01d70d528fa8d00bfe6817ac` (docs tip-fix may follow).
10. Left: genuine-damage knapsack; bigger models if RAM allows.

### Post-commit

- Pushed `2178a9d` to `origin/main` (verified via `git ls-remote`).
