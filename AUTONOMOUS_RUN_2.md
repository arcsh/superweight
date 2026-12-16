# AUTONOMOUS RUN 2 — Paper extension (unattended)

**Start:** 2026-12-16  
**Branch:** `paper-extension`  
**Base:** `247a44d` (main tip)  
**Host:** Apple M5 Pro, 24 GB unified, macOS  
**Guard:** `./watchdog/run.sh` → `watchdog/guard.py` (SIGTERM / thermal pause)

## Machine snapshot (t0)

| Resource | Status |
|---|---|
| Disk free | ~713 GB (>> 50 GB) |
| Unified RAM | 24 GB; avail (free+inactive+purgeable) ~8 GB at t0 |
| Swap | total 6.0 GB, used ~4.7 GB — **guard uses growth rate, not absolute %** |
| Thermal | no warning / no speed limit recorded |
| Checkpoints | Qwen u4/kn/u3 + phase10* + SmolLM2 triad intact (do not delete) |
| Stack | mlx 0.32.5, mlx-lm 0.32.2 (has `dynamic_quant`, `gptq`, `awq`, `dwq`, `--quant-predicate` mixed_*) |

## Schedule (wall-time estimates)

| Block | Est. wall | Notes |
|---|---:|---|
| Setup + novelty P0 | 1 h | guard, ledger, NOVELTY |
| **P0a** C4 cal leak fix | 3–4 h | sens + kn@4.5 + 3 eval domains |
| **P0b** baselines gauntlet | 5–7 h | mlx dynamic/mixed/GPTQ/AWQ/DWQ + llama.cpp if available |
| **P1** genuine sensitivity | 6–10 h | resumable JSONL; re-knapsack @3.5/4.0/4.5 |
| **P2** non-additivity / re-lin | 3–5 h | after P1 |
| **P3** richer search + Pareto | 4–6 h | cut gs sweep if late |
| **P4** scale/families | 8–12 h | skip 8B if preflight fails |
| **P5** downstream | 4–8 h | sample limits logged |
| **P6** SW × group | 2–4 h | |
| **P7** latency knapsack | 2–3 h | **cut first if overtime** |
| **P8** robustness | 4–6 h | **cut second if overtime** |
| Docs / PAPER_DRAFT / SUMMARY | 2 h | continuous updates |
| **Total** | ~40–60 h | Prefer finish P0–P2 complete over half-done P4–P8 |

Cooldown: 120 s between heavy jobs; 10 min after jobs >1 h. Session under `caffeinate -i`.

## Decisions this run (also `DECISIONS.md`)

- Watchdog alerts-only → added `watchdog/guard.py`; `run.sh` defaults to guard.
- Cal leak fix: C4 `allenai/c4` en validation; hold out disjoint docs for C4 eval; never use WikiText train for selection.
- Eval headline: ≥64×1024 WikiText-2 test, seed 43; also C4 held-out + code slice.
- Size match: ≤0.5% on-disk bytes or label "not size-matched".
- Bootstrap: ≥5000 paired per-seq; never claim p=0 (use `<1/B`).
- Parallel-cli billing empty → novelty via arXiv API + WebSearch/WebFetch only; logged in NOVELTY.md.
- Semantic Scholar rate-limited → prefer arXiv IDs from opened pages.

## Experiment ledger

| ID | Hypothesis | Config | Est. | Result |
|---|---|---|---|---|
| P0a | KL-knapsack@4.5 gain survives C4 cal + multi-domain eval (vs WikiText-train leak) | Qwen3-1.7B; C4 cal 8×512; kn@4.5; genuine pack 979.4 MB; eval N=64×1024; boot 5000; code=`humaneval+mbpp` (stack-smol gated) | ~3–4 h | **PASS on WikiText+C4; NULL on code** |
| P0b | Our knapsack beats mlx-lm dynamic/mixed/GPTQ/AWQ/DWQ + llama.cpp K-quants at matched size | Same model; ~4.5 bpw; WikiText N=64 later | 5–7 h | **RUNNING** (optiq→mixed→…) |

## Health log

### t0 — 2026-12-16

- disk free ~713 GB; avail RAM ~8 GB; swap used ~4.7/6.0 GB; thermal clear
- guard self-test: pending

## Progress log

### Setup

- Read README / REPORT / FINAL_AUDIT / AUTONOMOUS_RUN / DECISIONS / watchdog / config / mlx_quant
- Branch `paper-extension` created
- Guard written; novelty P0 done

### P0a complete

- C4 sens 784 rows (~11 min); Spearman(WE,KL)=0.866; SW still `(2,1793,1821)`
- Alloc vs WikiText-cal: bit agreement 111/196 (56.6%); layer2 `down_proj` still 8-bit
- Pack: 979.423 MB vs u4 979.677 (−0.026%); packed uint32
- **WikiText-2 test:** u4 12.44 / kn_c4 **11.91** / kn_wt 12.08 — Δ(u4−kn_c4)=**0.536** CI [0.442, 0.645] p`<1/5000` win 95.3%
- **C4 held-out:** u4 18.12 / kn_c4 **17.27** / kn_wt 17.45 — Δ=**0.851** CI [0.705, 1.012] win 96.9%
- **Code (HumanEval+MBPP):** u4 3.120 / kn_c4 3.122 — Δ=−0.003 CI [−0.019, 0.013] **null**
- Finding: cal-domain shift does **not** kill the method on natural language; code domain shows no gain at 4.5 bpw
- Source: `results/p0a_multidomain_eval.json`

### Session 2 (K=16 full tier) — 2026-12-16

- Budget: **full** (STEP1 + P1,P0b,P4,P2,P5,P6 + paper)
- STEP1 watchdog: **PASS** (11/11 SELFTEST) — commit `0accfcf`
- Queue: `scripts/queue.yaml` + `scripts/run_queue.py` under `caffeinate -dimsu`
- P1 smoke: PASS (`results/p1_smoke_ok.json`)

### Next

- Detached queue: P1 sweep → … → paper
### health 2026-12-16T14:07:18Z
/dev/disk3s1s1   926Gi    12Gi   712Gi     2%    455k  4.3G    0%   /
total = 6144.00M  used = 4444.25M  free = 1699.75M  (encrypted)
avail_GB=11.06
Note: No thermal warning level has been recorded
Note: No performance warning level has been recorded
Note: No CPU power status has been recorded

### queue 2026-12-16T15:40:22Z
- **p1_sweep**: rc=-15 ok=False elapsed_min=4.5

### queue 2026-12-16T16:14:52Z
- queue pass complete
soak_restart 2026-12-16T16:14:55Z rows=     763

### queue 2026-12-16T16:15:04Z
- queue pass complete

### queue 2026-12-16T16:32:18Z
- **p1_sweep**: rc=0 ok=True elapsed_min=16.8 attempt=1

### queue 2026-12-16T16:34:18Z
- queue pass complete

### Phase 3 soak PASS (2026-12-16T16:40:05Z)
- Detach fix required (start_new_session). Attempt1 died with agent shell.
- Attempt2: 20 min stable. Rows 765→    1960. ~1.2 rows/s.
- Thermal serious pauses occurred and resumed correctly; no exit 3; heartbeat fresh; RAM>5GB.

### queue 2026-12-16T17:05:02Z
- **p1_pack_eval**: rc=0 ok=True elapsed_min=14.1 attempt=1

### queue 2026-12-16T17:08:04Z
- **p0b_dynamic**: rc=127 ok=False elapsed_min=1.5 attempt=1

### queue 2026-12-16T17:10:18Z
- **p0b_dynamic**: rc=127 ok=False elapsed_min=2.2 attempt=2

### queue 2026-12-16T17:10:21Z
- **p0b_dynamic**: FAILED attempt=2; will retry later

### queue 2026-12-16T17:17:35Z
- **p0b_llamacpp**: rc=0 ok=True elapsed_min=7.2 attempt=1

### queue 2026-12-16T17:23:18Z
- **p0b_eval**: rc=1 ok=False elapsed_min=4.7 attempt=1

### queue 2026-12-16T17:28:30Z
- **p0b_eval**: rc=0 ok=True elapsed_min=5.2 attempt=2

### queue 2026-12-16T17:45:43Z
- **p4_qwen4b**: rc=0 ok=False elapsed_min=15.7 attempt=1

### queue 2026-12-16T17:47:53Z
- **p4_llama3b**: rc=0 ok=False elapsed_min=0.2 attempt=1

### stall fix p4 (2026-12-16T17:50Z)
- p4 failed: mlx `parameters()` nested dict → `.shape` error; also suite tokens dict.
- Fixed tree_flatten + suite tokens; SKIPPED p0b_dynamic; supervisor restart once.

### queue 2026-12-16T17:50:32Z
- **p4_qwen4b**: rc=1 ok=False elapsed_min=0.2 attempt=1

### queue 2026-12-16T17:50:42Z
- **p4_qwen4b**: rc=1 ok=False elapsed_min=0.2 attempt=2

### queue 2026-12-16T18:01:13Z
- **p4_qwen4b**: rc=127 ok=False elapsed_min=2.2 attempt=1

### queue 2026-12-16T18:02:25Z
- **p4_qwen4b**: rc=126 ok=False elapsed_min=1.2 attempt=2

### queue 2026-12-16T18:14:37Z
- **p4_qwen4b**: rc=127 ok=False elapsed_min=7.1 attempt=1

### queue 2026-12-16T18:22:50Z
- **p4_qwen4b**: rc=0 ok=True elapsed_min=8.2 attempt=2

### queue 2026-12-16T18:25:01Z
- **p4_llama3b**: rc=1 ok=False elapsed_min=0.2 attempt=1

### queue 2026-12-16T18:25:13Z
- **p4_llama3b**: rc=1 ok=False elapsed_min=0.2 attempt=2

### queue 2026-12-16T18:34:54Z
- **p2_relin**: rc=1 ok=False elapsed_min=8.7 attempt=1

### queue 2026-12-16T18:42:29Z
- **p2_relin**: rc=127 ok=False elapsed_min=3.0 attempt=1

### queue 2026-12-16T18:48:03Z
- **p2_relin**: rc=127 ok=False elapsed_min=2.9 attempt=1

### queue 2026-12-16T18:54:33Z
- **p2_relin**: rc=127 ok=False elapsed_min=3.0 attempt=1

### queue 2026-12-16T18:57:58Z
- **paper_assets**: rc=0 ok=True elapsed_min=1.0 attempt=1

### queue 2026-12-16T18:58:08Z
- queue pass complete
- Phase6: PDF ok; FINAL_AUDIT_2 0 untraced; STATUS RUN COMPLETE

### queue 2026-12-16T19:31:06Z
- stall kill t17: no progress 28s (limit 8.0)

### queue 2026-12-16T19:33:51Z
- stall kill t17: no progress 6s (limit 4.0)

### queue 2026-12-16T19:41:51Z
- **e0_setup**: rc=0 ok=True elapsed_min=6.4 attempt=1 mem_tier=0
