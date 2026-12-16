# Decisions

- RAM=24GB: use ~8 cal seq × 512 tok, ~64 eval × 1024 tok; primary Qwen3-1.7B-Base fits fp16.
- VALIDATION model: allenai/OLMo-1B-0724-hf (paper Table 2); prefer mlx-lm, else transformers CPU for detection-only.
- PRIMARY: Qwen/Qwen3-1.7B-Base; fallbacks SmolLM2-1.7B then Qwen2.5-1.5B.
- Paper Fig3 wording "row/col" vs HF weight[out,in]: follow HF indexing W[out_spike, in_spike] as Table 2 access pattern weight[3968,7003].
- Fake-quant group size default 64; asymmetric RTN; bits in {2,3,4,8}.
- Seeds fixed: 42 everywhere.
- OLMo-1B SW coords: paper Table 2 lists both at layer 1; official repo SUPER_WEIGHTS_MAP uses (1,1764,1710),(2,1764,8041). Validate against repo code.
- WikiText via datasets: use Salesforce/wikitext (bare wikitext id breaks on current huggingface_hub).
- Model weights load as bfloat16 in mlx-lm; cast to float32 before numpy.
- Detector stop: drop late-layer (layer>15 or >first+5) echoes of same out-channel after first SW.
- Phase0 sanity gates all PASSED on Qwen3-1.7B-Base (gate 8×1024).
- VALIDATION: skip mlx-lm OLMo (hard exit: install ai2-olmo); detection via transformers CPU.
- Phase3 eval subset 32×1024 (not full 64) for time box; numbers comparable within harness.
- Secondary model full pipeline skipped (time); detection+knapsack only on Qwen3-1.7B-Base.
- Ablation (d) SW+SA restore skipped: MLX activation inject not implemented.
- Phase2 sweep: 196 modules × [2, 3, 4, 8] bits on cal (8, 512).
- Phase3 (earlier note): mlx-lm mixed-precision skipped pending API clarity — superseded by Phase5.

## Genuine quantization (phases 5–7)

- Use mlx-lm `quantize_model(..., quant_predicate=)` returning `{bits, group_size, mode:"affine"}` per path.
- Remap knapsack keys `layers.*` → MLX `model.layers.*`.
- Export knapsack budget **4.5** (matched to uniform-4 effective size in fake-quant Pareto).
- Embeddings: quantize at 4-bit for u4/knapsack and 3-bit for u3 (not in original knapsack items).
- No SW protect in MLX affine kernels — closest faithful mapping; document discrepancy.
- Uniform INT3 supported and measured; genuine ppl worse than fake u3 (kernel mismatch).
- Phase6 eval: same 32×1024 WikiText-2 test seed (SEED+1) as phase3.
- Baseline logits for KL spilled to `results/_baseline_logits_fp16/` (gitignored) to fit 24GB RAM.
- Throughput: 1 warmup + 5 trials; 512 prompt tokens + 128 gen; EOS disabled for fixed length.
- Optional second-model genuine run skipped (protect primary experiment) — **superseded by Phase9**.
- Checkpoints under `checkpoints/` gitignored; rebuild via phase5 / phase9.
- Phase5: genuine MLX quant via quant_predicate; paths remapped; no SW protect in MLX affine kernels.

## Autonomous extension (phases 8–12)

- Phase8: N=64×1024 matched eval + 5000 bootstrap on per-seq NLL; skip full KL (logits too large).
- Phase8 subset note: first-k of N=64 draw ≠ independent tokenize_chunks(N=k); report full-N as primary.
- Phase9 secondary: `HuggingFaceTB/SmolLM2-360M` (Llama); genuine MLX full pipeline.
- Phase9b: enlarge Smol eval to N=64 / N=128 to tighten CI (N=32 underpowered).
- Phase10 bit-multiset reshuffle: honest size drift when modules unequal — not claimed size-matched.
- Phase10b: byte-budget-matched random + weight-error proxy knapsack under same 4.5 ebpw budget.
- Phase12: SW prompt LOO / subset stability only; no claim SW protect needed for knapsack gain.
- Watchdog wrap all intensive jobs; do not kill on DANGER swap% alone if avail RAM healthy.
- No concurrent multi-model loads; no checkpoint deletion; no custom Metal kernels.
- Act-weighted proxy mostly null on Qwen sensitivity rows — skipped as allocation signal.

## Paper extension (AUTONOMOUS_RUN_2)

- Branch `paper-extension`. Guard: `watchdog/guard.py` via `./watchdog/run.sh` (SIGTERM on low avail RAM / swap growth / disk / wall 3×; thermal SIGSTOP×10min, kill at 3).
- P0a cal: `allenai/c4` en validation docs, disjoint held-out for C4 eval; never WikiText train for selection. Code eval: `bigcode/the-stack-smol`.
- Novelty via arXiv + opened pages (parallel-cli billing empty).
- brew `llama.cpp` 1.1.1 installed for P0b Metal baselines.
- mlx-lm 0.32.2: use `mlx_lm.dynamic_quant` / `gptq` / `awq` / `dwq` / `--quant-predicate` mixed recipes.
- Code eval: `bigcode/the-stack-smol` gated w/o HF token → `openai_humaneval` + `google-research-datasets/mbpp` (logged).
- PRIMARY loaded: Qwen/Qwen3-1.7B-Base
K_HOURS=16 full tier

## Session 2 (2026-12-16, K_HOURS=16)

- Budget tier at t0: **full** (K≥16) → STEP1 + P1, P0b, P4, P2, P5, P6 (+P8-lite if buffer) + paper.
- Ambiguity default: pick reasonable option, log here, continue. No waiting.
- PRIMARY loaded: Qwen/Qwen3-1.7B-Base
- PRIMARY loaded: Qwen/Qwen3-1.7B-Base
- PRIMARY loaded: Qwen/Qwen3-1.7B-Base

- Dead-man false positive during P1: heartbeat stalled while GUARD_PID alive (poll/App Nap). Fix: heartbeat thread every 5s + dead-man only exits if heartbeat stale AND GUARD_PID dead. Partial JSONL resume OK (77 rows kept).
- PRIMARY loaded: Qwen/Qwen3-1.7B-Base

- Conflict: prior `p0b_sidecar` + `overnight_resume.sh` held machine / rewrote queue_state. Stopped both; **P1 before P0b** per mission priority. Sidecar stages resumable later via queue p0b_* jobs.
- PRIMARY loaded: Qwen/Qwen3-1.7B-Base
- PRIMARY loaded: Qwen/Qwen3-1.7B-Base
- PRIMARY loaded: Qwen/Qwen3-1.7B-Base
- PRIMARY loaded: Qwen/Qwen3-1.7B-Base

## FINAL MISSION Phase 1–3 (2026-12-16)

- Babysitters retired to `scripts/_retired/`.
- Watchdog v3: fair thermal ignored; serious pause ≤5min max 4/h; critical TERM(128).
- Dead-man: heartbeat >300s AND GUARD_PID dead; else warn.
- Supervisor must detach with `start_new_session` (`scripts/_supervisor_detach.py`). Plain `nohup&` dies when agent shell tool call ends — root cause of soak stall #1.
- `p1_sweep` `min_jsonl_lines` raised 500→1900 (500 caused false "outputs valid" after partial resume).

- paper compile failed (2026-12-16T16:48:54.093143+00:00): missing pdflatex

## Phase 4 launch
- Launch UTC: 2026-12-16T16:50:39Z
- Deadline UTC: 2026-12-17T08:50:39Z
- K_HOURS=16
- Soak rate: ~1.0 rows/s; P1 done; analyze done; p6 outputs already valid.
- Cut order if needed: p8 (already omitted), then p4_llama3b, p4_qwen4b, p5, p2.
- Framing tentative from smoke: method+analysis — will confirm after real p0b_eval.
RELAUNCH 2026-12-16T16:50:56Z → 2026-12-17T08:50:56Z
- PRIMARY loaded: Qwen/Qwen3-1.7B-Base

## p0b_dynamic
- Failed twice with guard rc=127 (swap_growth>2GB/5min) during mlx_lm.dynamic_quant on 24GB.
- Will SKIPPED after 3rd attempt; paper treats dynamic as not-run / future work. Mixed recipes still available for P0b gate.

## Framing (from results/p0b_gate.json)
- Choice: **method+analysis (kernel-faithful sensitivity allocation)**
- ours_wins_matched: true (after real p0b_eval, not smoke)

## Framing (from results/p0b_gate.json)
- Choice: **method+analysis (kernel-faithful sensitivity allocation)**
- ours_wins_matched: true (after real p0b_eval, not smoke)

## P4 cal size
- Full 8×512 on Qwen3-4B tripped low-mem (rc=126). Switched to 4×256 C4 cal for P4 only; document in paper limitations.

## P4 Llama-3.2-3B
- SKIPPED: HuggingFace gated model, no HF_TOKEN / not accepted license in this environment.
- Qwen3-4B completed with cal 4×256.

- paper compile failed (2026-12-16T18:57:48.688792+00:00): missing pdflatex

- paper compile failed (2026-12-16T19:02:15.931748+00:00): missing pdflatex

## Phase 6 closeout (2026-12-16T19:35Z)
- Paper PDF compiled with tectonic after escaping `_` in tables and sanitizing p5 table (lm_eval missing → status rows only).
- p5_downstream: outputs validated structurally but no accuracies; treat as not-run for claims.
- p2_relin: valid `additivity_gap` kept; duplicate restart thrash stopped; orphans killed.
- Framing locked: method+analysis (kernel-faithful allocation).
- Future work: lm_eval P5, Llama gated model, dynamic_quant, p8 seeds, gs/latency/8B/GPTQ-AWQ/GSM8K.

## Framing rules (queue v2 / decide_framing.py)

- R1: Prefer **method** only if genuine-kn beats fake-kn at size-matched ~4.5 bpw (WikiText ΔPPL CI excludes 0 favoring genuine). Otherwise **analysis** (sim-vs-deploy gap). If E3 missing → analysis.
- R2: Prefer **method** if a size-matched pair shows knapsack beating uniform INT4 (CI excludes 0). Else do not claim matched U4 win.
- R3: Prefer **method** only if E4 seed agreement_pct ≥ 70 and delta_ppl_spread ≤ 0.5; else treat allocator as unstable → **analysis**. If E4 missing → analysis.
- Compose: method if (R1 and R3), optionally strengthened by R2; else analysis. `scripts/decide_framing.py` writes `paper/framing.tex` with `\newcommand{\PaperFraming}{analysis|method}`.


## Overnight make-it-a-paper (pre-registered BEFORE new results) — 2026-12-16T19:28:57Z

### Framing decision rules (Phase 4 / decide_framing.py — apply verbatim; do NOT weaken after seeing data)

- **R1:** Paper may claim "genuine (kernel-faithful) sensitivity allocates better" only if genuine-kn beats fake-kn at matched size at ≥ 3 of the 5 Pareto budgets on WikiText AND C4, with paired-bootstrap CIs excluding 0, and the sign holds for ≥ 2 of 3 calibration seeds.
- **R2:** Paper may claim "our allocator beats mlx-lm built-in mixed recipes" only for the specific size points where it does, with CIs, at size within 0.5% (via budget-matched knapsacks; see E2/E3).
- **R3:** Otherwise the paper is an **analysis paper**. Working title: *How Much Does Simulated Quantization Sensitivity Tell You About Deployed Mixed Precision? An Audit on Apple Silicon*. Findings = whatever data shows: reliability-corrected sim-vs-deploy agreement, mechanism (E1), budget-dependence of knapsack gains, strength of simple recipes, code-domain null.

### Mission params
- K_HOURS=14 from supervisor launch (end Phase 2).
- Queue file: scripts/queue_v2.yaml
- Defects tracked in DRAFT_AUDIT.md (D1–D7).


### Overnight launch
- Launch: 2026-12-16T19:35:27Z
- Deadline: 2026-12-17T09:35:27Z
- K_HOURS=14
- QUEUE_YAML=scripts/queue_v2.yaml
- PRIMARY loaded: Qwen/Qwen3-1.7B-Base
- PRIMARY loaded: Qwen/Qwen3-1.7B-Base
