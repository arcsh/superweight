# OVERNIGHT_PROMPT_make_it_a_paper.md

**K_HOURS = 14** from supervisor launch (end of Phase 2).
Branch: `paper-extension`. Reuse supervisor/run_queue/guard v3/safety. One process tree only.

## Iron rules (§0)
1. One tree: supervisor → run_queue → guard → one job. Never launch experiments outside queue.
2. Never delete results/checkpoints/logits caches. No force-push. No main. New results `_v2` unless completing resumable.
3. Agent tool calls ≤5 min; poll short.
4. One fix per root cause; 3 fails → SKIPPED; claims leave paper.
5. Numbers from results/*.json(l) via script; cal≠eval; tables show MB+bpw; size-matched ≤0.5%; fake/genuine labelled; nulls reported; cite only verified arXiv.
6. init_safety model-fit; reduce batch before retry after swap kill.

## Done when
`python scripts/check_done.py` exits 0, OR deadline passed AND Phase 5 complete.
Keep RESUME.md current. Decide in DECISIONS.md; never ask human.

## §0.7 (must implement Phase 1)
A. Queue progress watchdog (25/40 min stall); env hardening; e0_setup first.
B. Streaming KL; one model at a time; disk≥60GB / RAM≥8GB preflight.
C. Progress-aware wall; swap kill only with low RAM; SIGTERM flush; mem-tier auto step-down.
D. validate_result.py; commit after job; STATUS refresh every 30 min.
E. Prose early with macros; decide_framing.py R1–R3; paper_assets ALWAYS.

## Phases
1. Quiesce, DRAFT_AUDIT D1–D7, upgrade check_done, DECISIONS R1–R3, §0.7, T17–T22, commit.
2. Smoke each job, queue_v2.yaml, supervisor start, record deadline.
3. Monitor (status every 5 min + sleep 300) + rewrite paper from scratch; midpoint SUMMARY.
4. When E3+E4 done: decide_framing R1–R3 literally.
5. Finish: paper_assets, DRAFT_AUDIT FIXED lines, REVIEW_SELF, FINAL_AUDIT_3, SUMMARY, check_done=0.

## Queue order (est min)
e0_setup 30, e1_mechanism 30, e2_reliability 60, e3_pareto 120, e4_seeds 75,
e5_llamacpp_table 15, e6_second_family 90, e7_qwen4b_fix 90, e8_downstream 120,
e9_relin_report 10, e10_dynamic_retry 45, paper_assets ALWAYS.
Fit into K_HOURS−3h; cut from bottom. No new compute after deadline−3h.

## Framing rules (pre-registered; do not weaken)
- R1: claim genuine better only if genuine-kn beats fake-kn at matched size ≥3/5 Pareto budgets on WikiText AND C4, paired-bootstrap CIs exclude 0, sign holds ≥2/3 cal seeds.
- R2: claim allocator beats mlx-lm mixed only at size points where it does, with CIs, within 0.5% bytes.
- R3: else analysis paper: *How Much Does Simulated Quantization Sensitivity Tell You About Deployed Mixed Precision? An Audit on Apple Silicon*.

Full original user prompt is the contract; this file is the resumeable checklist.
