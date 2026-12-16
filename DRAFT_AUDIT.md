# DRAFT_AUDIT — known defects in current paper/main.pdf

Audit date: 2026-12-16 (overnight make-it-a-paper). All must be FIXED or ADDRESSED-AS-LIMITATION before check_done.

## D1 — Framing vs knapsack truth at 4.5 bpw
Title/framing claims kernel-faithful (genuine-KL) allocation is better, but at 4.5 bpw genuine-kn is **worse** than fake-kn (WikiText 12.150 vs 11.905; C4 17.551 vs 17.237). Genuine wins only at 3.5/4.0.
- Status: OPEN (fix via E3/E4 + decide_framing R1)

## D2 — unsupported ours_wins_matched
`ours_wins_matched=true` unsupported. P0b tables lack size column; mixed_2_6/3_4/3_6 are smaller (not "broken"); mixed_4_6 beats us on all 3 domains; size relative to ours unknown.
- Status: OPEN (fix via E3 budget-matched knapsacks + MB/bpw columns)

## D3 — knapsacks vs larger uniform INT4
Knapsacks at 3.5/4.0 bpw compared to uniform INT4 (larger model). Need size-matched Pareto frontier.
- Status: OPEN (fix via E3)

## D4 — Qwen3-4B kn@4.5 loses to U4
Qwen3-4B knapsack@4.5 (9.259) worse than U4 (8.998). Unexplained; cal was only 4×256.
- Status: OPEN (fix via E7 with 8×512 + diagnosis)

## D5 — P1 Spearman decay may be noise floor
High-bit Spearman decay may be tiny-KL noise. No reliability estimate.
- Status: OPEN (fix via E2)

## D6 — empty tables / missing sections / no figures
Empty Table 1; empty §5.1/§5.3; downstream all "missing lm_eval"; P2 relin PPL unreported; llama.cpp absent; no figures.
- Status: OPEN (fix via E5/E8/E9 + paper_assets figures; SKIPPED → Limitations)

## D7 — bib / prose integrity
Bib entries without authors ([2]–[5]); unverified "RAM" 2609.33923; internal labels (P0a, P1, …), script paths, "superweight paper-extension run" in paper text.
- Status: OPEN (fix via verified refs.bib + prose rewrite; drop unverified)

---
Progress lines (Phase 5 fills FIXED: / ADDRESSED-AS-LIMITATION:):
