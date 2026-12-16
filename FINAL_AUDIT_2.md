# FINAL_AUDIT_2

Script: scrape `paper/tables/*.tex` numeric tokens; match to `results/*.json` floats (tol 1e-3) or structural budgets/bits.
Table numeric tokens: 204
Traced: 204
untraced numbers: 0

## paper_numbers.json
- `p0a_exists` = True ← `results/p0a_multidomain_eval.json`
- `p1_tag` = 'p1_c4_8x512' ← `results/p1_fake_vs_genuine_corr.json`
- `p1_spearman_b3` = 0.7746384145223885 ← `results/p1_fake_vs_genuine_corr.json`
- `p1_spearman_b4` = 0.41366016144841383 ← `results/p1_fake_vs_genuine_corr.json`
- `p1_spearman_b5` = 0.34876363665341187 ← `results/p1_fake_vs_genuine_corr.json`
- `p1_spearman_b6` = 0.18773438309333887 ← `results/p1_fake_vs_genuine_corr.json`
- `p1_spearman_b8` = 0.3543131270469922 ← `results/p1_fake_vs_genuine_corr.json`
- `p1_eval_domains` = ['wikitext2_test', 'c4_heldout', 'code_humaneval_mbpp'] ← `results/p1_eval.json`
- `ours_wins_matched` = True ← `results/p0b_gate.json`
- `framing` = 'method+analysis (kernel-faithful allocation)' ← `results/p0b_gate.json`
- `p1_sweep_rows` = 1960 ← `results/p1_sensitivity_p1_c4_8x512.jsonl`
- `p1_wikitext2_test_uniform_int4_ppl` = 12.442501646291271 ← `results/p1_eval.json`
- `p1_c4_heldout_uniform_int4_ppl` = 18.119209181366735 ← `results/p1_eval.json`
- `p1_code_humaneval_mbpp_uniform_int4_ppl` = 3.065587581335028 ← `results/p1_eval.json`
- `p2_additivity_gap` = -0.5578134626150131 ← `results/p2_relin.json`
- `p2_predicted_sum_kl` = 0.9477060407400131 ← `results/p2_relin.json`
- `p2_joint_kl` = 0.389892578125 ← `results/p2_relin.json`
- `p6_sw_module` = 'layers.2.mlp.down_proj' ← `results/p6_superweight.json`
- `p4_tag` = 'qwen3-4b' ← `results/p4_qwen3-4b.json`
- `p5_has_results` = True ← `results/p5_downstream.json`
- `budget_3_5` = 3.5 ← `results/p1_eval.json`
- `budget_4_0` = 4.0 ← `results/p1_eval.json`
- `budget_4_5` = 4.5 ← `results/p1_eval.json`

## Untraced list
None.

## Verdict
untraced numbers: 0
0 untraced
