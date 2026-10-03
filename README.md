# Super Weights & the Optimal Bit Budget

Reproduce Yu et al. (2024) super-weight detection on a modern LLM, then allocate
mixed-precision bits with a knapsack over per-layer quantization KL.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Apple Silicon + MLX. ~24GB RAM assumed.

## One command per phase

```bash
source .venv/bin/activate
python scripts/phase0_harness.py      # sanity gates → results/phase0_sanity.json
python scripts/phase1_superweight.py  # detect, ablate, protect → results/phase1_*.json
python scripts/phase2_sensitivity.py  # sensitivity.jsonl + proxy correlations
python scripts/phase3_knapsack.py     # knapsack vs baselines → phase3_knapsack.json
python scripts/phase4_report.py       # figures/ + REPORT.md + BLOG_DRAFT.md
```

## Outputs

- `results/` — all measured numbers (JSON / JSONL)
- `figures/` — seven PNGs at 200 dpi
- `REPORT.md`, `BLOG_DRAFT.md`, `DECISIONS.md`

## License / paper

Paper: Yu et al., "The Super Weight in Large Language Models", arXiv:2411.07191.
