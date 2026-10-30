# Superweight

Reproduce [Yu et al. (2024)](https://arxiv.org/abs/2411.07191) super-weight detection on a modern LLM, then allocate mixed-precision bits with a knapsack over per-module quantization KL.

**Primary model:** `Qwen/Qwen3-1.7B-Base` (MLX / mlx-lm)  
**Validation:** `allenai/OLMo-1B-0724-hf` (transformers CPU, detection)  
**Hardware:** Apple Silicon, ~24GB RAM assumed  
**Data:** WikiText-2 via Hugging Face (`Salesforce/wikitext`); cached under `data/` (gitignored)

Measured numbers, figures, and write-ups from the completed run live in-repo. See `DECISIONS.md` for time-box compromises.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Model weights download on first load (not committed). WikiText text caches to `data/*.txt` on first use.

## Reproduce (one command per phase)

```bash
source .venv/bin/activate
python scripts/phase0_harness.py      # sanity gates → results/phase0_sanity.json
python scripts/phase1_superweight.py  # detect, ablate, protect → results/phase1_*.json
python scripts/phase2_sensitivity.py  # sensitivity.jsonl + proxy correlations
python scripts/phase3_knapsack.py     # knapsack vs baselines → phase3_knapsack.json
python scripts/phase4_report.py       # figures/ + REPORT.md + BLOG_DRAFT.md
```

Seeds and sizes are fixed in `src/config.py` (`SEED=42`).

## Layout

| Path | Contents |
|------|----------|
| `src/` | Detection, fake RTN quant, proxies, knapsack, metrics |
| `scripts/` | Phase runners (`phase0`–`phase4`) |
| `results/` | JSON / JSONL measurements from the completed run |
| `figures/` | Seven PNGs (200 dpi) |
| `data/` | Split metadata only; WikiText caches are local |
| `REPORT.md` | Full results tables |
| `BLOG_DRAFT.md` | Narrative draft |
| `DECISIONS.md` | Config choices and skipped work |

## Citation

Yu et al., "The Super Weight in Large Language Models", arXiv:2411.07191.
