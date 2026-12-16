# Superweight

Reproduce [Yu et al. (2024)](https://arxiv.org/abs/2411.07191) super-weight detection on a modern LLM, allocate mixed-precision bits with a knapsack over per-module quantization KL, then **export that allocation into genuine MLX packed checkpoints** and measure real size, memory, throughput, perplexity, and KL.

**Primary model:** `Qwen/Qwen3-1.7B-Base` (MLX / mlx-lm)  
**Validation:** `allenai/OLMo-1B-0724-hf` (transformers CPU, detection)  
**Hardware:** Apple Silicon, ~24GB unified memory  
**Data:** WikiText-2 via Hugging Face (`Salesforce/wikitext`); cached under `data/` (gitignored)

Fake-quant research results (phases 0–4) are retained. Genuine quantization (phases 5–7) is measured separately — do not treat fake-quant numbers as deployment proof.

## Headline (genuine MLX, measured)

On identical WikiText-2 test chunks (32×1024, seed 43):

| Method | Checkpoint | PPL ↓ | KL(fp‖q) ↓ | Prefill tok/s ↑ | Decode tok/s ↑ | Peak mem |
|---|---:|---:|---:|---:|---:|---:|
| Uniform INT4 | 979.7 MB | 12.21 | 0.228 | 6431 | 218.9 | 1.66 GB |
| Knapsack @4.5 | 979.4 MB | **11.79** | **0.202** | 6275 | 216.7 | 1.66 GB |
| Uniform INT3 | 764.6 MB | 28.43 | 1.102 | 6258 | 250.1 | 1.42 GB |

Knapsack beats uniform INT4 by **~0.42 perplexity** at matched disk size. Decode is ~1% slower (mixed-bit dispatch). See `REPORT.md` and `results/phase6_benchmark.json`.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Model weights download on first load (not committed). WikiText text caches to `data/*.txt` on first use. Quantized checkpoints write under `checkpoints/` (gitignored; rebuild with phase 5).

## Reproduce

```bash
source .venv/bin/activate

# Research pipeline (fake-quant; already committed results under results/)
python scripts/phase0_harness.py      # sanity gates → results/phase0_sanity.json
python scripts/phase1_superweight.py  # detect, ablate, protect → results/phase1_*.json
python scripts/phase2_sensitivity.py  # sensitivity.jsonl + proxy correlations
python scripts/phase3_knapsack.py     # knapsack vs baselines → phase3_knapsack.json
python scripts/phase4_report.py       # figures/01–07 + REPORT/BLOG drafts

# Genuine MLX mixed-precision (rebuilds checkpoints/; ~1GB each)
python scripts/phase5_genuine_quant.py   # uniform INT4/INT3 + knapsack@4.5
python scripts/phase6_benchmark.py       # size, mem, throughput, ppl, KL
python scripts/phase7_genuine_report.py  # figures/08–10
python scripts/check_genuine.py          # smoke: packed weights + knapsack wins
```

Seeds and sizes are fixed in `src/config.py` (`SEED=42`). Phase 6 eval uses the same test seed as phase 3 (`SEED+1`).

## System health (optional)

```bash
./watchdog/run.sh python3 scripts/phase5_genuine_quant.py
```

Live Mac dashboard + alerts + CSV/JSON report. See `watchdog/README.md`.

## Layout

| Path | Contents |
|------|----------|
| `src/` | Detection, fake RTN quant, proxies, knapsack, **MLX genuine quant** (`mlx_quant.py`), metrics |
| `scripts/` | Phase runners (`phase0`–`phase7`, `check_genuine`) |
| `results/` | JSON / JSONL measurements (original + genuine) |
| `figures/` | Research PNGs 01–07; genuine 08–10 |
| `checkpoints/` | Local packed MLX models (gitignored; rebuild with phase 5) |
| `watchdog/` | Mac system-health monitor for intensive runs |
| `REPORT.md` | Full results tables |
| `BLOG_DRAFT.md` | Narrative |
| `DECISIONS.md` | Config choices and skipped work |

## Stack

- `mlx==0.32.5`, `mlx-lm==0.32.2` — affine group quant via `quantize_model(..., quant_predicate=...)`
- Knapsack paths `layers.N.*` remapped to MLX `model.layers.N.*`
- Embeddings quantized at the uniform baseline width (not in the original knapsack item set)
- No super-weight protect in MLX kernels (fake-quant phases had protect)

## Citation

Yu et al., "The Super Weight in Large Language Models", arXiv:2411.07191.
