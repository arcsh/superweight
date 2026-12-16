# Superweight

Reproduce [Yu et al. (2024)](https://arxiv.org/abs/2411.07191) super-weight detection on a modern LLM, allocate mixed-precision bits with a knapsack over per-module quantization KL, then **export that allocation into genuine MLX packed checkpoints** and measure real size, memory, throughput, perplexity, and KL — with bootstrap CIs, a second architecture, and budget-matched baselines.

**Primary model:** `Qwen/Qwen3-1.7B-Base` (MLX / mlx-lm)  
**Second model:** `HuggingFaceTB/SmolLM2-360M` (Llama-family, genuine MLX)  
**Validation:** `allenai/OLMo-1B-0724-hf` (transformers CPU, detection)  
**Hardware:** Apple Silicon, ~24GB unified memory  
**Data:** WikiText-2 via Hugging Face (`Salesforce/wikitext`); cached under `data/` (gitignored)

Fake-quant research results (phases 0–4) are retained. Genuine quantization (phases 5–12) is measured separately — do not treat fake-quant numbers as deployment proof.

## Headline (genuine MLX, measured)

**Qwen3-1.7B** — identical WikiText-2 test chunks (phase6: 32×1024, seed 43):

| Method | Checkpoint | PPL ↓ | KL(fp‖q) ↓ | Prefill tok/s ↑ | Decode tok/s ↑ | Peak mem |
|---|---:|---:|---:|---:|---:|---:|
| Uniform INT4 | 979.7 MB | 12.21 | 0.228 | 6431 | 218.9 | 1.66 GB |
| Knapsack @4.5 | 979.4 MB | **11.79** | **0.202** | 6275 | 216.7 | 1.66 GB |
| Uniform INT3 | 764.6 MB | 28.43 | 1.102 | 6258 | 250.1 | 1.42 GB |

- Knapsack beats uniform INT4 by **~0.42 PPL** at matched disk size (~1% slower decode).
- **N=64 bootstrap:** ΔPPL=0.36, 95% CI **[0.27, 0.46]**, P(Δ≤0)=0 (`results/phase8_stats.json`).
- **SmolLM2-360M** size-matched @207.2 MB: N=64 ΔPPL=0.18, CI **[0.06, 0.32]** (`phase9b_smol_stats.json`).
- **Budget-matched random** (same ~4.5 ebpw): best PPL ≈22 vs knapsack 11.79 (`phase10b_budget_baselines.json`).

See `REPORT.md`, `FINAL_AUDIT.md`, `AUTONOMOUS_RUN.md`.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Model weights download on first load (not committed). WikiText text caches to `data/*.txt` on first use. Quantized checkpoints write under `checkpoints/` (gitignored; rebuild with phase 5 / 9).

## Reproduce

```bash
source .venv/bin/activate

# Research pipeline (fake-quant; results under results/)
python scripts/phase0_harness.py
python scripts/phase1_superweight.py
python scripts/phase2_sensitivity.py
python scripts/phase3_knapsack.py
python scripts/phase4_report.py

# Genuine MLX (Qwen)
python scripts/phase5_genuine_quant.py
python scripts/phase6_benchmark.py
python scripts/phase7_genuine_report.py
python scripts/check_genuine.py

# Extension (stats / second model / baselines) — wrap heavy jobs
./watchdog/run.sh python scripts/phase8_stats.py --n 64
./watchdog/run.sh python scripts/phase9_second_model.py
./watchdog/run.sh python scripts/phase9b_smol_stats.py
./watchdog/run.sh python scripts/phase10b_budget_random.py
./watchdog/run.sh python scripts/phase12_sw_stability.py
python scripts/phase11_figures.py
```

Seeds and sizes are fixed in `src/config.py` (`SEED=42`). Eval uses `SEED+1`.

## System health

```bash
./watchdog/run.sh python3 scripts/phase5_genuine_quant.py
```

Live Mac dashboard + alerts + CSV/JSON report. See `watchdog/README.md`.

## Layout

| Path | Contents |
|------|----------|
| `src/` | Detection, fake RTN quant, proxies, knapsack, **MLX genuine quant** (`mlx_quant.py`), metrics |
| `scripts/` | Phase runners (`phase0`–`phase12`, `check_genuine`) |
| `results/` | JSON / JSONL measurements |
| `figures/` | Research PNGs 01–19 |
| `checkpoints/` | Local packed MLX models (gitignored) |
| `watchdog/` | Mac system-health monitor |
| `REPORT.md` | Full results |
| `FINAL_AUDIT.md` | Methodology audit |
| `AUTONOMOUS_RUN.md` | Extension execution ledger |
| `BLOG_DRAFT.md` | Narrative |
| `DECISIONS.md` | Config choices |

## Stack

- `mlx==0.32.5`, `mlx-lm==0.32.2` — affine group quant via `quantize_model(..., quant_predicate=...)`
- Knapsack paths `layers.N.*` remapped to MLX `model.layers.N.*`
- Embeddings quantized at the uniform baseline width (not in the original knapsack item set)
- No super-weight protect in MLX kernels (fake-quant phases had protect)

## Citation

Yu et al., "The Super Weight in Large Language Models", arXiv:2411.07191.
