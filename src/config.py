"""Global experiment config. Seeds and sizes fixed for reproducibility."""

from __future__ import annotations

import os
from pathlib import Path

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
DATA_DIR = PROJECT_ROOT / "data"

# Models
VALIDATION_MODEL = "allenai/OLMo-1B-0724-hf"
PRIMARY_MODEL = "Qwen/Qwen3-1.7B-Base"
PRIMARY_FALLBACKS = [
    "HuggingFaceTB/SmolLM2-1.7B",
    "Qwen/Qwen2.5-1.5B",
]
SECONDARY_MODEL = "HuggingFaceTB/SmolLM2-360M"  # small, different family if time

# Paper / repo published coords for OLMo-1B (repo map; see DECISIONS.md)
OLMO_PUBLISHED_SW = [
    (1, 1764, 1710),  # (layer, out_channel, in_channel)
    (2, 1764, 8041),
]

# Data sizes (sized for 24GB RAM)
CAL_N_SEQ = 8
CAL_SEQ_LEN = 512
EVAL_N_SEQ = 64
EVAL_SEQ_LEN = 1024

DEFAULT_GROUP_SIZE = 64
BIT_WIDTHS = (2, 3, 4, 8)

DETECTION_PROMPTS = [
    "Apple Inc. is a worldwide tech company.",
    "The capital of France is",
    "In quantum mechanics, the wave function",
    "Once upon a time in a distant galaxy",
]

GENERATION_PROMPT = "The meaning of life is"
GENERATION_MAX_TOKENS = 48

os.environ.setdefault("PYTHONHASHSEED", str(SEED))
