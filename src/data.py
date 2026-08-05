"""WikiText-2 calibration and evaluation tensors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import mlx.core as mx
import numpy as np

from .config import (
    CAL_N_SEQ,
    CAL_SEQ_LEN,
    DATA_DIR,
    EVAL_N_SEQ,
    EVAL_SEQ_LEN,
    SEED,
)


def _load_wikitext_split(split: str) -> str:
    """Return concatenated WikiText-2 text for split in {train, test, validation}."""
    cache = DATA_DIR / f"wikitext2_{split}.txt"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        return cache.read_text(encoding="utf-8")
    from datasets import load_dataset

    # HF hub now requires namespaced id (wikitext alone fails)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n".join(t for t in ds["text"] if t and t.strip())
    cache.write_text(text, encoding="utf-8")
    return text


def tokenize_chunks(
    tokenizer,
    text: str,
    n_seq: int,
    seq_len: int,
    seed: int = SEED,
) -> mx.array:
    """Return int32 array [n_seq, seq_len] of token ids."""
    # Prefer HF-style encode if present (mlx-lm tokenizer wrappers vary)
    if hasattr(tokenizer, "encode"):
        ids = tokenizer.encode(text)
        if hasattr(ids, "ids"):
            ids = ids.ids
        ids = list(ids)
    else:
        raise RuntimeError("tokenizer has no encode()")
    ids = np.array(ids, dtype=np.int32)
    # drop specials if needed; keep raw stream
    max_start = len(ids) - seq_len - 1
    if max_start <= 0:
        raise RuntimeError(f"Not enough tokens: {len(ids)} for seq_len={seq_len}")
    rng = np.random.default_rng(seed)
    starts = rng.choice(max_start, size=n_seq, replace=False)
    chunks = np.stack([ids[s : s + seq_len] for s in starts], axis=0)
    return mx.array(chunks)


def get_cal_eval(tokenizer) -> Tuple[mx.array, mx.array]:
    """Calibration from TRAIN, eval from TEST. Never mix."""
    cal_path = DATA_DIR / "cal_meta.json"
    eval_path = DATA_DIR / "eval_meta.json"
    train = _load_wikitext_split("train")
    test = _load_wikitext_split("test")
    cal = tokenize_chunks(tokenizer, train, CAL_N_SEQ, CAL_SEQ_LEN, seed=SEED)
    ev = tokenize_chunks(tokenizer, test, EVAL_N_SEQ, EVAL_SEQ_LEN, seed=SEED + 1)
    cal_path.write_text(
        json.dumps({"n": CAL_N_SEQ, "seq_len": CAL_SEQ_LEN, "seed": SEED, "split": "train"}),
        encoding="utf-8",
    )
    eval_path.write_text(
        json.dumps(
            {"n": EVAL_N_SEQ, "seq_len": EVAL_SEQ_LEN, "seed": SEED + 1, "split": "test"}
        ),
        encoding="utf-8",
    )
    return cal, ev


def batch_iter(tokens: mx.array, batch_size: int = 1):
    n = int(tokens.shape[0])
    for i in range(0, n, batch_size):
        yield tokens[i : i + batch_size]
