"""Calibration and evaluation text corpora (WikiText-2, C4, code)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Tuple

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


def _join_docs(docs: List[str], sep: str = "\n\n") -> str:
    return sep.join(d for d in docs if d and d.strip())


def load_c4_en_validation_docs(
    *,
    max_docs: int = 4000,
    seed: int = SEED,
) -> List[str]:
    """Load C4 English validation docs (cached). Deterministic shuffle.

    Uses ``allenai/c4`` config ``en`` validation split. Downloads can be large;
    we cache a truncated doc list under ``data/``.
    """
    cache = DATA_DIR / f"c4_en_validation_docs_{max_docs}_s{seed}.json"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    from datasets import load_dataset

    # streaming avoids downloading the entire shard into memory at once
    ds = load_dataset("allenai/c4", "en", split="validation", streaming=True)
    docs: List[str] = []
    for row in ds:
        t = (row.get("text") or "").strip()
        if len(t) < 200:
            continue
        docs.append(t)
        if len(docs) >= max_docs:
            break
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(docs))
    docs = [docs[i] for i in order]
    cache.write_text(json.dumps(docs), encoding="utf-8")
    meta = {
        "dataset": "allenai/c4",
        "config": "en",
        "split": "validation",
        "n_docs": len(docs),
        "seed": seed,
        "note": "shuffled after streaming first max_docs long-enough docs",
    }
    (DATA_DIR / "c4_en_validation_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return docs


def c4_cal_eval_texts(
    *,
    n_cal_docs: int = 64,
    n_eval_docs: int = 64,
    seed: int = SEED,
) -> Tuple[str, str, dict]:
    """Disjoint C4 calibration vs held-out eval texts from validation docs.

    Cal uses docs[0:n_cal]; eval uses docs[n_cal:n_cal+n_eval] — no overlap.
    """
    need = n_cal_docs + n_eval_docs
    docs = load_c4_en_validation_docs(max_docs=max(need + 200, 1000), seed=seed)
    if len(docs) < need:
        raise RuntimeError(f"need {need} C4 docs, got {len(docs)}")
    cal_docs = docs[:n_cal_docs]
    eval_docs = docs[n_cal_docs : n_cal_docs + n_eval_docs]
    meta = {
        "dataset": "allenai/c4",
        "config": "en",
        "split": "validation",
        "n_cal_docs": n_cal_docs,
        "n_eval_docs": n_eval_docs,
        "seed": seed,
        "cal_doc_indices": list(range(0, n_cal_docs)),
        "eval_doc_indices": list(range(n_cal_docs, n_cal_docs + n_eval_docs)),
        "disjoint": True,
    }
    return _join_docs(cal_docs), _join_docs(eval_docs), meta


def load_code_eval_text(
    *,
    max_files: int = 200,
    seed: int = SEED,
    languages: Optional[List[str]] = None,
) -> Tuple[str, dict]:
    """Code eval text from public HumanEval + MBPP (no Hub gate).

    Decision: ``bigcode/the-stack-smol`` is gated without HF token; use
    ``openai_humaneval`` + ``google-research-datasets/mbpp`` instead.
    ``languages`` kept for API compat; unused.
    """
    _ = languages
    cache = DATA_DIR / f"code_humaneval_mbpp_{max_files}_s{seed}.txt"
    meta_path = DATA_DIR / f"code_humaneval_mbpp_{max_files}_s{seed}_meta.json"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if cache.exists() and meta_path.exists():
        return cache.read_text(encoding="utf-8"), json.loads(meta_path.read_text(encoding="utf-8"))

    import gzip
    import urllib.request

    texts: List[str] = []
    sources = []
    # HumanEval via GitHub raw (avoids gated/legacy HF dataset ids)
    he_url = "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
    he_cache = DATA_DIR / "HumanEval.jsonl.gz"
    if not he_cache.exists():
        urllib.request.urlretrieve(he_url, he_cache)
    with gzip.open(he_cache, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            prompt = (row.get("prompt") or "").strip()
            canon = (row.get("canonical_solution") or "").strip()
            chunk = (prompt + "\n" + canon).strip()
            if len(chunk) >= 40:
                texts.append(chunk)
    sources.append({"dataset": "openai/human-eval", "url": he_url, "n": len(texts)})

    n_before = len(texts)
    try:
        from datasets import load_dataset

        mbpp = load_dataset("google-research-datasets/mbpp", "full", split="train")
        for row in mbpp:
            code = (row.get("code") or "").strip()
            text = (row.get("text") or "").strip()
            chunk = (text + "\n" + code).strip() if text else code
            if len(chunk) >= 40:
                texts.append(chunk)
        # also test split
        mbpp_te = load_dataset("google-research-datasets/mbpp", "full", split="test")
        for row in mbpp_te:
            code = (row.get("code") or "").strip()
            text = (row.get("text") or "").strip()
            chunk = (text + "\n" + code).strip() if text else code
            if len(chunk) >= 40:
                texts.append(chunk)
        sources.append(
            {
                "dataset": "google-research-datasets/mbpp",
                "config": "full",
                "split": "train+test",
                "n": len(texts) - n_before,
            }
        )
    except Exception as e:
        sources.append({"dataset": "mbpp", "error": str(e), "n": 0})

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(texts))
    texts = [texts[i] for i in order[:max_files]]
    joined = _join_docs(texts)
    meta = {
        "dataset": "openai_humaneval+mbpp",
        "sources": sources,
        "n_files": len(texts),
        "seed": seed,
        "n_chars": len(joined),
        "note": "replaced gated bigcode/the-stack-smol",
    }
    cache.write_text(joined, encoding="utf-8")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return joined, meta


def get_c4_cal_chunks(
    tokenizer,
    *,
    n_seq: int = CAL_N_SEQ,
    seq_len: int = CAL_SEQ_LEN,
    seed: int = SEED,
) -> Tuple[mx.array, dict]:
    cal_text, _, meta = c4_cal_eval_texts(seed=seed)
    meta = {**meta, "role": "calibration", "n_seq": n_seq, "seq_len": seq_len, "chunk_seed": seed}
    chunks = tokenize_chunks(tokenizer, cal_text, n_seq, seq_len, seed=seed)
    (DATA_DIR / "c4_cal_chunk_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return chunks, meta


def _safe_tokenize_chunks(tokenizer, text: str, n_seq: int, seq_len: int, seed: int):
    """Tokenize; shrink n_seq if corpus too short (log actual n)."""
    if hasattr(tokenizer, "encode"):
        ids = tokenizer.encode(text)
        if hasattr(ids, "ids"):
            ids = ids.ids
        ids = list(ids)
    else:
        raise RuntimeError("tokenizer has no encode()")
    max_start = len(ids) - seq_len - 1
    if max_start <= 0:
        # fall back to shorter sequences
        seq_len = min(seq_len, max(64, len(ids) // 2))
        max_start = len(ids) - seq_len - 1
    n_use = min(n_seq, max(1, max_start))
    tokens = tokenize_chunks(tokenizer, text, n_use, seq_len, seed=seed)
    return tokens, {"n_seq_requested": n_seq, "n_seq_used": n_use, "seq_len": seq_len, "n_tokens": len(ids)}


def get_eval_suite(tokenizer, *, n_seq: int = 64, seq_len: int = 1024) -> dict:
    """WikiText-2 test + C4 held-out + code; all tokenized with distinct seeds."""
    wt = _load_wikitext_split("test")
    _, c4_eval_text, c4_meta = c4_cal_eval_texts(seed=SEED)
    code_text, code_meta = load_code_eval_text(max_files=2000, seed=SEED + 7)
    wt_tok, wt_extra = _safe_tokenize_chunks(tokenizer, wt, n_seq, seq_len, SEED + 1)
    c4_tok, c4_extra = _safe_tokenize_chunks(tokenizer, c4_eval_text, n_seq, seq_len, SEED + 2)
    code_tok, code_extra = _safe_tokenize_chunks(tokenizer, code_text, n_seq, seq_len, SEED + 3)
    suite = {
        "wikitext2_test": {
            "tokens": wt_tok,
            "meta": {"dataset": "Salesforce/wikitext", "split": "test", "seed": SEED + 1, **wt_extra},
        },
        "c4_heldout": {
            "tokens": c4_tok,
            "meta": {**c4_meta, "role": "eval", "chunk_seed": SEED + 2, **c4_extra},
        },
        "code_humaneval_mbpp": {
            "tokens": code_tok,
            "meta": {**code_meta, "role": "eval", "chunk_seed": SEED + 3, **code_extra},
        },
    }
    return suite

