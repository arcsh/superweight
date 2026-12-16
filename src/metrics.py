"""Perplexity and mean token KL(fp16 || modified)."""

from __future__ import annotations

from typing import Optional, Tuple

import mlx.core as mx
import numpy as np


def _logits_from_model(model, tokens: mx.array) -> mx.array:
    """tokens: [B, T] -> logits [B, T, V] (or [B, T-1] causal)."""
    out = model(tokens)
    if isinstance(out, tuple):
        out = out[0]
    return out


def next_token_nll(model, tokens: mx.array) -> Tuple[mx.array, mx.array]:
    """Return (nll [B, T-1], logits [B, T-1, V]) for teacher-forced next-token."""
    logits = _logits_from_model(model, tokens)  # [B, T, V]
    # predict token t+1 from position t
    logits_n = logits[:, :-1, :]
    targets = tokens[:, 1:]
    log_probs = logits_n - mx.logsumexp(logits_n, axis=-1, keepdims=True)
    # gather
    B, Tm1, V = log_probs.shape
    flat = log_probs.reshape(-1, V)
    idx = targets.reshape(-1)
    nll = -flat[mx.arange(flat.shape[0]), idx].reshape(B, Tm1)
    return nll, logits_n


def perplexity(model, tokens: mx.array, batch_size: int = 1) -> float:
    """Tokens [N, T]. Mean exp(NLL) over all next-token positions."""
    n = int(tokens.shape[0])
    total_nll = 0.0
    total_tok = 0
    for i in range(0, n, batch_size):
        batch = tokens[i : i + batch_size]
        nll, _ = next_token_nll(model, batch)
        mx.eval(nll)
        total_nll += float(nll.sum())
        total_tok += int(nll.size)
    return float(np.exp(total_nll / max(total_tok, 1)))


def mean_token_kl(
    logits_p: mx.array,
    logits_q: mx.array,
) -> float:
    """Mean KL(softmax(p) || softmax(q)) over batch and time. logits [B,T,V]."""
    log_p = logits_p - mx.logsumexp(logits_p, axis=-1, keepdims=True)
    log_q = logits_q - mx.logsumexp(logits_q, axis=-1, keepdims=True)
    p = mx.exp(log_p)
    kl = mx.sum(p * (log_p - log_q), axis=-1)  # [B,T]
    mx.eval(kl)
    return float(kl.mean())


def perplexity_and_kl_vs_baseline(
    model,
    baseline_logits_list: list,
    tokens: mx.array,
    batch_size: int = 1,
) -> Tuple[float, float]:
    """Compute ppl of model and KL(baseline || model) given cached baseline logits."""
    n = int(tokens.shape[0])
    total_nll = 0.0
    total_tok = 0
    kls = []
    bi = 0
    for i in range(0, n, batch_size):
        batch = tokens[i : i + batch_size]
        nll, logits = next_token_nll(model, batch)
        mx.eval(nll, logits)
        total_nll += float(nll.sum())
        total_tok += int(nll.size)
        base = baseline_logits_list[bi]
        kls.append(mean_token_kl(base, logits))
        bi += 1
    ppl = float(np.exp(total_nll / max(total_tok, 1)))
    return ppl, float(np.mean(kls)) if kls else 0.0


def streaming_mean_kl(
    model_p,
    model_q,
    tokens: mx.array,
    *,
    clear_between: bool = True,
) -> float:
    """Mean token KL(p||q) one sequence at a time — never hold full-vocab batch logits.

    Both models should be resident. Processes tokens[i:i+1] sequentially and
    accumulates sum KL / n_positions. Calls mx.clear_cache()+gc between seqs if asked.
    """
    import gc

    n = int(tokens.shape[0])
    total_kl = 0.0
    total_tok = 0
    for i in range(n):
        batch = tokens[i : i + 1]
        _, logits_p = next_token_nll(model_p, batch)
        _, logits_q = next_token_nll(model_q, batch)
        mx.eval(logits_p, logits_q)
        log_p = logits_p - mx.logsumexp(logits_p, axis=-1, keepdims=True)
        log_q = logits_q - mx.logsumexp(logits_q, axis=-1, keepdims=True)
        p = mx.exp(log_p)
        kl = mx.sum(p * (log_p - log_q), axis=-1)
        mx.eval(kl)
        total_kl += float(kl.sum())
        total_tok += int(kl.size)
        del logits_p, logits_q, log_p, log_q, p, kl
        if clear_between:
            try:
                mx.clear_cache()
            except Exception:
                pass
            gc.collect()
    return float(total_kl / max(total_tok, 1))


def spill_ref_logprobs_fp16(
    model,
    tokens: mx.array,
    out_dir: str,
    *,
    max_seq: int = 32,
) -> list[str]:
    """When both models cannot fit: store per-seq reference log-probs in fp16 (≤ max_seq).

    Returns list of file paths. Caller must delete after job.
    """
    import gc
    from pathlib import Path

    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []
    n = min(int(tokens.shape[0]), max_seq)
    for i in range(n):
        batch = tokens[i : i + 1]
        _, logits = next_token_nll(model, batch)
        mx.eval(logits)
        log_p = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        mx.eval(log_p)
        path = d / f"ref_logprob_{i:04d}.npy"
        np.save(path, np.array(log_p.astype(mx.float16), dtype=np.float16))
        paths.append(str(path))
        del logits, log_p
        try:
            mx.clear_cache()
        except Exception:
            pass
        gc.collect()
    print(f"metrics: spilled {len(paths)} ref logprob files under {out_dir}", flush=True)
    return paths


def cache_baseline_logits(
    model,
    tokens: mx.array,
    batch_size: int = 1,
    *,
    disk_path: "str | None" = None,
) -> list:
    """Compute (or load) reference logits. If disk_path exists with matching shape, load it."""
    from pathlib import Path

    n = int(tokens.shape[0])
    tlen = int(tokens.shape[1]) if tokens.ndim > 1 else 0
    path = Path(disk_path) if disk_path else None
    if path is not None and path.exists():
        try:
            arr = np.load(path, allow_pickle=False)
            # expect object array of per-seq logits or stacked [N, T-1, V]
            if isinstance(arr, np.ndarray) and arr.dtype == object and len(arr) == n:
                return [mx.array(a) for a in arr]
            if isinstance(arr, np.ndarray) and arr.ndim == 3 and arr.shape[0] == n:
                return [mx.array(arr[i]) for i in range(n)]
            print(f"metrics: logits cache shape mismatch at {path}; recomputing", flush=True)
        except Exception as e:
            print(f"metrics: logits cache load failed ({e}); recomputing", flush=True)

    out = []
    for i in range(0, n, batch_size):
        batch = tokens[i : i + batch_size]
        _, logits = next_token_nll(model, batch)
        mx.eval(logits)
        out.append(logits)

    if path is not None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            # store as object array of float16 numpy
            objs = np.empty(len(out), dtype=object)
            for i, lg in enumerate(out):
                objs[i] = np.array(lg.astype(mx.float16), dtype=np.float16)
            np.save(path, objs, allow_pickle=True)
            print(f"metrics: wrote logits cache {path} n={n} t={tlen}", flush=True)
        except Exception as e:
            print(f"metrics: logits cache save failed: {e}", flush=True)
    return out


def greedy_generate(model, tokenizer, prompt: str, max_tokens: int = 48) -> str:
    from mlx_lm import generate

    return generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, verbose=False)
