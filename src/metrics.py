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


def cache_baseline_logits(model, tokens: mx.array, batch_size: int = 1) -> list:
    out = []
    n = int(tokens.shape[0])
    for i in range(0, n, batch_size):
        batch = tokens[i : i + batch_size]
        _, logits = next_token_nll(model, batch)
        mx.eval(logits)
        # keep as mx array (fp16) — for large eval this is heavy; caller may use smaller set
        out.append(logits)
    return out


def greedy_generate(model, tokenizer, prompt: str, max_tokens: int = 48) -> str:
    from mlx_lm import generate

    return generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, verbose=False)
