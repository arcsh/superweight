# Decisions

- RAM=24GB: use ~8 cal seq × 512 tok, ~64 eval × 1024 tok; primary Qwen3-1.7B-Base fits fp16.
- VALIDATION model: allenai/OLMo-1B-0724-hf (paper Table 2); prefer mlx-lm, else transformers CPU for detection-only.
- PRIMARY: Qwen/Qwen3-1.7B-Base; fallbacks SmolLM2-1.7B then Qwen2.5-1.5B.
- Paper Fig3 wording "row/col" vs HF weight[out,in]: follow HF indexing W[out_spike, in_spike] as Table 2 access pattern weight[3968,7003].
- Fake-quant group size default 64; asymmetric RTN; bits in {2,3,4,8}.
- Seeds fixed: 42 everywhere.
- OLMo-1B SW coords: paper Table 2 lists both at layer 1; official repo SUPER_WEIGHTS_MAP uses (1,1764,1710),(2,1764,8041). Validate against repo code.
- WikiText via datasets: use Salesforce/wikitext (bare wikitext id breaks on current huggingface_hub).
- Model weights load as bfloat16 in mlx-lm; cast to float32 before numpy.
- Detector stop: drop late-layer (layer>15 or >first+5) echoes of same out-channel after first SW.
- Phase0 sanity gates all PASSED on Qwen3-1.7B-Base (gate 8×1024).
- VALIDATION: skip mlx-lm OLMo (hard exit: install ai2-olmo); detection via transformers CPU.
- PRIMARY loaded: Qwen/Qwen3-1.7B-Base
- VALIDATION: transformers CPU detection (mlx-lm OLMo unsupported without ai2-olmo).
- PRIMARY loaded: Qwen/Qwen3-1.7B-Base
- Ablation (d) SW+SA restore skipped: MLX activation inject not implemented.
