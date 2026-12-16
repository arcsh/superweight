### Fake-quant (Phase 3) vs genuine MLX (Phase 6)

Same WikiText-2 test seed/chunking (32×1024). Fake-quant = dequant-before-matmul RTN; genuine = MLX packed affine `QuantizedLinear`.

| Method | Fake ppl | Genuine ppl | Fake KL | Genuine KL | Size (MB) |
|---|---:|---:|---:|---:|---:|
| Uniform 4-bit | 12.8021 | 12.2123 | 0.1960 | 0.2277 | 979.7 |
| Knapsack @4.5 | 12.0345 | 11.7929 | 0.1452 | 0.2022 | 979.4 |
| Uniform 3-bit | 21.9219 | 28.4318 | 0.7794 | 1.1021 | 764.6 |
