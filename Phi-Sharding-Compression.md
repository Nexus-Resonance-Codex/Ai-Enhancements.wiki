# Phi Sharding Compression (`PhiShardingCompression`)

## 1. What it is
A learned linear compression matrix (`compress_dim` × `input_dim`) with a φ-structured initialization: entry (i, j) = `φ^(−|i−j|)` (×2.0 at the "anchor" columns where `j % 9 == 7`), zeroed where `j % 9 ∈ {0, 3, 6}`, then scaled by `(1 + φ^(−13))` and row-normalized to unit L2 norm. Forward is a plain matmul: `x @ golden_matrix.T`, mapping `(…, input_dim)` → `(…, compress_dim)`. The matrix stays trainable.

## 2. When to use it
- Fixed linear down-projection of wide embeddings/activations (defaults suggest 2048 → 512 style, but dims are configurable) where you want a φ-structured, non-random initialization.

## 3. Minimal working example
```python
import torch
from nrc_ai import PhiShardingCompression

comp = PhiShardingCompression(input_dim=512, compress_dim=64)
x = torch.randn(4, 512)
y = comp(x)
assert y.shape == (4, 64)
```

## 4. Parameter reference
Constructor `PhiShardingCompression(input_dim: int, compress_dim: int = 512, phi: float = 1.6180339887)`:

| Name | Type | Default | Meaning |
|---|---|---|---|
| `input_dim` | int | (required) | Input width |
| `compress_dim` | int | `512` | Output width |
| `phi` | float | `1.6180339887` | Base for the `φ^(−dist)` init pattern |

`forward(x: torch.Tensor) -> torch.Tensor` — `(…, input_dim)` in, `(…, compress_dim)` out; no other public methods.

## 5. Common pitfalls
- There are no `in_features`/`out_features` parameters (older wiki examples used them) — the real parameters are `input_dim` / `compress_dim`.
- Initialization is a pure-Python double loop — slow for very large dims (512×64 took ~0.2s; full 2048×512 scales proportionally).
- The "chaotic node" zeroing (`j % 9 ∈ {0,3,6}`) is init-only; training can move those weights away from zero.
- This is a plain linear map — "lossless" is the module's framing, not invertibility.

## 6. See also
- [[Phi-Infinity-Shard-Folding|Phi-Infinity Shard Folding]]
- [[Resonance-Shard-KV-Cache|Resonance Shard KV-Cache]]
- [[E8-Golden-Basis-Embedding|E8 Golden Basis Embedding]]
