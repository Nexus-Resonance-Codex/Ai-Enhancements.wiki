# Phi-Infinity Shard Folding (`PhiInfinityShardFolding`)

## 1. What it is
The core φ-folding compressor used across the library (LoRA adapter, persistent memory, KV-cache). For input `x` it works on `mantissa = frac(|x|)` with `signs = sign(x)` kept aside. For each `k = 1..k_steps` it computes `QRT(mantissa)`, multiplies by `φ^(6k)`, rounds, wraps with `fmod(·, virtual_modulus)`, normalizes back by `virtual_modulus`, and accumulates with progressive `1/φ` damping. The accumulated result is multiplied by the original signs. Output has the same shape as the input.

## 2. When to use it
- As a stateless bounding/compression stage for tensors (used internally by the LoRA adapter, persistent memory, and KV-cache). Increase `k_steps` for deeper folding.

## 3. Minimal working example
```python
import torch
from nrc_ai import PhiInfinityShardFolding

fold = PhiInfinityShardFolding(k_steps=3)
x = torch.randn(2, 64, 256)
y = fold(x)
assert y.shape == x.shape
```

## 4. Parameter reference
Constructor `PhiInfinityShardFolding(k_steps: int = 3, virtual_modulus: float = 1e8)`:

| Name | Type | Default | Meaning |
|---|---|---|---|
| `k_steps` | int | `3` | Number of recursive folding shards |
| `virtual_modulus` | float | `1e8` | Modulus simulating overflow wrapping (must be positive) |

`forward(x: torch.Tensor) -> torch.Tensor` — same shape in/out; no other public methods.

## 5. Common pitfalls
- There are no `dim`/`depth` parameters (older wiki examples invented them) — the real knobs are `k_steps` and `virtual_modulus`.
- It operates on the fractional mantissa: integer-valued inputs fold to ~0. Sign is preserved separately.
- Despite the "lossless" framing, the rounding/modulo steps are not invertible — treat the output as a bounded projection, not a codec.

## 6. See also
- [[Phi-Infinity-Lossless-LoRA|Phi-Infinity Lossless LoRA]] — folds both LoRA projections
- [[Resonance-Shard-KV-Cache|Resonance Shard KV-Cache]] — folds cache shards
- [[Phi-Infinity-Persistent-Memory|Phi-Infinity Persistent Memory]]
- [[Phi-Sharding-Compression|Phi Sharding Compression]]
