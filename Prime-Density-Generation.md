# Prime-Density Conditioned Generation (`PrimeDensityConditionedGeneration`)

## 1. What it is
A logits processor for the autoregressive decoding phase. At construction it builds a static `(vocab_size,)` bias mask: token id `i` gets `+boost_factor` if `i % 9 ∈ {1, 2, 4, 5, 7, 8}` (the TUPT resonant set), else 0. `forward` returns `logits + density_boost_mask`. `input_ids` is accepted for API compatibility but is not used in the computation.

## 2. When to use it
- As a logits-processor-style step before softmax/sampling when you want next-token logits shifted toward resonant token ids.

## 3. Minimal working example
```python
import torch
from nrc_ai import PrimeDensityConditionedGeneration

gen = PrimeDensityConditionedGeneration(vocab_size=32000, boost_factor=1.0)
input_ids = torch.zeros(2, 8, dtype=torch.long)
logits = torch.randn(2, 32000)
out = gen(input_ids, logits)          # logits shifted toward resonant ids
assert out.shape == (2, 32000)
```

## 4. Parameter reference
Constructor `PrimeDensityConditionedGeneration(vocab_size: int, boost_factor: float = 1.0)`:

| Name | Type | Default | Meaning |
|---|---|---|---|
| `vocab_size` | int | (required) | Size of the static boost mask |
| `boost_factor` | float | `1.0` | Additive logit boost for resonant ids |

`forward(input_ids: torch.Tensor, logits: torch.Tensor) -> torch.Tensor` — `(batch, seq_len)` ids (unused) and `(batch, vocab_size)` logits in; `(batch, vocab_size)` out.

## 5. Common pitfalls
- `forward` requires both arguments — `gen(logits)` alone (as in older wiki examples) raises a TypeError.
- The boost depends only on `token_id % 9`, not on token meaning or context; ids with `id % 9 ∈ {0, 3, 6}` get no boost.
- `boost_factor` is baked into the registered buffer at construction; assigning `gen.boost_factor` later won't update the mask — rebuild the module instead.
- The docstring calls it a "temperature modifier", but the code only adds a static logit bias.

## 6. See also
- [[TUPT-Token-Pruning|TUPT Exclusion Token Pruning]]
- [[TUPT-Modular-Dropout|TUPT Modular Dropout]]
- [[TUPT-Sync-Seed|TUPT Sync Seed]]
