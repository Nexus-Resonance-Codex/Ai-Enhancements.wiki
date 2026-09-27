# Lucas Weighted Sparse Attention (`LucasWeightedSparseAttention`)

## 1. What it is
An `nn.Module` that **produces a sparse attention mask**, not an attention layer itself (Enhancement #16). At construction it precomputes an `(max_seq_len × max_seq_len)` binary mask as a buffer: a causal lower triangle interlocked with TUPT Mod 9 exclusions applied to the `|i − j|` distance grid (links on excluded nodes are 0.0, resonant links are 1.0). `forward(seq_len)` slices and returns the `(seq_len × seq_len)` mask to be added to or multiplied into QK logits before softmax.

## 2. When to use it
- As a drop-in causal-plus-sparse mask for custom attention implementations: fetch the mask for your sequence length and combine it with raw attention scores.
- When you want deterministic, precomputed sparsity following NRC exclusion rules rather than sliding windows.

## 3. Minimal working example
```python
import torch
from nrc_ai import LucasWeightedSparseAttention

mask_mod = LucasWeightedSparseAttention(max_seq_length=64)
mask = mask_mod(16)  # forward takes seq_len, returns the (16, 16) mask
assert mask.shape == (16, 16)
# use in attention: scores = q @ k.T / sqrt(d); scores = scores.masked_fill(mask == 0, float('-inf'))
```

## 4. Parameter reference
- `__init__(max_seq_length: int = 4096)` — maximum sequence length the precomputed mask covers. There are **no** `embed_dim`/`num_heads` arguments.
- `forward(seq_len: int) -> torch.Tensor` — returns `lucas_exclusion_mask[:seq_len, :seq_len]`, a float tensor of 1.0 (passable) / 0.0 (blocked). It does **not** take a hidden-state tensor.
- Buffer: `lucas_exclusion_mask` (`max_seq_len × max_seq_len`, float32), precomputed once.

## 5. Common pitfalls
- This module returns a **mask**, not attention output — calling it with a feature tensor `x` is wrong; call it with an integer `seq_len`.
- The mask is 0/1 multiplicative-style. If you need an additive mask, convert: `masked_fill(mask == 0, -inf)`.
- The full `max_seq_len²` float32 mask is allocated at construction (4096² ≈ 67 MB by default); size `max_seq_length` to your actual needs.

## 6. See also
- [[Hodge-Phi-Torsion-Attention|Hodge-φ Torsion Attention]]
- [[TUPT-Token-Pruning|TUPT Exclusion Token Pruning]]
- [[Biological-Exclusion-Gradient-Router|Biological Exclusion Gradient Router]]
