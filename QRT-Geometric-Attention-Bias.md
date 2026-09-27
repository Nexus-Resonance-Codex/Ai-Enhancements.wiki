# QRT Geometric Attention Bias (`QRTGeometricAttentionBias`)

## 1. What it is
Adds a static structural bias to QK attention logits. The bias scalar is `cos(arctan(√φ))`, which equals `1/φ ≈ 0.618` (verified), and the precomputed `(max_seq_len, max_seq_len)` bias matrix is that constant in every entry — `forward` adds the `[:seq_len, :seq_len]` slice to the input logits. Shape in/out: `(batch, heads, seq_len, seq_len)`.

## 2. When to use it
- Insert between the QK dot product (after scaling) and softmax to add a uniform `1/φ` logit floor across all positions.

## 3. Minimal working example
```python
import torch
from nrc_ai import QRTGeometricAttentionBias

bias = QRTGeometricAttentionBias(max_seq_len=128)
qk_logits = torch.randn(2, 4, 32, 32)   # (batch, heads, seq, seq)
out = bias(qk_logits)
assert out.shape == (2, 4, 32, 32)
# the added bias is a uniform 1/phi constant:
assert torch.allclose(out - qk_logits, torch.full_like(qk_logits, bias.qrt_bias_scalar))
```

## 4. Parameter reference
Constructor `QRTGeometricAttentionBias(max_seq_len: int = 4096)`:

| Name | Type | Default | Meaning |
|---|---|---|---|
| `max_seq_len` | int | `4096` | Size of the precomputed square bias matrix; `seq_len` must be ≤ this |

`forward(qk_logits: torch.Tensor) -> torch.Tensor` — `(batch, heads, seq_len, seq_len)` in, same shape out; no other public methods.

## 5. Common pitfalls
- There is no `num_heads` parameter and `forward` takes the logit tensor, not a `seq_len` int (older wiki examples invented both).
- The bias matrix is uniform — it does not encode relative distance, despite the "geometric" name and the old distance-based formula on this page, which did not match the code.
- Because the added constant is uniform across each softmax row, it is a no-op for the softmax output itself; it only matters if you inspect pre-softmax logits or combine it with non-uniform biases.
- `seq_len > max_seq_len` slices short and the broadcast will fail — size for your longest sequence.

## 6. See also
- [[Hodge-Phi-Torsion-Attention|Hodge-Phi Torsion Attention]]
- [[Lucas-Sparse-Tension-Mask|Lucas Sparse Attention]]
- [[Phi-Void-Positional-Encoding|Phi-Void Positional Encoding]]
