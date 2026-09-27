# Golden Spiral Rotary Embedding (`GoldenSpiralRotaryEmbedding`)

## 1. What it is
An `nn.Module` rotary positional embedding (Enhancement #29) that replaces RoPE's 10000-based frequencies with golden-spiral frequencies: `inv_freq = 1 / φ^(2i/d)`. It precomputes the φ frequency table (`inv_phi_spiral`) and the position index table (`seq_spiral_tensor`) as buffers, then applies the standard RoPE rotation (`x·cos + x_half_rotated·sin`) with position–frequency outer products.

## 2. When to use it
- Apply to query/key projections before attention, in place of standard RoPE, when you want position encoding on the golden-spiral frequency schedule.
- Note the shape contract: input must broadcast against `(1, 1, seq_len, dim)` — e.g. `(B, 1, S, dim)`.

## 3. Minimal working example
```python
import torch
from nrc_ai import GoldenSpiralRotaryEmbedding

rope = GoldenSpiralRotaryEmbedding(dim=32, max_seq_len=128)
q = torch.randn(2, 1, 16, 32)  # (batch, 1, seq_len, dim)
q_rot = rope(q)
assert q_rot.shape == (2, 1, 16, 32)
```

## 4. Parameter reference
- `__init__(dim: int, max_seq_len: int = 4096)` — head/feature dim and the maximum sequence length the position table covers.
- `forward(x: torch.Tensor, seq_dim: int = 1) -> torch.Tensor` — `seq_len` is read from `x.shape[seq_dim]`; same shape as input. The cos/sin matrices are `(1, 1, seq_len, dim)`, so `x` must broadcast against that (e.g. `(B, 1, S, dim)`).
- Buffers: `inv_phi_spiral` (φ frequencies, length `dim/2`), `seq_spiral_tensor` (position indices, length `max_seq_len`).

## 5. Common pitfalls
- **Shape trap:** a plain `(B, heads, S, dim)` tensor does not broadcast against `(1, 1, S, dim)` on the heads axis — use `(B, 1, S, dim)` or reshape first. The old example with `q = torch.randn(2, 8, 128, 64)` raises a `RuntimeError`.
- `seq_len` must be ≤ `max_seq_len`; longer sequences slice past the buffer.
- Frequencies are `φ^(−2i/d)`-based — there is no golden-angle 137.5° term in the code.

## 6. See also
- [[Phi-Void-Positional-Encoding|Phi Void Resonance Positional Encoding]]
- [[E8-Golden-Basis-Embedding|E8 Golden Basis Embedding]]
- [[Hodge-Phi-Torsion-Attention|Hodge-φ Torsion Attention]]
