# Hodge-φ Torsion Attention (`HodgePhiTTorsionAttention`)

## 1. What it is
An `nn.Module` multi-head attention replacement (Enhancement #7). Beyond the standard Q·Kᵀ/√d scores, it adds a deterministic "torsion" bias — `φ · sin(θ_QRT · (i − j))` over relative positions, with θ_QRT = atan(√φ) — breaking isotropic attention symmetry with a golden-ratio phase twist. It holds its own Q/K/V/out projections and returns the projected output tensor (only the output, not attention weights).

## 2. When to use it
- As a drop-in self-attention block where you want deterministic position-dependent skew on top of content-based attention.
- The torsion bias is generated per forward pass for the actual sequence length, so variable lengths work without pre-sizing.

## 3. Minimal working example
```python
import torch
from nrc_ai import HodgePhiTTorsionAttention

attn = HodgePhiTTorsionAttention(embed_dim=32, num_heads=4)
x = torch.randn(2, 16, 32)
out = attn(x)  # returns the tensor only, NOT (out, weights)
assert out.shape == (2, 16, 32)
# with an additive mask broadcastable to (batch, heads, seq, seq):
out2 = attn(x, attention_mask=torch.zeros(1, 1, 16, 16))
```

## 4. Parameter reference
- `__init__(embed_dim: int, num_heads: int)` — both required; asserts `embed_dim % num_heads == 0`.
- `forward(hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor` — input `(B, S, embed_dim)`, output `(B, S, embed_dim)`. Returns **only** the output tensor; attention weights are not exposed.
- `attention_mask` is **added** to the raw scores before softmax, so pass large negative values (e.g. `-inf`) for masked positions, not booleans.
- Internal `_generate_torsion_bias(seq_len, device)` — builds the `(1, 1, S, S)` bias `φ·sin(θ_QRT·(i−j))` on the fly.
- Learnable: `q_proj`, `k_proj`, `v_proj`, `out_proj` (all `nn.Linear`). Attributes: `num_heads`, `head_dim`, `scale`, `qrt_torsion_angle`.

## 5. Common pitfalls
- `forward` returns a single tensor — unpacking `out, weights = attn(x)` raises an error.
- The mask is additive, not boolean/multiplicative: a `True/False` mask would add 1/0 to logits instead of blocking positions.
- Scores are scaled by `1/√head_dim` and the torsion bias is added **after** scaling, unnormalized by head count — head behavior is identical across heads by construction (bias broadcasts over heads).

## 6. See also
- [[QRT-Geometric-Attention-Bias|QRT Geometric Attention Bias]]
- [[Lucas-Sparse-Tension-Mask|Lucas Weighted Sparse Attention]]
- [[Golden-Spiral-RoPE|Golden Spiral Rotary Embedding]]
