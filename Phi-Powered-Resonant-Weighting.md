# Phi-Powered Resonant Weighting (`PhiPoweredResonantWeighting`)

## 1. What it is
A per-feature adaptive scaling layer. It computes per-position variance over the last dim; positions with variance < 1.0 are scaled by φ, the rest by 1/φ (`torch.where`), then multiplied by a learnable `resonance_gate` parameter (initialized to ones, shape `(in_features,)`) broadcast over batch and sequence dims. Output: `x · resonance_gate · φ^{±1}`.

## 2. When to use it
- As a lightweight normalization-like wrapper on block activations when you want variance-dependent φ / 1/φ rescaling instead of static LayerNorm scaling.

## 3. Minimal working example
```python
import torch
from nrc_ai import PhiPoweredResonantWeighting

layer = PhiPoweredResonantWeighting(in_features=256)
x = torch.randn(2, 64, 256)
y = layer(x)
assert y.shape == x.shape
```

## 4. Parameter reference
Constructor `PhiPoweredResonantWeighting(in_features: int)`:

| Name | Type | Default | Meaning |
|---|---|---|---|
| `in_features` | int | (required) | Last-dim width; sizes the learnable `resonance_gate` |

`forward(hidden_states: torch.Tensor) -> torch.Tensor` — `(batch, seq_len, in_features)` in, same shape out; no other public methods.

## 5. Common pitfalls
- There is no `dim` parameter (older wiki examples used one) — the real parameter is `in_features`, and the input's last dim must match it.
- The variance threshold is a hard 1.0 with a hard switch — activations near the boundary flip discontinuously between φ and 1/φ scaling.
- `resonance_gate` broadcasts over batch and sequence dims; it cannot learn position-specific gating.

## 6. See also
- [[Golden-Flow-Norm|Golden Flow Normalization]]
- [[Floor-Sinh-Activation|Floor-Sinh Activation]]
