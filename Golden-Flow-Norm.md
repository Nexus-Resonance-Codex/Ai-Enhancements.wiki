# Golden Flow Normalization (`GoldenFlowNorm`)

## 1. What it is
An `nn.Module` normalization layer (Enhancement #18 / GFN v2) that anchors hidden-state variance to the golden ratio instead of unit variance. It merges an optional residual `skip` tensor, subtracts the last-dim mean, divides by the last-dim standard deviation, then scales by φ ("φ-variance anchoring") before applying learnable `gamma`/`beta` affine parameters.

## 2. When to use it
- As a LayerNorm-style normalization in NRC model stacks, especially in deep networks prone to activation drift.
- Where a residual merge is needed before normalization — pass it as `skip` instead of adding manually.

## 3. Minimal working example
```python
import torch
from nrc_ai import GoldenFlowNorm

norm = GoldenFlowNorm(hidden_dim=64)  # not normalized_shape
x = torch.randn(2, 8, 64)
y = norm(x)
assert y.shape == (2, 8, 64)
# with residual merge:
y2 = norm(x, skip=torch.randn(2, 8, 64))
assert y2.shape == (2, 8, 64)
```

## 4. Parameter reference
- `__init__(hidden_dim: int, eps: float = 1e-6)` — feature dimension (required); there is no `normalized_shape` argument.
- `forward(x: torch.Tensor, skip: Optional[torch.Tensor] = None) -> torch.Tensor` — `h = x if skip is None else x + skip`; then `(h − mean) / sqrt(var + eps) * φ * gamma + beta` over the last dim.
- Learnable: `gamma` (init ones), `beta` (init zeros), both shaped `(hidden_dim,)`. Plain attributes: `hidden_dim`, `eps`, `phi`.

## 5. Common pitfalls
- Normalized output has **variance φ² ≈ 2.618**, not 1.0 — the "golden variance anchor" is the point, but don't compare it to LayerNorm statistics.
- The constructor argument is `hidden_dim`, not `normalized_shape`; the old name raises `TypeError`.
- `skip` must be broadcastable with `x`; when given, the residual add happens inside the norm.

## 6. See also
- [[Floor-Sinh-Activation|Floor-Sinh Activation]]
- [[GTT-Entropy-Regularizer|GTT Entropy Collapse Regularizer]]
- [[MST-Lyapunov-Clipping|MST Lyapunov Clipping]]
