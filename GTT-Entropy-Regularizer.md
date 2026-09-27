# GTT Entropy Collapse Regularizer (`GTTEntropyCollapseRegularizer`)

## 1. What it is
An `nn.Module` mid-flight stabilizer (Enhancement #12) implementing Global Tensor Thermodynamics (GTT) bounds. It computes the Shannon entropy of each token's feature distribution (softmax over the last dim, then `−Σ p·log p`) and, for any position whose entropy exceeds the safe boundary, divides that position's activations by φ — "φ collapse" of destructive tokens. Positions below the boundary pass through unchanged. It returns a tensor, not a loss.

## 2. When to use it
- Insert after attention or feed-forward blocks to damp tokens whose feature entropy approaches the ~10.96 nats thermodynamic limit.
- When you want deterministic entropy gating with no learnable parameters.

## 3. Minimal working example
```python
import torch
from nrc_ai import GTTEntropyCollapseRegularizer

reg = GTTEntropyCollapseRegularizer()  # gtt_safe_boundary defaults to 10.96
x = torch.randn(2, 16, 64)
y = reg(x)
assert y.shape == x.shape
# only positions with entropy > 10.96 are scaled by 1/phi; others are untouched
```

## 4. Parameter reference
- `__init__(gtt_safe_boundary: float = 10.96)` — the entropy threshold in nats. There is no `weight` parameter, and the module has no trainable parameters.
- `forward(hidden_states: torch.Tensor) -> torch.Tensor` — same shape as input; positions with block entropy > boundary are multiplied by `1/PHI`, all others by 1.0.
- Internal `_calculate_shannon_entropy(tensor)` — softmax over the last dim, then standard block entropy per position.

## 5. Common pitfalls
- It returns the **stabilized tensor**, not a scalar loss — do not add its output to a loss term.
- Entropy is measured per position over the feature dim; with small hidden dims the boundary may rarely trigger — check how many positions actually collapse.
- The class name is `...Regularizer` (matching the file's American spelling); there is no `GTTEntropyCollapseRegulariser` export.

## 6. See also
- [[Golden-Flow-Norm|Golden Flow Normalization]]
- [[Floor-Sinh-Activation|Floor-Sinh Activation]]
- [[Entropy-Stopping-Criterion|NRC Entropy Attractor Early Stopping]]
