# Biological Exclusion Gradient Router (`BiologicalExclusionGradientRouter`)

## 1. What it is
An `nn.Module` layer (Enhancement #6) placed between deep network blocks as a deterministic alternative to dropout/MoE routing. Its custom autograd `Function` applies the TUPT Mod 9 exclusion gate to the forward values — activations landing in the chaotic exclusion zones are set to exactly `0.0`. On the backward pass, gradients on blocked paths are zeroed out, while gradients on surviving paths are multiplied by φ (the golden ratio) to concentrate error flow along resonant trajectories.

## 2. When to use it
- Insert between transformer blocks or feed-forward stages when you want sparsity that follows NRC exclusion rules instead of random dropout.
- Useful in deep stacks where you want dead pathways to be structurally zeroed rather than stochastically dropped.

## 3. Minimal working example
```python
import torch
from nrc_ai import BiologicalExclusionGradientRouter

router = BiologicalExclusionGradientRouter()  # takes no constructor arguments
x = torch.randn(4, 16, requires_grad=True)
y = router(x)
y.sum().backward()
assert y.shape == x.shape
# x.grad is zero on excluded paths and phi-scaled on surviving paths
```

## 4. Parameter reference
- Constructor: `BiologicalExclusionGradientRouter()` — no parameters.
- `forward(x: torch.Tensor) -> torch.Tensor` — same shape as input. Forward values are run through `apply_exclusion_gate` (values in TUPT Mod 9 exclusion zones become exactly 0.0). The exclusion mask is saved for the backward pass.
- `backward`: `grad_out * mask * PHI` — surviving gradients are accelerated by φ ≈ 1.618; blocked-path gradients are exactly 0.

## 5. Common pitfalls
- The gate operates on **values**, not on indices — do not confuse it with a modular-index dropout.
- Forward outputs are exactly 0.0 on excluded paths, so those neurons get zero gradient; the module is intentionally non-invertible.
- The surviving-gradient ×φ amplification can increase gradient norms; combine with [[MST-Lyapunov-Clipping|MST Lyapunov Clipping]] if you see instability.

## 6. See also
- [[TUPT-Modular-Dropout|TUPT Modular Dropout]]
- [[TUPT-Token-Pruning|TUPT Exclusion Token Pruning]]
- [[Lucas-Sparse-Tension-Mask|Lucas Weighted Sparse Attention]]
- [[MST-Lyapunov-Clipping|MST Lyapunov Clipping]]
