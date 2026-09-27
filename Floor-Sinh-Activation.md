# Floor-Sinh Activation (`FloorSinhActivation`)

## 1. What it is
An `nn.Module` activation regularizer (Enhancement #28) computing `f(x) = clamp(sinh(x), min=physical_floor)`. It applies the hyperbolic sine for smooth geometric scaling, then enforces a rigid lower floor so extremely negative values cannot collapse the dimension to zero. The floor is stored as the plain attribute `floor` (not a parameter or buffer).

## 2. When to use it
- As a drop-in activation where ReLU/GELU's hard zeroing of negatives is too destructive — the floor preserves negative pathways.
- In deep stacks where you want a guaranteed minimum activation value for geometric stability.

## 3. Minimal working example
```python
import torch
from nrc_ai import FloorSinhActivation

act = FloorSinhActivation()  # physical_floor defaults to -1.0
y = act(torch.tensor([-100.0, 0.0, 1.0]))
assert y.shape == (3,)
assert float(y[0]) == -1.0  # clamped at the floor
assert float(y.min()) >= act.floor
```

## 4. Parameter reference
- `__init__(physical_floor: float = -1.0)` — the lower bound; stored as `self.floor`.
- `forward(x: torch.Tensor) -> torch.Tensor` — `torch.clamp(torch.sinh(x), min=self.floor)`; same shape as input. No learnable parameters.

## 5. Common pitfalls
- The formula is `clamp(sinh(x), min=floor)` — there is **no** `floor()` discretization or φ-scaling in the code; ignore any formula showing `⌊sinh(x·φ)⌋/φ`.
- `sinh` grows exponentially, so large positive inputs explode unchecked (only the negative side is bounded). Pair with [[MST-Lyapunov-Clipping|MST Lyapunov Clipping]] or [[Golden-Flow-Norm|Golden Flow Normalization]] on the positive side if needed.
- `floor` is a plain float attribute — changing it after construction works, but it is not a registered buffer and won't move with `.to(device)` (it's a scalar, so this rarely matters).

## 6. See also
- [[Golden-Flow-Norm|Golden Flow Normalization]]
- [[GTT-Entropy-Regularizer|GTT Entropy Collapse Regularizer]]
- [[Biological-Exclusion-Gradient-Router|Biological Exclusion Gradient Router]]
