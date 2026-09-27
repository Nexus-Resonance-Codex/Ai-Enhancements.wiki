# MST Lyapunov Clipping (`MSTLyapunovClipping`)

## 1. What it is
An `nn.Module` gradient clipper (Enhancement #29). It applies a plain **elementwise** clamp to the gradient manifold: `clamp(grad, −clip_val, +clip_val)`. Despite the name, it is not a norm-based clip — each element is independently bounded, keeping values inside the φ-derived Lyapunov stability boundary (default 0.381 ≈ 1/φ²).

## 2. When to use it
- Apply to gradient tensors (e.g. after `loss.backward()`, before `optimizer.step()`) to hard-bound every element — useful after modules that amplify gradients, like [[Biological-Exclusion-Gradient-Router|Biological Exclusion Gradient Router]] (×φ on surviving paths).

## 3. Minimal working example
```python
import torch
from nrc_ai import MSTLyapunovClipping

clipper = MSTLyapunovClipping()  # clip_val defaults to 0.381
g = torch.tensor([2.0, -2.0, 0.1])
clipped = clipper(g)
assert clipped.tolist() == [0.381, -0.381, 0.1]
```

## 4. Parameter reference
- `__init__(clip_val: float = 0.381)` — the elementwise bound; stored as both `self.clip_val` and `self.mst_threshold`. There is **no** `max_lyapunov` argument and no `clip_gradients` method.
- `forward(grad: torch.Tensor) -> torch.Tensor` — `torch.clamp(grad, -clip_val, clip_val)`; same shape as input.
- No learnable parameters.

## 5. Common pitfalls
- This is **elementwise clamping, not gradient-norm clipping** — it changes gradient direction, unlike `torch.nn.utils.clip_grad_norm_`. Do not describe or use it as norm-based.
- The default 0.381 is aggressive (values beyond ±0.381 are flattened); tune `clip_val` if training stalls.
- There is no `clip_gradients(model)` helper — apply it to tensors yourself in the training loop.

## 6. See also
- [[GTT-Entropy-Regularizer|GTT Entropy Collapse Regularizer]]
- [[Entropy-Stopping-Criterion|NRC Entropy Attractor Early Stopping]]
- [[Lucas-Pell-Hybrid-Weight-Decay|Lucas-Pell Hybrid Weight Decay]]
