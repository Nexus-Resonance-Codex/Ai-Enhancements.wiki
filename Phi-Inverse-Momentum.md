# Phi-Inverse Momentum Accelerator (`PhiInverseMomentumAccelerator`)

## 1. What it is
A `torch.optim.Optimizer` with standard momentum bookkeeping — `v_t = beta·v_{t-1} + (1−beta)·grad`, default `beta=0.9` — but a φ-conditional update: where `sign(grad) == sign(v_t)` (stable acceleration) the momentum is multiplied by φ; where the signs oppose (oscillation) it is multiplied by 1/φ. Parameters step by `lr · v_t · φ^{±1}`. Per-parameter state: `step` and `momentum_buffer`.

## 2. When to use it
- Drop-in SGD-with-momentum replacement when you want sign-agreement-gated φ scaling of updates. Supports closures like other PyTorch optimizers.

## 3. Minimal working example
```python
import torch
import torch.nn as nn
from nrc_ai import PhiInverseMomentumAccelerator

model = nn.Linear(10, 2)
opt = PhiInverseMomentumAccelerator(model.parameters(), lr=1e-3, beta=0.9)

x = torch.randn(4, 10)
loss = model(x).pow(2).mean()
loss.backward()
opt.step()
opt.zero_grad()
```

## 4. Parameter reference
Constructor `PhiInverseMomentumAccelerator(params, lr: float = 1e-3, beta: float = 0.9)`:

| Name | Type | Default | Meaning |
|---|---|---|---|
| `params` | iterable of Tensor | (required) | Parameters to optimize |
| `lr` | float | `1e-3` | Learning rate |
| `beta` | float | `0.9` | Momentum decay |

`step(closure: Optional[Callable[[], float]] = None) -> Optional[float]` — performs one φ-gated momentum step.

## 5. Common pitfalls
- Despite the name, momentum decay is the standard `beta` (0.9), not φ⁻¹ — older wiki text claiming `v_t = φ⁻¹·v_{t-1} + (1−φ⁻¹)·g_t` is wrong. φ only scales the applied update, elementwise, based on sign agreement.
- `zero_grad()` is not automatic — call it each iteration like any PyTorch optimizer.
- The sign comparison is per-element via `torch.where`, so mixed agreement within one tensor is handled elementwise.

## 6. See also
- [[QRT-Turbulence-Optimizer|QRT Turbulence Optimizer]]
- [[Pisano-Modulated-LR-Schedule|Pisano-Modulated LR Schedule]]
- [[Lucas-Pell-Hybrid-Weight-Decay|Lucas-Pell Hybrid Weight Decay]]
