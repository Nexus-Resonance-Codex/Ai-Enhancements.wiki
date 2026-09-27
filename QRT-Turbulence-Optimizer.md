# QRT Turbulence Optimizer (`QRTTurbulenceOptimizer`)

## 1. What it is
An Adam-structured `torch.optim.Optimizer` with per-parameter `momentum` (m) and `turbulence` (v) states and bias corrections, with one substitution: the adaptive denominator is `QRT(√v̂) + 1e-8` instead of `√v̂ + ε`, where the QRT function is applied via numpy on a detached copy of the turbulence. Update: `p −= lr · m̂ / (QRT(√v̂) + 1e-8)`.

## 2. When to use it
- Drop-in Adam replacement when you want the adaptive denominator passed through QRT damping. Supports closures.

## 3. Minimal working example
```python
import torch
import torch.nn as nn
from nrc_ai import QRTTurbulenceOptimizer

model = nn.Linear(10, 2)
opt = QRTTurbulenceOptimizer(model.parameters(), lr=1e-3)

loss = model(torch.randn(4, 10)).pow(2).mean()
loss.backward()
opt.step()
opt.zero_grad()
```

## 4. Parameter reference
Constructor `QRTTurbulenceOptimizer(params, lr: float = 1e-3, beta1: float = 0.9, beta2: float = 0.999)`:

| Name | Type | Default | Meaning |
|---|---|---|---|
| `params` | iterable of Tensor | (required) | Parameters to optimize |
| `lr` | float | `1e-3` | Learning rate |
| `beta1` | float | `0.9` | Momentum decay |
| `beta2` | float | `0.999` | Turbulence decay |

`step(closure: Optional[Callable[[], float]] = None) -> Optional[float]` — performs one QRT-damped Adam-style step.

## 5. Common pitfalls
- There is no `phi_damping` parameter (older wiki examples invented one) — the constructor takes `lr`, `beta1`, `beta2`.
- The QRT denominator is computed from a detached numpy copy every step, adding CPU round-trips — expect slower steps than Adam on large models.
- There is no `eps` parameter; the denominator floor is hardcoded `1e-8`.
- `zero_grad()` must be called manually each iteration.

## 6. See also
- [[Phi-Inverse-Momentum|Phi-Inverse Momentum Accelerator]]
- [[Navier-Stokes-Damping|Navier-Stokes Damping Regularizer]] — the same QRT damping as an activation regularizer
- [[QRT-Convolution|QRT Kernel Convolution]]
