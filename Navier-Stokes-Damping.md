# Navier-Stokes Damping Regularizer (`NavierStokesDampingRegularizer`)

## 1. What it is
A residual stabilization layer. Given activations `x`, it returns `x + damping_strength * QRT(x)`, where `QRT` is the Quantitative Resonance Theorem damping tensor:

`QRT(x) = sin(φ·√2·arctan(√φ)·x)·exp(−x²/φ) + cos((π/φ)·x)`

Extreme activations are pulled back toward bounded oscillation while the raw signal passes through the residual path. The QRT term is computed from a detached copy of the input (via numpy), so no gradients flow through the damping term itself.

## 2. When to use it
- Insert after transformer blocks or activations when you see exploding/oscillating activations and want a gentle, stateless stabilizer instead of (or alongside) gradient clipping.
- Any training loop: it is a plain `nn.Module` with no state and the same shape in/out.

## 3. Minimal working example
```python
import torch
from nrc_ai import NavierStokesDampingRegularizer

damp = NavierStokesDampingRegularizer(damping_strength=0.01)
x = torch.randn(2, 8, 32)
y = damp(x)
assert y.shape == x.shape
```

## 4. Parameter reference
Constructor `NavierStokesDampingRegularizer(damping_strength: float = 0.01)`:

| Name | Type | Default | Meaning |
|---|---|---|---|
| `damping_strength` | float | `0.01` | Blend weight of the QRT correction term added to the input |

`forward(hidden_states: torch.Tensor) -> torch.Tensor` — same shape in/out; no other public methods.

## 5. Common pitfalls
- There is no `viscosity` parameter (older wiki examples used one) — the real knob is `damping_strength`.
- The damping term is computed from `hidden_states.detach()` on CPU via numpy: gradients flow only through the `+ hidden_states` residual, and each call adds host-device copies on GPU.
- Keep the strength small (default `0.01`); large values let the bounded QRT term dominate the residual.

## 6. See also
- [[QRT-Turbulence-Optimizer|QRT Turbulence Optimizer]] — the same QRT damping applied to an optimizer's turbulence term
- [[QRT-Convolution|QRT Kernel Convolution]] — the same QRT damping applied to convolution kernels
- [[MST-Lyapunov-Clipping|MST Lyapunov Clipping]]
