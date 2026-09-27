# Lucas-Pell Hybrid Weight Decay (`LucasPellHybridWeightDecay`)

## 1. What it is
A plain-Python utility class (Enhancement #21) — not an `nn.Module` — with a single static method that applies weight decay **in place**. Instead of a flat L2 rate, each weight is shrunk according to its magnitude: dominant weights (|w| > 1.0) decay slowly at `base / silver_ratio` (silver ratio = 1 + √2 ≈ 2.414, the Pell limit), while small "chaotic" weights (|w| ≤ 1.0) decay fast at `base · φ`. Update rule: `p.sub_(p * (base_decay_rate * decay_modifier))` under `torch.no_grad()`.

## 2. When to use it
- Call once per optimizer step (or epoch) on model parameters as a magnitude-aware alternative to standard weight decay.
- When you want large structural weights protected while tiny noisy weights are shredded quickly.

## 3. Minimal working example
```python
import torch.nn as nn
from nrc_ai import LucasPellHybridWeightDecay

model = nn.Linear(10, 2)
# static method, in-place, returns None:
LucasPellHybridWeightDecay.apply_hybrid_decay_(model.parameters(), base_decay_rate=1e-4)
```

## 4. Parameter reference
- `apply_hybrid_decay_(parameters, base_decay_rate: float = 1e-4)` — static method. `parameters` is an iterable of tensors (a single tensor is also accepted); `None` entries are skipped. Modifies tensors in place, returns `None`.
- Magnitude rule: `is_dominant = (|p| > 1.0)`; dominant → modifier `1/(1+√2) ≈ 0.4142`; else → modifier `φ ≈ 1.618`. Applied as `p -= p * base_decay_rate * modifier`.
- There is **no** constructor and **no** `base_decay` init argument — instantiating with one raises `TypeError`. It also does not return a loss.

## 5. Common pitfalls
- The trailing underscore means **in-place**: call it as a statement, not as `loss = decay(...)`.
- It is not an optimizer or a module — wire it manually into your training loop (e.g. after `optimizer.step()`), and exclude parameters you don't want decayed (biases, norms) by passing a filtered iterable.
- The 1.0 magnitude boundary is hard-coded; on layers whose weights live far from 1.0 the "dominant vs chaotic" split may not mean what you expect.

## 6. See also
- [[Pisano-Modulated-LR-Schedule|Pisano Modulated LR Schedule]]
- [[QRT-Turbulence-Optimizer|QRT Turbulence Optimizer]]
- [[Lucas-Sparse-Tension-Mask|Lucas Weighted Sparse Attention]]
