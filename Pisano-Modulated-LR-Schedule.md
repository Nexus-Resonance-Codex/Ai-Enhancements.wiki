# Pisano-Modulated LR Schedule (`PisanoModulatedLRSchedule`)

## 1. What it is
A `torch.optim.lr_scheduler._LRScheduler` that modulates the base LR with a cosine wave over a Pisano period: `cycle = (epoch % pisano_period) / pisano_period`; `modifier = (cos(2π·cycle) + 1) / 2`; `lr = base_lr · (modifier·φ + (1 − modifier)/φ)`. The LR oscillates between `base_lr·φ` (cycle start) and `base_lr/φ` (mid-cycle). The default period 24 is the Pisano period of mod 9.

## 2. When to use it
- Cyclical LR scheduling anchored to φ bounds instead of cosine-annealing heuristics. Call `scheduler.step()` once per epoch, after `optimizer.step()`.

## 3. Minimal working example
```python
import torch
import torch.nn as nn
from nrc_ai import PhiInverseMomentumAccelerator, PisanoModulatedLRSchedule

model = nn.Linear(10, 2)
opt = PhiInverseMomentumAccelerator(model.parameters(), lr=1e-3)
sched = PisanoModulatedLRSchedule(opt, pisano_period=24)

for epoch in range(3):                       # toy training loop
    loss = model(torch.randn(4, 10)).pow(2).mean()
    loss.backward()
    opt.step()
    opt.zero_grad()
    sched.step()
print(sched.get_last_lr())                   # current LR
```

## 4. Parameter reference
Constructor `PisanoModulatedLRSchedule(optimizer: Optimizer, pisano_period: int = 24, last_epoch: int = -1)`:

| Name | Type | Default | Meaning |
|---|---|---|---|
| `optimizer` | Optimizer | (required) | Optimizer whose LR is modulated |
| `pisano_period` | int | `24` | Cycle length in epochs |
| `last_epoch` | int | `-1` | Standard `_LRScheduler` resume offset |

`get_lr() -> List[float]` computes the modulated LRs; `get_last_lr()` is inherited.

## 5. Common pitfalls
- There are no `modulo`/`base_lr` parameters (older wiki examples invented them) — the schedule reads the base LR from the optimizer and the period from `pisano_period`.
- Verified with base_lr=1e-3: LR starts at ≈0.001618 (= base·φ) and bottoms at ≈0.000618 (= base/φ) mid-cycle — make sure training tolerates a ~2.6× LR swing.
- Call `optimizer.step()` before `scheduler.step()` (PyTorch ≥1.1 convention); the constructor already steps once, so the first manual `step()` moves to epoch 1.

## 6. See also
- [[Phi-Inverse-Momentum|Phi-Inverse Momentum Accelerator]]
- [[QRT-Turbulence-Optimizer|QRT Turbulence Optimizer]]
