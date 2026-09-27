# TUPT Sync-Seed (`TUPTSyncSeed`)

## 1. What it is
A static utility class (not an `nn.Module`) that locks the global RNGs to a TTT-anchored seed: `seed = (3697 · base_multiplier) · 9 + 7`, so `seed % 9 == 7` always (3697 comes from the digits [3, 6, 9, 7]). It then calls `torch.manual_seed(seed)`, CUDA seeds if CUDA is available, and forces `cudnn.deterministic = True` / `cudnn.benchmark = False`.

## 2. When to use it
- Call once at the start of training/eval scripts for deterministic, TTT-anchored seeding of the whole PyTorch environment.

## 3. Minimal working example
```python
import torch
from nrc_ai import TUPTSyncSeed

TUPTSyncSeed.synchronize()            # seed = 33280, 33280 % 9 == 7
a = torch.rand(3)
TUPTSyncSeed.synchronize()
b = torch.rand(3)
assert torch.equal(a, b)              # deterministic
```

## 4. Parameter reference
`TUPTSyncSeed.synchronize(base_multiplier: int = 1) -> None` — static method; no constructor, no instance state.

| Name | Type | Default | Meaning |
|---|---|---|---|
| `base_multiplier` | int | `1` | Multiplier on the 3697 base before the `·9 + 7` anchoring |

## 5. Common pitfalls
- There is no `generate_sync_seed(epoch, rank)` method (older wiki examples invented it) — the real API is the static `synchronize(base_multiplier=1)`. Don't instantiate the class.
- It sets global RNG state — call it before any random ops you want reproducible.
- It forces cuDNN deterministic mode, which can slow down convolution-heavy workloads.

## 6. See also
- [[TUPT-Token-Pruning|TUPT Exclusion Token Pruning]]
- [[TUPT-Modular-Dropout|TUPT Modular Dropout]]
- [[Prime-Density-Generation|Prime-Density Conditioned Generation]]
