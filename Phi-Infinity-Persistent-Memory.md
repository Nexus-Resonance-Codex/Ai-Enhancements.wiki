# Phi-Infinity Persistent Memory (`PhiInfinityPersistentMemory`)

## 1. What it is
A persistent-state memory module with two separate parts:

- `forward` applies a learned square projection (`memory_weight`, `hidden_dim` × `hidden_dim`) to hidden states — it does **not** read the persistent state.
- `update` folds a new state through `PhiInfinityShardFolding` and blends it into the persistent `lattice_state` buffer (shape `(1, hidden_dim)`): `lattice ← lattice/φ + folded·φ`.

The persistent state is written only by `update()` and must be read back by you (e.g. `mem.lattice_state`).

## 2. When to use it
- Long-range context experiments where you maintain a fixed-size `(1, hidden_dim)` memory buffer across steps: project with `forward()`, accumulate with `update()`.

## 3. Minimal working example
```python
import torch
from nrc_ai import PhiInfinityPersistentMemory

mem = PhiInfinityPersistentMemory(hidden_dim=64)
x = torch.randn(2, 8, 64)
out = mem(x)                              # projected states, (2, 8, 64)
state = mem.update(torch.randn(1, 64))    # fold new info into lattice_state
assert out.shape == (2, 8, 64) and state.shape == (1, 64)
```

## 4. Parameter reference
Constructor `PhiInfinityPersistentMemory(hidden_dim: int, k_steps: int = 4)`:

| Name | Type | Default | Meaning |
|---|---|---|---|
| `hidden_dim` | int | (required) | Width of `memory_weight` and `lattice_state` |
| `k_steps` | int | `4` | Folding steps for the internal `PhiInfinityShardFolding` |

`forward(hidden_states: torch.Tensor) -> torch.Tensor` — `(batch, seq_len, hidden_dim)` in, same shape out.
`update(new_state: torch.Tensor) -> torch.Tensor` — folds and blends into the `lattice_state` buffer; returns it.

## 5. Common pitfalls
- There is no `memory_dim` parameter and no `store()`/`recall()` methods (older wiki examples invented them) — the real API is `hidden_dim`, `forward()`, and `update()`.
- `forward` ignores `lattice_state`; if you expected retrieval-style memory, read `mem.lattice_state` yourself.
- `lattice_state` is a buffer, not a parameter — it gets no optimizer updates and persists across batches until you zero it manually.

## 6. See also
- [[Resonance-Shard-KV-Cache|Resonance Shard KV-Cache]]
- [[Phi-Infinity-Shard-Folding|Phi-Infinity Shard Folding]]
- [[Executive-Agent|Executive Agent]] — lives in the same `memory.py` module
