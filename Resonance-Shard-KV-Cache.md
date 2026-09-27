# Resonance Shard KV-Cache (`ResonanceShardKVCache`)

## 1. What it is
A stateful KV-cache module. `forward(new_keys, new_values)` appends along dim 1 (the sequence axis); when the active length reaches `shard_capacity`, the active K/V are φ-folded (`PhiInfinityShardFolding`), obfuscated with the Quantum Shadow Veil (additive salt plus `φ^(−n)` phasing from a Fibonacci key stream seeded by `qsv_seed`), stored as one shard, and the active buffers are reset. Every call returns the full context: decrypted historical shards concatenated with the active K/V. `reset_cache()` clears all state.

## 2. When to use it
- Autoregressive decoding loops where you feed per-step K/V and want the full (folded + active) context back each step. Shape K/V as `(batch, seq, dim)` — dim 1 is the sequence axis.

## 3. Minimal working example
```python
import torch
from nrc_ai import ResonanceShardKVCache

kv = ResonanceShardKVCache(shard_capacity=16, qsv_seed=137)
k1, v1 = torch.randn(1, 10, 32), torch.randn(1, 10, 32)
K, V = kv(k1, v1)                       # 10 < 16: appended, no folding yet
assert K.shape == (1, 10, 32) and kv.fold_counter == 0

k2, v2 = torch.randn(1, 10, 32), torch.randn(1, 10, 32)
K2, V2 = kv(k2, v2)                     # 20 >= 16: folded into 1 shard
assert K2.shape == (1, 20, 32) and kv.fold_counter == 1
kv.reset_cache()
```

## 4. Parameter reference
Constructor `ResonanceShardKVCache(folding_steps: int = 3, shard_capacity: int = 1024, qsv_seed: int = 137)`:

| Name | Type | Default | Meaning |
|---|---|---|---|
| `folding_steps` | int | `3` | `k_steps` for the internal `PhiInfinityShardFolding` |
| `shard_capacity` | int | `1024` | Active tokens held before a fold triggers |
| `qsv_seed` | int | `137` | Seed for the 1024-key Fibonacci key stream |

`forward(new_keys: torch.Tensor, new_values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]` — appends `(batch, seq, dim)` K/V, folds when full, returns the full `(K, V)` context.
`reset_cache() -> None` — clears active buffers, shard lists, and the fold counter.

## 5. Common pitfalls
- There are no `dim`/`num_heads`/`max_shards` parameters and no `update()`/`get_context()` methods (older wiki examples invented all of them) — the real API is `forward(new_keys, new_values)` plus `reset_cache()`.
- Folding preserves shape; it does not shorten the sequence. Memory still grows linearly with context — the "compression" is value-domain φ-folding, not length reduction.
- The QSV "encryption" is obfuscation (salt + φ scaling), not cryptographic security.
- The module is stateful: don't share one instance across independent sequences without `reset_cache()`.

## 6. See also
- [[Phi-Infinity-Shard-Folding|Phi-Infinity Shard Folding]] — the folder used on each shard
- [[Phi-Infinity-Persistent-Memory|Phi-Infinity Persistent Memory]]
- [[Infinite-Context-Unfolder|Infinite Context Unfolder]]
