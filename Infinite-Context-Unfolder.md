# Infinite E∞ Context Unfolder (`InfiniteEInfinityContextUnfolder`)

## 1. What it is
An `nn.Module` (Enhancement #24) that inverts shard folding: given a compressed KV block and the integer `depth_layer` (how many times it was folded), it restores the state by multiplying by `φ^depth_layer`. It is the inverse partner of the Resonance Shard KV Cache, which compresses older states downward by φ per fold.

## 2. When to use it
- When an ultra-long-context task needs to retrieve a deeply folded historical block at full resolution — call with the same depth index the block was folded at.
- Pair with [[Phi-Infinity-Shard-Folding|Phi Infinity Shard Folding]] / [[Resonance-Shard-KV-Cache|Resonance Shard KV Cache]] round-trips.

## 3. Minimal working example
```python
import torch
from nrc_ai import InfiniteEInfinityContextUnfolder

unfolder = InfiniteEInfinityContextUnfolder()  # only ctor arg is folding_threshold
compressed = torch.randn(2, 16, 32)
restored = unfolder(compressed, depth_layer=3)  # multiplies by phi**3
assert restored.shape == compressed.shape
```

## 4. Parameter reference
- `__init__(folding_threshold: int = 4096)` — stored as `self.folding_threshold`; not used in `forward`, just configuration metadata.
- `forward(compressed_kv_block: torch.Tensor, depth_layer: int) -> torch.Tensor` — returns `compressed_kv_block * (PHI ** depth_layer)`; same shape as input. `depth_layer` is **required** — there are no `dim`/`depth` constructor arguments and the old `unfolder(folded)` single-arg call is invalid.
- No learnable parameters or buffers.

## 5. Common pitfalls
- `depth_layer` must match the actual fold depth used when compressing — a wrong depth restores to the wrong scale (off by powers of φ).
- Because restoration is exact multiplication by φ^N, deep depths can overflow float32; consider float64 or clamping for very deep layers.
- `folding_threshold` does nothing in the forward pass; don't expect threshold-based behavior from this module.

## 6. See also
- [[Phi-Infinity-Shard-Folding|Phi Infinity Shard Folding]]
- [[Resonance-Shard-KV-Cache|Resonance Shard KV Cache]]
- [[Phi-Sharding-Compression|Phi Sharding Compression]]
