# TUPT-Exclusion Token Pruning (`TUPTExclusionTokenPruning`)

## 1. What it is
A stateless pruning layer with a no-argument constructor. For input `(batch, seq_len, embed_dim)` it builds the token index grid `0..seq_len−1`, applies the mod-9 exclusion gate — indices with `index % 9 ∈ {0, 3, 6}` are removed, `{1, 2, 4, 5, 7, 8}` survive — and returns only the surviving tokens: output shape `(batch, T', embed_dim)` with `T' < seq_len`.

## 2. When to use it
- Before quadratic attention blocks to statically shorten sequences along deterministic residue classes.

## 3. Minimal working example
```python
import torch
from nrc_ai import TUPTExclusionTokenPruning

pruner = TUPTExclusionTokenPruning()   # no constructor arguments
x = torch.randn(2, 27, 64)
y = pruner(x)
assert y.shape == (2, 18, 64)         # 9 of 27 tokens pruned (residues 0, 3, 6)
```

## 4. Parameter reference
Constructor `TUPTExclusionTokenPruning()` — takes no arguments.

`forward(hidden_states: torch.Tensor) -> torch.Tensor` — `(batch, seq_len, embed_dim)` in, `(batch, T', embed_dim)` out where `T'` is the surviving token count.

## 5. Common pitfalls
- There is no `keep_ratio` parameter (older wiki examples used one) — the constructor takes no arguments and pruning is purely position-based.
- Pruning is static: it never looks at token content, so "low-entropy"/"chaotic token" framings in older docs don't match the code — it removes positions whose index mod 9 is in {0,3,6}.
- Output length depends on input length (27→18, 10→7); downstream code must handle a dynamic sequence dim.

## 6. See also
- [[TUPT-Modular-Dropout|TUPT Modular Dropout]]
- [[Biological-Exclusion-Gradient-Router|Biological Exclusion Gradient Router]]
- [[Infinite-Context-Unfolder|Infinite Context Unfolder]]
