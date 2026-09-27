# TUPT Modular Dropout (`TUPTModularDropout`)

## 1. What it is
Structured dropout that is active only in train mode (eval is identity). It flattens the `(batch, seq_len, embed_dim)` input and zeroes elements whose flat index satisfies **both** `index % 9 ∈ {3, 6}` (the effective TUPT chaotic residues — `TUPT_PATTERN` is `[3, 6, 9]` at import time, but `% 9` never yields 9) **and** `index % scaler == 0`, where `scaler = int(1 / probability)`. Survivors are scaled by `1 / (1 − probability)` (inverted dropout).

## 2. When to use it
- Drop-in `nn.Dropout` alternative when you want deterministic, residue-targeted sparsity instead of Bernoulli noise. Requires 3D `(batch, seq, dim)` input.

## 3. Minimal working example
```python
import torch
from nrc_ai import TUPTModularDropout

drop = TUPTModularDropout(probability=0.1)
drop.train()
x = torch.randn(2, 64, 256)
y = drop(x)
assert y.shape == x.shape

drop.eval()
assert torch.equal(drop(x), x)   # identity outside train mode
```

## 4. Parameter reference
Constructor `TUPTModularDropout(probability: float = 0.1)`:

| Name | Type | Default | Meaning |
|---|---|---|---|
| `probability` | float | `0.1` | Nominal drop probability; also sets `scaler = int(1/probability)` and the inverted-dropout rescale `1/(1−probability)` |

`forward(hidden_states: torch.Tensor) -> torch.Tensor` — `(batch, seq_len, embed_dim)` in (3D required — it unpacks three dims), same shape out.

## 5. Common pitfalls
- There is no `p` parameter (older wiki examples used one) — the real parameter is `probability`.
- The **effective** zero rate is not `probability`: with p=0.1 the mask hits (2/9)·(1/10) ≈ 2.2% of elements (verified), because only residues {3,6} on every 10th index are dropped.
- `probability` must be in (0, 1): `0` raises ZeroDivisionError in `int(1/0)`; `1` raises ZeroDivisionError in `1/(1−1)`.
- `int(1/p)` floors, so p=0.3 gives scaler 3; input must be exactly 3D.

## 6. See also
- [[TUPT-Token-Pruning|TUPT Exclusion Token Pruning]]
- [[Biological-Exclusion-Gradient-Router|Biological Exclusion Gradient Router]]
- [[NRC-Protein-Folding-Engine|NRC Protein Folding Engine]]
