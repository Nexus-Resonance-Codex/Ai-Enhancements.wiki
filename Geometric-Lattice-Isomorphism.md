# Geometric Lattice Isomorphism (`GeometricLatticeIsomorphism`)

## 1. What it is
An `nn.Module` structural projection (Enhancement #18) that multiplies hidden states by a fixed square lattice matrix. The matrix is built from 2×2 rotation-scale blocks using the QRT damping angle θ = atan(√φ) ≈ 51.85°, with block entries `cos(θ)·φ` on the diagonal and `∓sin(θ)/φ` off-diagonal. It projects vectors onto the NRC stability lattice to align representations with the high-dimensional geometric damping grid.

## 2. When to use it
- As a fixed (non-learnable) geometric projection between blocks, when you want representations rotated onto the φ-damped lattice.
- It is a square transform (input dim = output dim), so it fits residual-style slots.

## 3. Minimal working example
```python
import torch
from nrc_ai import GeometricLatticeIsomorphism

iso = GeometricLatticeIsomorphism(high_dim_features=64)  # single required arg
y = iso(torch.randn(2, 64))
assert y.shape == (2, 64)  # square: output dim == input dim
```

## 4. Parameter reference
- `__init__(high_dim_features: int)` — the feature dimension; **required**, there are no `in_dim`/`out_dim` arguments. The transform is square (N×N).
- `forward(hidden_states: torch.Tensor) -> torch.Tensor` — `hidden_states @ isomorphism_matrix`; the last dimension must equal `high_dim_features`.
- `isomorphism_matrix` — registered buffer (N×N), precomputed at construction, not learnable.
- Attributes: `features`, `qrt_damping_angle` (= atan(√φ)).

## 5. Common pitfalls
- The constructor takes **one** argument (`high_dim_features`); `in_dim=`/`out_dim=` do not exist and raise `TypeError`.
- It is a fixed square projection — it cannot change dimensionality (no 256→729 mapping). For dimension changes, use a linear layer first.
- The matrix is a buffer, not a parameter: it never trains and moves with `.to(device)` like other buffers.

## 6. See also
- [[Hodge-Phi-Torsion-Attention|Hodge-φ Torsion Attention]]
- [[QRT-Geometric-Attention-Bias|QRT Geometric Attention Bias]]
- [[E8-Golden-Basis-Embedding|E8 Golden Basis Embedding]]
