# Triple-Theta Initializer (`TripleThetaInitializer`)

## 1. What it is
An `nn.Linear` subclass whose `reset_parameters()` uses `triple_theta_init_`: weights start from N(0, 0.02), then each element `i` is multiplied by a gated φ-map — `φ^(round(i·φ) mod 100)` wrapped mod 9 and passed through the mod-9 exclusion gate ({0,3,6,9} → 0), divided by 1000 for scale. Bias is zeroed. The standalone function `triple_theta_init_(tensor, mean=0.0, std=1.0)` (importable from `nrc_ai.triple_theta_init`) applies the same init in place to any tensor.

## 2. When to use it
- Use `TripleThetaInitializer(in_features, out_features)` anywhere you'd use `nn.Linear` to get NRC-structured init; or call `triple_theta_init_` directly on any weight tensor.

## 3. Minimal working example
```python
import torch
from nrc_ai import TripleThetaInitializer
from nrc_ai.triple_theta_init import triple_theta_init_

layer = TripleThetaInitializer(256, 256)   # nn.Linear subclass
y = layer(torch.randn(4, 256))
assert y.shape == (4, 256)

w = torch.empty(64, 64)
triple_theta_init_(w, std=0.02)            # in-place init of any tensor
```

## 4. Parameter reference
`TripleThetaInitializer(in_features, out_features, bias=True)` — same signature as `nn.Linear`; `reset_parameters()` applies the Triple-Theta init (weight std 0.02, bias zeros).

`triple_theta_init_(tensor: torch.Tensor, mean: float = 0.0, std: float = 1.0) -> torch.Tensor` — in-place init; returns the tensor.

| Name | Type | Default | Meaning |
|---|---|---|---|
| `tensor` | Tensor | (required) | Weight tensor to initialize in place |
| `mean` | float | `0.0` | Mean of the starting normal distribution |
| `std` | float | `1.0` | Std of the starting normal distribution |

## 5. Common pitfalls
- The `/1000` rescale makes weights very small — check that your optimizer and learning rate cope with the tiny scale.
- `triple_theta_init_` is not re-exported at the top level of `nrc_ai` — import it from `nrc_ai.triple_theta_init`.
- The exclusion gate zeroes ~29% of entries (verified on 64×64); the sparsity pattern is deterministic given the tensor shape.
- The "Jacobi triple theta coordinate rotations" framing in older docs doesn't match the code; the mechanism is the φ-power map with mod-9 exclusion gating described above.

## 6. See also
- [[Phi-Infinity-Lossless-LoRA|Phi-Infinity Lossless LoRA]]
- [[E8-Golden-Basis-Embedding|E8 Golden Basis Embedding]]
