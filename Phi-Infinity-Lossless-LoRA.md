# Phi-Infinity Lossless LoRA (`PhiInfinityLosslessLoRA`)

## 1. What it is
A LoRA adapter where the down-projection A (`in_features` → `rank`) and up-projection B (`rank` → `out_features`) are each passed through a `PhiInfinityShardFolding(k_steps=1)` compressor, and the update is scaled by `phi_scaling = (alpha / rank) * φ`. Forward: `x → A → shard-fold → B → shard-fold → ×phi_scaling`; optionally adds a precomputed `base_output` (frozen W₀(x)). A uses kaiming-uniform init, B uses zero init (standard LoRA), via `reset_parameters()`.

## 2. When to use it
- Parameter-efficient fine-tuning where you want the low-rank update structurally bounded by φ-folding. Call `forward(x)` for the pure ΔW·x update, or pass `base_output=W0(x)` to get the full adapted output.

## 3. Minimal working example
```python
import torch
from nrc_ai import PhiInfinityLosslessLoRA

lora = PhiInfinityLosslessLoRA(in_features=512, out_features=512, rank=8)
x = torch.randn(4, 512)
delta = lora(x)                       # pure LoRA update
assert delta.shape == (4, 512)

base_output = torch.randn(4, 512)     # e.g. frozen W0(x)
y = lora(x, base_output=base_output)  # W0(x) + update
assert y.shape == (4, 512)
```

## 4. Parameter reference
Constructor `PhiInfinityLosslessLoRA(in_features: int, out_features: int, rank: int = 16, alpha: float = 32.0)`:

| Name | Type | Default | Meaning |
|---|---|---|---|
| `in_features` | int | (required) | Input dimension |
| `out_features` | int | (required) | Output dimension |
| `rank` | int | `16` | LoRA bottleneck rank |
| `alpha` | float | `32.0` | LoRA alpha; the effective scale is `(alpha / rank) * φ` |

`forward(x: torch.Tensor, base_output: Optional[torch.Tensor] = None) -> torch.Tensor` — `x`: (…, in_features); `base_output`: optional (…, out_features); returns (…, out_features).
`reset_parameters() -> None` — re-inits A (kaiming uniform) and B (zeros).

## 5. Common pitfalls
- With the default zero init of B, the adapter is a no-op at start — expected LoRA behavior.
- `phi_scaling` is computed once at construction from `alpha`/`rank`; assigning `lora.alpha` afterwards does not recompute it.
- The shard folders are stateless modules — they add compute, not parameters.
- The old wiki formula `ΔW = (A ⊗ B)·φ^(−r/2)` does not match the code; the real scaling is `(alpha/rank)·φ`.

## 6. See also
- [[Phi-Infinity-Shard-Folding|Phi-Infinity Shard Folding]] — the compressor used on both projections
- [[Triple-Theta-Initializer|Triple Theta Initializer]]
