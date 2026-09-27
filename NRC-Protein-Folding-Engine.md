# NRC Protein Folding Engine (`NRCProteinFoldingEngine`)

## 1. What it is
A sequence-embedding processor that applies four deterministic steps to `(batch, seq_len, sequence_dim)` embeddings:

1. A bias-free linear projection (`sequence_dim` → `sequence_dim`) simulating the TUPT_E256 mapping.
2. `fmod(|·|, 12289)` — simulates arithmetic over Z_12289.
3. GTT scaling: each position is rescaled so its log-magnitude mean approaches `gtt_target_nats` (≈ 10.96 nats).
4. Mod-9 exclusion gating via `apply_exclusion_gate`, which zeroes entries whose mod-9 residue is exactly in {0, 3, 6, 9} and keeps {1, 2, 4, 5, 7, 8}.

## 2. When to use it
- Experimental protein/sequence-embedding pipelines where you want deterministic NRC lattice constraints (Z_12289 wrap, entropy-target scaling, residue gating) applied to sequence embeddings.

## 3. Minimal working example
```python
import torch
from nrc_ai import NRCProteinFoldingEngine

engine = NRCProteinFoldingEngine(sequence_dim=256)
seq = torch.randn(2, 64, 256)      # (batch, seq_len, sequence_dim)
conformation = engine(seq)
assert conformation.shape == (2, 64, 256)
```

## 4. Parameter reference
Constructor `NRCProteinFoldingEngine(sequence_dim: int = 256, gtt_target_nats: float = 10.96)`:

| Name | Type | Default | Meaning |
|---|---|---|---|
| `sequence_dim` | int | `256` | Embedding width; also the in/out size of the internal linear projection |
| `gtt_target_nats` | float | `10.96` | Entropy target (nats) used in the GTT rescaling step |

`forward(seq_embeddings: torch.Tensor) -> torch.Tensor` — `(batch, seq_len, sequence_dim)` in, same shape out; no other public methods.

## 5. Common pitfalls
- There is no `d_model` parameter (older wiki examples used one) — the real parameter is `sequence_dim`, and the input's last dim must match it.
- The module docstring says residues [1, 2, 4, 5, 8] are gated to zero; the code's `apply_exclusion_gate` actually zeroes {0, 3, 6, 9} and keeps {1, 2, 4, 5, 7, 8}.
- For continuous-valued tensors the gate is nearly a no-op in practice: exact float equality against integer residues {0,3,6,9} almost never triggers (verified ~0% gated on random input). Don't rely on it as a strong filter.

## 6. See also
- [[TUPT-Token-Pruning|TUPT Exclusion Token Pruning]] — the same exclusion gate applied to token indices
- [[TUPT-Modular-Dropout|TUPT Modular Dropout]]
- [[Biological-Exclusion-Gradient-Router|Biological Exclusion Gradient Router]]
