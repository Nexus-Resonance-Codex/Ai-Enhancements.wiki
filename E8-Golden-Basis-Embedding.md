# E8 Golden Basis Embedding (`E8GoldenBasisEmbedding`)

## 1. What it is
An `nn.Embedding` replacement (Enhancement #8) whose weight table is initialized into the "golden basis" and re-scaled by φ on every forward pass. At construction the weights are drawn uniform(-1, 1), scaled by 5000, run through the TUPT Mod 9 exclusion gate (chaotic coordinates forced to exactly 0.0), and projected back down into φ bounds. `forward` looks up token vectors and multiplies them by φ, keeping the embedding space on the golden trajectory before attention layers.

## 2. When to use it
- As the token embedding layer in NRC-style models, especially with very large vocabularies (default 163,840).
- When you want embedding weights that start geometrically bounded rather than pure random noise.

## 3. Minimal working example
```python
import torch
from nrc_ai import E8GoldenBasisEmbedding

emb = E8GoldenBasisEmbedding(num_embeddings=1000, embedding_dim=64)
tokens = torch.randint(0, 1000, (2, 16))
vecs = emb(tokens)
assert vecs.shape == (2, 16, 64)
```

## 4. Parameter reference
- `__init__(num_embeddings: int = 163840, embedding_dim: int = 256)` — vocabulary size and vector width.
- `forward(input_ids: torch.Tensor) -> torch.Tensor` — returns `embedding(input_ids) * PHI`; shape `(..., embedding_dim)`.
- `self.embedding` — the underlying `nn.Embedding`, already golden-basis-initialized (no further setup needed).
- Internal `_initialize_golden_basis()` — runs once at construction; do not call it yourself.

## 5. Common pitfalls
- Output vectors are **scaled by φ ≈ 1.618** relative to a standard embedding — they are not unit-bounded. Account for the scale in downstream layers.
- The default table is 163,840 × 256, which is large (~168 MB at float32); pass smaller dimensions for tests.
- `forward` is the only place the φ resonance multiplier is applied; the stored weights themselves are already gated at init.

## 6. See also
- [[Triple-Theta-Initializer|Triple Theta Initializer]]
- [[Phi-Void-Positional-Encoding|Phi Void Resonance Positional Encoding]]
- [[Golden-Spiral-RoPE|Golden Spiral Rotary Embedding]]
