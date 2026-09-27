# Phi-Void Resonance Positional Encoding (`PhiVoidResonancePositionalEncoding`)

## 1. What it is
Sinusoidal positional encoding where the standard base of 10000 is replaced by φ⁶ ≈ 17.944: `div_term = exp(arange(0, d_model, 2) · (−ln(φ⁶)/d_model))`, even dims get `sin(pos·div_term)`, odd dims `cos(pos·div_term)`. The full `(1, max_seq_len, d_model)` matrix is precomputed into a `pe_matrix` buffer at construction; `forward` adds the slice matching the input's sequence length.

## 2. When to use it
- Drop-in replacement for sinusoidal positional encodings when you want the frequency base set to φ⁶ instead of 10000.

## 3. Minimal working example
```python
import torch
from nrc_ai import PhiVoidResonancePositionalEncoding

pe = PhiVoidResonancePositionalEncoding(d_model=64, max_seq_len=512)
x = torch.zeros(2, 32, 64)
y = pe(x)
assert y.shape == (2, 32, 64)
```

## 4. Parameter reference
Constructor `PhiVoidResonancePositionalEncoding(d_model: int, max_seq_len: int = 8192)`:

| Name | Type | Default | Meaning |
|---|---|---|---|
| `d_model` | int | (required) | Embedding width (should be even) |
| `max_seq_len` | int | `8192` | Number of precomputed positions |

`forward(x: torch.Tensor) -> torch.Tensor` — `(batch, seq_len, d_model)` in, same shape out (adds `pe_matrix[:, :seq_len, :]`); no other public methods.

## 5. Common pitfalls
- There is no `max_len` parameter (older wiki examples used one) — the real parameter is `max_seq_len`.
- `seq_len > max_seq_len` doesn't raise cleanly: the slice returns fewer positions than needed, so size `max_seq_len` for your longest sequence.
- `d_model` should be even (dims are filled in `0::2` / `1::2` pairs).
- The buffer is registered, not a parameter — it won't train.

## 6. See also
- [[Golden-Spiral-RoPE|Golden Spiral RoPE]]
- [[QRT-Geometric-Attention-Bias|QRT Geometric Attention Bias]]
