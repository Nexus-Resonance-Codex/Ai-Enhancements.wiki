# Quickstart Tutorial

Get a first working `nrc-ai` script running in **under 10 minutes**.
This tutorial assumes you have completed the [[Installation-Guide|Installation Guide]].

**What you will do**

1. Import the package.
2. Instantiate three real components using their exact import paths from
   `src/nrc_ai/__init__.py`.
3. Run them on small tensors and print the results.

---

## Step 1 — Create the script

Save the following as `quickstart.py` inside your activated virtual environment.
Every line has been executed against the packaged `nrc_ai` source and produces
the output shown below.

```python
"""First working script with nrc-ai: norm -> attention + RoPE + LR schedule."""
import torch
from nrc_ai import (
    GoldenFlowNorm,
    GoldenSpiralRotaryEmbedding,
    HodgePhiTTorsionAttention,
    PisanoModulatedLRSchedule,
)

torch.manual_seed(42)

dim, heads = 128, 4

# 1. Golden Flow Normalization (drop-in norm replacement)
norm = GoldenFlowNorm(dim)

# 2. Hodge-Phi torsion attention (drop-in attention replacement)
attn = HodgePhiTTorsionAttention(embed_dim=dim, num_heads=heads)

# 3. Golden-spiral rotary positional embedding (operates on head-level slices)
rope = GoldenSpiralRotaryEmbedding(dim=dim // heads)

# Single forward pass through norm -> attention on a small batch
x = torch.randn(2, 16, dim)                      # (batch, seq_len, embed_dim)
q_head = x[..., : dim // heads]                  # one head's slice
rotated = rope(q_head)                           # golden-spiral positions applied
out = attn(norm(x))                              # stabilized attention
print("attention output shape:", out.shape)

# Pisano-modulated LR schedule on an AdamW optimizer
opt = torch.optim.AdamW([torch.nn.Parameter(torch.randn(dim))], lr=1e-3)
sched = PisanoModulatedLRSchedule(opt)
sched.step()
print("lr after one step:", sched.get_last_lr())
```

Notes on the API shapes used above:

- `GoldenFlowNorm(dim)` takes the hidden dimension and its forward accepts
  `(batch, seq_len, dim)`.
- `HodgePhiTTorsionAttention(embed_dim=dim, num_heads=heads)` requires
  `embed_dim` to be divisible by `num_heads`; its forward signature is
  `forward(hidden_states, attention_mask=None)` with `hidden_states` shaped
  `(batch, seq_len, embed_dim)`.
- `GoldenSpiralRotaryEmbedding(dim=...)` operates on **head-level** slices —
  pass it a tensor whose last dimension equals the `dim` you constructed it
  with (here `dim // heads = 32`), not the full embedding width.
- `PisanoModulatedLRSchedule(optimizer)` wraps any PyTorch optimizer;
  `get_last_lr()` returns the modulated learning rate.

## Step 2 — Run it

```bash
python quickstart.py
```

## Step 3 — Check the output

Expected output (the learning-rate value is deterministic):

```
attention output shape: torch.Size([2, 16, 128])
lr after one step: [0.001600996901894429]
```

If you see both lines, the install is healthy and the core components work.

> **About the scheduler warning:** PyTorch may print an advisory
> `UserWarning` saying `lr_scheduler.step()` was called before
> `optimizer.step()`. It is harmless in this demo (the scheduler still returns
> the correct modulated LR). In real training, follow the standard order:
> `loss.backward()` → `optimizer.step()` → `sched.step()`.

---

## Where to go next

- [[Architecture-Overview|Architecture Overview]] — what the φ-geometry behind
  these modules actually is.
- Module deep-dives: [[Golden-Flow-Norm|Golden Flow Norm]],
  [[Hodge-Phi-Torsion-Attention|Hodge-Phi Torsion Attention]],
  [[Golden-Spiral-RoPE|Golden Spiral RoPE]],
  [[Pisano-Modulated-LR-Schedule|Pisano Modulated LR Schedule]].
- [[Testing-Guide|Testing Guide]] — run the full 68-test suite to validate
  your environment.
- The repo's `examples/demo_all_enhancements.py` exercises every module in one
  pass — a good second script to run.
